"""Persistent Optuna workers using HyPER's ordinary training entrypoint."""

from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import time
import traceback
import warnings
import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import optuna
import yaml
from omegaconf import OmegaConf

from HyPER.config_loader import compose_runtime_config
from HyPER.configuration import configured_topology
from HyPER.train import run_training, setup_torch_runtime
from .coefficients import loss_coefficients
from .configuration import validate_predefined_tuning_datasets
from .monitor import BestObservedValidation
from .search_space import sample_and_apply, validate_search_space


OPTUNA_HEARTBEAT_INTERVAL_SECONDS = 60
OPTUNA_GRACE_PERIOD_SECONDS = 21600
EXPECTED_MAX_SINGLE_TUNING_TRIAL_SECONDS = 7200


def _atomic_yaml(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    temporary.replace(path)


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def load_config(config_name: str, overrides=None):
    """Start tuning from one standalone production config."""
    base = compose_runtime_config(config_name)
    tuning_path = Path(__file__).resolve().parents[2] / "configs/tuning/common.yaml"
    tuning = OmegaConf.load(tuning_path)
    OmegaConf.set_struct(base, False)
    return OmegaConf.merge(base, tuning, OmegaConf.from_dotlist(list(overrides or [])))


def configure_trial(cfg, trial):
    """Sample all hyperparameters for the configured task."""
    cfg = OmegaConf.create(
        OmegaConf.to_container(cfg, resolve=True)
    )

    cfg, params = sample_and_apply(
        trial, cfg, cfg.tuning.search_space
    )

    if cfg.task == "joint":
        for name in ("alpha", "beta"):
            spec = cfg.tuning.joint_search_space[name]

            params[name] = trial.suggest_float(
                name,
                float(spec.low),
                float(spec.high),
                log=bool(spec.get("log", False)),
            )

        for key, value in loss_coefficients(
            params["alpha"], params["beta"]
        ).items():
            cfg.loss[key] = value

    elif cfg.task != "classification":
        raise ValueError(f"Unsupported tuning task: {cfg.task}")

    return cfg, params


def build_storage(sqlite_path: str):
    path = Path(sqlite_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return optuna.storages.RDBStorage(
        url=f"sqlite:///{path}",
        engine_kwargs={"connect_args": {"timeout": 120}},
        heartbeat_interval=OPTUNA_HEARTBEAT_INTERVAL_SECONDS,
        grace_period=OPTUNA_GRACE_PERIOD_SECONDS,
    )


def build_study(cfg, *, worker=False):
    storage = build_storage(str(cfg.tuning.sqlite_path))

    seed = int(cfg.tuning.seed)

    if worker:
        seed = (seed + os.getpid() + time.time_ns()) % (2**32)

    sampler_name = str(cfg.tuning.get("sampler", "tpe")).lower()

    if sampler_name == "random":
        sampler = optuna.samplers.RandomSampler(seed=seed)
    elif sampler_name == "tpe":
        sampler = optuna.samplers.TPESampler(
            seed=seed,
            multivariate=True,
            constant_liar=True,
            n_startup_trials=int(cfg.tuning.startup_trials),
        )
    else:
        raise ValueError(f"Unsupported sampler: {sampler_name}")

    pruner_name = str(cfg.tuning.pruner).lower()

    if pruner_name in {"none", "nop"}:
        pruner = optuna.pruners.NopPruner()
    elif pruner_name == "median":
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=int(cfg.tuning.startup_trials),
            n_warmup_steps=int(cfg.tuning.pruning_warmup_epochs),
            interval_steps=1,
        )
    else:
        raise ValueError(f"Unsupported pruner: {pruner_name}")

    return optuna.create_study(
        study_name=str(cfg.tuning.study_name),
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )


def completed_count(study) -> int:
    return sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.get_trials(deepcopy=False))






def configure_campaign(cfg, dataset_size):
    """Configure separate training and validation datasets for tuning."""
    sizes = list(map(int, cfg.tuning.dataset_sizes))

    if dataset_size not in sizes:
        raise ValueError(f"Unsupported dataset size: {dataset_size}")

    if cfg.task not in {"classification", "joint"}:
        raise ValueError(f"Unsupported tuning task: {cfg.task}")

    root = Path(str(cfg.tuning.output_dir)).resolve()
    local_dataset_root = cfg.tuning.get("local_dataset_root", None)

    if local_dataset_root is not None:
        subset_dir = Path(str(local_dataset_root)).resolve()
        if not subset_dir.is_dir():
            raise FileNotFoundError(
                f"Local dataset directory not found: {subset_dir}"
            )
    else:
        subset_dir = (root / str(dataset_size)).resolve()

    task_root = root / configured_topology(cfg) / str(cfg.task)
    study_dir = task_root / str(dataset_size)

    cfg.tuning.enabled = True
    cfg.tuning.dataset_size = dataset_size

    budget = cfg.tuning.budgets[str(cfg.task)][str(dataset_size)]

    for key in (
        "target_completed_trials",
        "max_attempted_trials",
        "startup_trials",
    ):
        cfg.tuning[key] = int(budget[key])

    cfg.tuning.fresh_random_trials = int(
        budget.get("fresh_random_trials", 0)
    )

    # Apply task- and dataset-specific search-space overrides.
    task_overrides = cfg.tuning.get(
        "search_space_overrides", {}
    ).get(str(cfg.task), {})

    size_overrides = task_overrides.get(str(dataset_size), {})

    for space_name, parameters in size_overrides.items():
        search_space = cfg.tuning[space_name]

        for name, specification in parameters.items():
            search_space[name] = specification

    cfg.tuning.campaign_root = str(task_root)
    cfg.tuning.output_dir = str(study_dir)
    cfg.tuning.sqlite_path = str(task_root / "optuna.sqlite3")
    cfg.tuning.study_name = (
        f"{configured_topology(cfg)}_{cfg.task}_{dataset_size}"
    )

    cfg.dataset.mode = "predefined_datasets"
    cfg.dataset.root = str(subset_dir)
    cfg.dataset.train_set = "train"
    cfg.dataset.val_set = "validation"
    cfg.dataset.predict_set = None
    cfg.dataset.source_h5_path = None
    cfg.dataset.pop("split", None)

    cfg.predicting.split = None
    cfg.predicting.source_indices_file = None


    expected_val = round(
        dataset_size * float(cfg.tuning.validation_fraction)
    )

    validate_predefined_tuning_datasets(
        cfg,
        training_count=dataset_size,
        validation_count=expected_val,
    )

    return cfg


def initialise_from_previous_size(cfg, study):
    """Transfer hyperparameters, not weights or objective values."""
    sizes = list(map(int, cfg.tuning.dataset_sizes))
    size = int(cfg.tuning.dataset_size)
    position = sizes.index(size)

    if position == 0:
        study.set_user_attr("initialised", True)
        return

    if study.user_attrs.get("initialised", False):
        return

    previous_size = sizes[position - 1]

    previous_name = (
        f"{configured_topology(cfg)}_{cfg.task}_{previous_size}"
    )

    previous = optuna.load_study(
        study_name=previous_name,
        storage=build_storage(str(cfg.tuning.sqlite_path)),
    )

    complete = previous.get_trials(
        deepcopy=False,
        states=(optuna.trial.TrialState.COMPLETE,),
    )

    running = previous.get_trials(
        deepcopy=False,
        states=(optuna.trial.TrialState.RUNNING,),
    )

    if running:
        raise RuntimeError(
            f"Previous study {previous_name} still has running trials."
        )

    target = previous.user_attrs.get("target_completed_trials")

    if target is None or len(complete) < int(target):
        raise RuntimeError(
            f"Previous study {previous_name} has not reached its target."
        )

    ranked = sorted(complete, key=lambda trial: trial.value)

    count = int(cfg.tuning.get("transfer_top_k", 5))
    selected = []

    for trial in ranked:
        params = dict(trial.params)

        depth = int(params["model.num_message_passing_layers"])
        depth_spec = cfg.tuning.search_space[
            "model.num_message_passing_layers"
        ]

        if not int(depth_spec.low) <= depth <= int(depth_spec.high):
            continue

        # Convert legacy categorical batch sizes.
        if "dataset.batch_size" in params:
            batch_size = int(params.pop("dataset.batch_size"))

            if batch_size not in (128, 256, 512, 1024, 2048, 4096):
                continue

            params["dataset.batch_size_exp"] = (
                batch_size.bit_length() - 1
            )

        if params["dataset.batch_size_exp"] not in range(7, 13):
            continue

        selected.append((trial, params))

        if len(selected) >= count:
            break

    if len(selected) < count:
        raise RuntimeError(
            "Not enough compatible configurations to transfer."
        )

    for trial, params in selected:
        study.enqueue_trial(
            params,
            user_attrs={
                "parent_study": previous_name,
                "parent_trial": trial.number,
                "parent_dataset_size": previous_size,
            },
            skip_if_exists=True,
        )

    study.set_user_attr("parent_study", previous_name)
    study.set_user_attr(
        "transferred_trial_numbers",
        [trial.number for trial, _ in selected],
    )
    study.set_user_attr("initialised", True)


def objective_factory(cfg):
    output_root = Path(str(cfg.tuning.output_dir)).expanduser().resolve()

    def objective(trial):
        trial_dir = output_root / "trials" / f"trial_{trial.number:06d}"
        if trial_dir.exists() and any(trial_dir.iterdir()):
            raise FileExistsError(f"Trial output directory already contains data: {trial_dir}")
        trial_dir.mkdir(parents=True, exist_ok=False)
        monitor, mode = "val_classification_loss", "min"
        started = time.time()
        try:
            trial_cfg, params = configure_trial(cfg, trial)
            trial_cfg.tuning.checkpointing = False
            trial_cfg.tuning.monitor = monitor
            trial_cfg.tuning.direction = mode
            trial_cfg.tuning.output_dir = str(trial_dir)
            trial_cfg.paths.training_manifest = str(trial_dir / "exploratory_training_manifest.json")
            trial_cfg.paths.savedir = str(trial_dir / "logs")
            trial_cfg.trainer.epochs = int(
                cfg.tuning.max_epochs_by_size[str(cfg.tuning.dataset_size)]
            )
            trial_cfg.trainer.pop("max_steps", None)
            trial_cfg.trainer.pop("val_check_interval", None)
            trial_cfg.trainer.min_epochs = 0
            trial_cfg.trainer.check_val_every_n_epoch = 1
            trial_cfg.lr_scheduler.frequency = 1
            trial_cfg.lr_scheduler.patience = 5
            trial_cfg.early_stopping.enabled = True
            trial_cfg.early_stopping.patience = int(
                cfg.tuning.early_stopping_patience
            )
            trial_cfg.validation_diagnostics.role_ranking_enabled = False
            trial_cfg.validation_diagnostics.classification_metrics_enabled = False

            _atomic_yaml(trial_dir / "sampled_parameters.yaml", params)
            _atomic_yaml(
                trial_dir / "resolved_trial_config.yaml",
                OmegaConf.to_container(trial_cfg, resolve=True),
            )
            recorder = BestObservedValidation(monitor, mode, trial=trial)
            budget = {"max_epochs": int(trial_cfg.trainer.epochs),
                      "early_stopping_patience": int(trial_cfg.early_stopping.patience),
                      "monitor": monitor, "direction": mode}
            trial.set_user_attr("training_budget", budget)
            metrics = run_training(
                trial_cfg, extra_callbacks=[recorder],
                logger_name=f"trial_{trial.number:06d}", return_metrics=True,
            )
            training_manifest = trial_dir / "exploratory_training_manifest.json"
            if training_manifest.is_file():
                manifest_data = json.loads(training_manifest.read_text())
                manifest_data["training_budget"] = budget
                _atomic_json(training_manifest, manifest_data)
            summary = recorder.summary()
            summary.update(
                {
                    "trial_number": trial.number,
                    "state": "complete",
                    "sampled_parameters": params,
                    "wall_seconds": time.time() - started,
                    "worker": {"hostname": socket.gethostname(), "pid": os.getpid(),
                               "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                               "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID")},
                    "ordinary_training_metrics": metrics,
                    "training_budget": budget,
                }
            )
            recorder._write_trial_attributes()
            trial.set_user_attr("trial_directory", str(trial_dir))
            _atomic_json(trial_dir / "trial_metrics.json", summary)
            return float(summary["best_observed_monitor_value"])
        except optuna.TrialPruned:
            summary = recorder.summary() if "recorder" in locals() and recorder.observations else {
                "monitor": monitor, "mode": mode, "pruned": True,
            }
            summary.update({"trial_number": trial.number, "state": "pruned", "wall_seconds": time.time() - started})
            if "recorder" in locals() and recorder.observations:
                recorder._write_trial_attributes()
            _atomic_json(trial_dir / "trial_metrics.json", summary)
            raise
        except Exception as exc:
            _atomic_json(
                trial_dir / "trial_metrics.json",
                {"trial_number": trial.number, "state": "failed", "exception": repr(exc),
                 "traceback": traceback.format_exc(), "wall_seconds": time.time() - started},
            )
            raise
    return objective


def _terminal_counts(study):
    return sum(trial.state in {optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED,
                               optuna.trial.TrialState.FAIL} for trial in study.get_trials(deepcopy=False))


def reserve_attempt(sqlite_path, study_name, limit):
    """Reserve one attempt while holding SQLite's cross-process write lock."""
    connection = sqlite3.connect(str(Path(sqlite_path).resolve()), timeout=120, isolation_level=None)
    try:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS attempt_reservations ("
            "study_name TEXT NOT NULL, slot INTEGER NOT NULL, worker TEXT NOT NULL, "
            "status TEXT NOT NULL, trial_number INTEGER, created_unix REAL NOT NULL, "
            "finished_unix REAL, PRIMARY KEY(study_name, slot))"
        )
        columns = [row[1] for row in connection.execute("PRAGMA table_info(attempt_reservations)")]
        expected = ["study_name", "slot", "worker", "status", "trial_number", "created_unix", "finished_unix"]
        if columns != expected:
            raise RuntimeError(
                "Incompatible Optuna attempt reservation table; use a fresh campaign ID. "
                f"expected={expected}, observed={columns}"
            )
        study_row = connection.execute(
            "SELECT study_id FROM studies WHERE study_name=?", (study_name,)
        ).fetchone()
        if study_row is None:
            raise RuntimeError(f"Optuna study {study_name!r} does not exist in {sqlite_path}.")
        attempted = int(connection.execute(
            "SELECT COUNT(*) FROM trials WHERE study_id=? AND state != 'WAITING'", (study_row[0],)
        ).fetchone()[0])
        reserved = int(connection.execute(
            "SELECT COUNT(*) FROM attempt_reservations WHERE study_name=? AND status='reserved'",
            (study_name,),
        ).fetchone()[0])
        if attempted + reserved >= int(limit):
            connection.execute("COMMIT"); return None
        next_slot = int(connection.execute(
            "SELECT COALESCE(MAX(slot), -1) + 1 FROM attempt_reservations WHERE study_name=?",
            (study_name,),
        ).fetchone()[0])
        connection.execute(
            "INSERT INTO attempt_reservations VALUES (?,?,?,?,?,?,?)",
            (study_name, next_slot, f"{socket.gethostname()}:{os.getpid()}",
             "reserved", None, time.time(), None),
        )
        connection.execute("COMMIT"); return next_slot
    except Exception:
        connection.execute("ROLLBACK"); raise
    finally: connection.close()


def finish_attempt(sqlite_path, study_name, slot, *, trial_number=None):
    """Mark a reservation consumed by a trial, or explicitly abandoned."""
    status = "consumed" if trial_number is not None else "abandoned"
    connection = sqlite3.connect(str(Path(sqlite_path).resolve()), timeout=120, isolation_level=None)
    try:
        connection.execute("BEGIN IMMEDIATE")
        changed = connection.execute(
            "UPDATE attempt_reservations SET status=?, trial_number=?, finished_unix=? "
            "WHERE study_name=? AND slot=? AND status='reserved'",
            (status, trial_number, time.time(), study_name, int(slot)),
        ).rowcount
        if changed != 1:
            raise RuntimeError(
                f"Optuna reservation {study_name}:{slot} is missing or no longer owned as reserved."
            )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def remaining_walltime(deadline=None, now=None, worker_start=None):
    now = time.time() if now is None else float(now)
    worker_start = now if worker_start is None else float(worker_start)
    raw = os.getenv("SLURM_JOB_END_TIME")
    if raw:
        if not raw.isdigit():
            raise ValueError(f"SLURM_JOB_END_TIME must be an integer Unix timestamp, got {raw!r}.")
        value = int(raw)
        if value <= worker_start:
            raise ValueError(f"SLURM_JOB_END_TIME={value} is not later than worker start {worker_start}.")
        return float(value) - now, "SLURM_JOB_END_TIME"
    if deadline is not None:
        if isinstance(deadline, bool) or int(deadline) != float(deadline):
            raise ValueError(f"worker deadline must be an integer Unix timestamp, got {deadline!r}.")
        value = int(deadline)
        if value <= worker_start:
            raise ValueError(f"worker deadline {value} is not later than worker start {worker_start}.")
        return float(value) - now, "explicit_deadline"
    if os.getenv("SLURM_JOB_ID"):
        raise RuntimeError(
            "Production Optuna Slurm worker has no usable SLURM_JOB_END_TIME or --worker-deadline."
        )
    warnings.warn("No Slurm end time or explicit worker deadline; walltime guard cannot infer remaining time.")
    return None, "unavailable"


def exploration_phase(cfg, study):
    trials = study.get_trials(deepcopy=False)

    if any(
        t.state == optuna.trial.TrialState.WAITING
        and "parent_trial" in t.user_attrs
        for t in trials
    ):
        return "transfer"

    fresh_complete = sum(
        t.state == optuna.trial.TrialState.COMPLETE
        and t.user_attrs.get("exploration_phase") == "random"
        and "parent_trial" not in t.user_attrs
        for t in trials
    )

    if fresh_complete < int(cfg.tuning.fresh_random_trials):
        return "random"

    return "tpe"


def run_worker(cfg, worker_deadline=None, summary_path=None):
    worker_started = time.time()
    study = build_study(cfg, worker=True)

    if not study.user_attrs.get("initialised", False):
        raise RuntimeError("Initialise the study before launching workers.")

    target = int(cfg.tuning.target_completed_trials)
    max_attempts = int(cfg.tuning.trials_per_worker)
    campaign_max_attempts = int(cfg.tuning.max_attempted_trials)
    minimum_remaining = int(cfg.tuning.min_remaining_seconds)

    attempts = 0
    local_trials = []
    stop_reason = "worker_attempt_limit"

    active_phase = None

    while completed_count(study) < target and attempts < max_attempts:

        phase = exploration_phase(cfg, study)

        if phase != active_phase:
            phase_cfg = OmegaConf.create(
                OmegaConf.to_container(cfg, resolve=True)
            )

            if phase in {"transfer", "random"}:
                phase_cfg.tuning.sampler = "random"
                phase_cfg.tuning.pruner = "none"

            study = build_study(phase_cfg, worker=True)
            objective = objective_factory(phase_cfg)
            active_phase = phase

            print(f"Exploration phase: {phase}", flush=True)

        remaining, source = remaining_walltime(
            worker_deadline,
            worker_start=worker_started,
        )

        if remaining is not None and remaining < minimum_remaining:
            stop_reason = f"walltime_guard:{source}"
            break

        reservation = reserve_attempt(
            cfg.tuning.sqlite_path,
            study.study_name,
            campaign_max_attempts,
        )

        if reservation is None:
            stop_reason = "maximum_attempted_trials_reserved"
            break

        reservation_consumed = False

        def tracked_objective(trial):
            nonlocal reservation_consumed

            local_trials.append(trial.number)

            finish_attempt(
                cfg.tuning.sqlite_path,
                study.study_name,
                reservation,
                trial_number=trial.number,
            )

            reservation_consumed = True

            trial.set_user_attr(
                "exploration_phase",
                "transfer" if "parent_trial" in trial.user_attrs else phase,
            )

            return objective(trial)

        try:
            study.optimize(
                tracked_objective,
                n_trials=1,
                n_jobs=1,
                catch=(Exception,),
            )
        finally:
            if not reservation_consumed:
                finish_attempt(
                    cfg.tuning.sqlite_path,
                    study.study_name,
                    reservation,
                )

        attempts += 1

    if completed_count(study) >= target:
        stop_reason = "completed_target_reached"

    output_dir = Path(str(cfg.tuning.output_dir))

    write_study_summary(study, output_dir)

    destination = (
        Path(summary_path)
        if summary_path
        else output_dir / "workers" /
        f"worker_{socket.gethostname()}_{os.getpid()}.json"
    )

    _atomic_json(destination, {
        "topology": configured_topology(cfg),
        "task": str(cfg.task),
        "dataset_size": int(cfg.tuning.dataset_size),
        "worker_start_time": datetime.fromtimestamp(
            worker_started, timezone.utc
        ).isoformat(),
        "worker_end_time": datetime.now(timezone.utc).isoformat(),
        "stop_reason": stop_reason,
        "local_trial_numbers": local_trials,
        "local_attempts": attempts,
        "campaign_completed_trials": completed_count(study),
    })


def write_study_summary(study, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for trial in study.get_trials(deepcopy=False):
        rows.append({
            "trial_number": trial.number, "state": trial.state.name.lower(), "value": trial.value,
            **{f"param.{key}": value for key, value in trial.params.items()},
            **{f"user.{key}": value for key, value in trial.user_attrs.items()},
        })
    fields = sorted({key for row in rows for key in row}) if rows else ["trial_number", "state", "value"]
    csv_path = output_dir / "trials.csv"
    csv_tmp = csv_path.with_suffix(f".csv.tmp-{os.getpid()}")
    with csv_tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    csv_tmp.replace(csv_path)
    counts = {state.name.lower(): 0 for state in optuna.trial.TrialState}
    for trial in study.get_trials(deepcopy=False):
        counts[trial.state.name.lower()] += 1
    payload = {
        "study_name": study.study_name, "trial_counts": counts,
        "completed_trials": completed_count(study),
    }
    if completed_count(study):
        payload["best_trial"] = study.best_trial.number
        payload["best_value"] = study.best_value
        payload["best_params"] = study.best_params

    _atomic_json(output_dir / "study_status.json", payload)


def parse_args():
    parser = argparse.ArgumentParser()

    sub = parser.add_subparsers(
        dest="command",
        required=True,
    )

    for command in ("init", "worker", "status"):
        worker = sub.add_parser(command)

        worker.add_argument("--config-name", required=True)
        worker.add_argument("--dataset-size", required=True, type=int)
        worker.add_argument("--worker-deadline", type=float)
        worker.add_argument("--worker-summary-path")
        worker.add_argument("--override", action="append", default=[])

    return parser.parse_args()


def main():
    args = parse_args()

    cfg = load_config(
        args.config_name,
        args.override,
    )

    cfg = configure_campaign(cfg, args.dataset_size)

    validate_search_space(
        cfg,
        cfg.tuning.search_space,
    )

    if args.command == "init":
        study = build_study(cfg)

        target = int(cfg.tuning.target_completed_trials)
        existing = study.user_attrs.get("target_completed_trials")

        if existing is not None and existing != target:
            if study.get_trials(deepcopy=False):
                raise RuntimeError(
                    "Study already has a different trial target."
                )

        study.set_user_attr("target_completed_trials", target)

        initialise_from_previous_size(cfg, study)

        write_study_summary(
            study,
            Path(str(cfg.tuning.output_dir)),
        )

        print(f"Initialised study: {study.study_name}")
        print(f"Storage: {cfg.tuning.sqlite_path}")
        return

    if args.command == "status":
        study = optuna.load_study(
            study_name=str(cfg.tuning.study_name),
            storage=build_storage(str(cfg.tuning.sqlite_path)),
        )

        write_study_summary(
            study,
            Path(str(cfg.tuning.output_dir)),
        )

        print(f"Study: {study.study_name}")
        print(f"Completed trials: {completed_count(study)}")

        if completed_count(study):
            print(f"Best value: {study.best_value}")
            print(f"Best parameters: {study.best_params}")

        return

    setup_torch_runtime()

    run_worker(
        cfg,
        worker_deadline=args.worker_deadline,
        summary_path=args.worker_summary_path,
    )


if __name__ == "__main__":
    main()
