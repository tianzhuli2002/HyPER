"""Strict production configuration checks for the supported HyPER analyses."""

from __future__ import annotations

from typing import Any

from omegaconf import DictConfig, OmegaConf


CANONICAL_TOPOLOGIES = ("ttbar1L", "ttH", "HHbbll")
CANONICAL_TASKS = ("reconstruction", "classification", "joint")
DATASET_MODES = ("random_split", "predefined_datasets")

_SECTION_KEYS = {
    "general": {"seed"},
    "dataset": {
        "root", "source_h5_path", "mode", "train_set", "val_set", "predict_set",
        "batch_size", "drop_last", "num_workers", "pin_memory", "persistent_workers",
        "prefetch_factor", "split",
    },
    "model": {
        "message_feats", "contraction_feats", "dropout", "num_message_passing_layers",
    },
    "optimizer": {"learning_rate", "weight_decay"},
    "lr_scheduler": {"factor", "patience", "min_lr", "frequency"},
    "input": {
        "padding", "nodes", "node_features", "node_feature_transforms",
        "node_transforms", "edge_features", "global_features", "global_transforms",
    },
    "target": {"edge", "hyperedge"},
    "trainer": {
        "accelerator", "devices", "epochs", "min_epochs", "precision",
        "gradient_clip_val", "log_every_n_steps", "check_val_every_n_epoch",
        "limit_train_batches", "limit_val_batches", "max_steps",
        "val_check_interval",
    },
    "early_stopping": {"enabled", "patience", "min_delta"},
    "validation_diagnostics": {
        "role_ranking_enabled", "classification_metrics_enabled", "every_n_epochs",
        "max_events",
    },
    "paths": {"savedir", "training_manifest"},
    "training": {"resume_from_checkpoint"},
    "predicting": {
        "accelerator", "split", "checkpoint", "save_as", "batch_size",
        "chunk_size_events", "max_events", "source_indices_file",
        "memory_log_every_batches", "overwrite", "include_raw", "strategy",
    },
    "onnx_export": {"accelerator", "checkpoint", "save_as"},
}


def _choice(value: Any, *, name: str, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in allowed:
        choices = ", ".join(allowed)
        raise ValueError(f"{name} must be exactly one of: {choices}; got {value!r}.")
    return value


def configured_dataset_mode(cfg: DictConfig) -> str:
    return _choice(
        OmegaConf.select(cfg, "dataset.mode", default="random_split"),
        name="dataset.mode", allowed=DATASET_MODES,
    )


def _validate_schema(cfg: DictConfig) -> None:
    allowed_top = {"topology", "task", "loss", "tuning", "tuning_ancestry", *_SECTION_KEYS}
    unexpected = set(cfg) - allowed_top
    if unexpected:
        raise ValueError(f"Unsupported top-level configuration keys: {sorted(unexpected)}.")
    for section, allowed in _SECTION_KEYS.items():
        value = OmegaConf.select(cfg, section, default=None)
        if not isinstance(value, DictConfig):
            raise ValueError(f"Configuration section {section!r} must be a mapping.")
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unsupported {section} configuration keys: {sorted(unknown)}.")

    mode = configured_dataset_mode(cfg)
    if mode == "random_split":
        split = OmegaConf.select(cfg, "dataset.split", default=None)
        if not isinstance(split, DictConfig):
            raise ValueError("dataset.mode=random_split requires dataset.split mapping.")
        allowed_split = {
            "train_fraction", "val_fraction", "test_fraction", "stratify", "seed",
            "cache_path", "require_existing",
        }
        unknown_split = set(split) - allowed_split
        if unknown_split:
            raise ValueError(f"Unsupported dataset.split keys: {sorted(unknown_split)}.")
        if not OmegaConf.select(cfg, "dataset.train_set", default=None):
            raise ValueError("random_split requires dataset.train_set.")
    else:
        for name in ("train_set", "val_set"):
            if not OmegaConf.select(cfg, f"dataset.{name}", default=None):
                raise ValueError(f"predefined_datasets requires dataset.{name}.")
        if cfg.dataset.train_set == cfg.dataset.val_set:
            raise ValueError("Training and validation dataset names must differ.")

    bool_paths = [
        "dataset.drop_last", "dataset.pin_memory", "dataset.persistent_workers",
        "early_stopping.enabled", "predicting.overwrite", "predicting.include_raw",
    ]
    if mode == "random_split":
        bool_paths += ["dataset.split.stratify", "dataset.split.require_existing"]
    for path in bool_paths:
        value = OmegaConf.select(cfg, path)
        if type(value) is not bool:
            raise TypeError(f"{path} must be a YAML boolean, got {value!r}.")


def canonical_topology(value: Any) -> str:
    """Validate the one topology spelling used by production HyPER."""
    return _choice(value, name="topology", allowed=CANONICAL_TOPOLOGIES)


def configured_topology(cfg: DictConfig) -> str:
    return canonical_topology(OmegaConf.select(cfg, "topology", default=None))


def configured_task(cfg: DictConfig) -> str:
    """Validate the scalar task field used by every standalone config."""
    return _choice(
        OmegaConf.select(cfg, "task", default=None),
        name="task", allowed=CANONICAL_TASKS,
    )


def task_flags(task: str) -> tuple[bool, bool]:
    """Return ``(classification_enabled, reconstruction_enabled)`` for a task."""
    task = _choice(task, name="task", allowed=CANONICAL_TASKS)
    return task in {"classification", "joint"}, task in {"reconstruction", "joint"}


def _required_weight(cfg: DictConfig, name: str) -> float:
    value = OmegaConf.select(cfg, f"loss.{name}", default=None)
    if value is None:
        raise ValueError(f"task={configured_task(cfg)!r} requires loss.{name}.")
    value = float(value)
    if value < 0:
        raise ValueError(f"loss.{name} must be non-negative.")
    return value


def validate_task_losses(cfg: DictConfig, task: str | None = None) -> None:
    """Require only the loss terms that exist for the selected model heads."""
    task = configured_task(cfg) if task is None else _choice(
        task, name="task", allowed=CANONICAL_TASKS
    )
    loss = OmegaConf.select(cfg, "loss", default=None)
    if task == "classification" and loss is None:
        return
    if not isinstance(loss, DictConfig):
        raise ValueError(f"task={task!r} requires a loss mapping.")
    names = set(loss.keys())
    expected = {
        "reconstruction": {"edge_weight", "hyperedge_weight"},
        "classification": set(),
        "joint": {"edge_weight", "hyperedge_weight", "classification_weight"},
    }[task]
    unexpected = names - expected
    if unexpected:
        raise ValueError(f"task={task!r} has irrelevant loss settings: {sorted(unexpected)}.")
    if task != "classification" and (
        _required_weight(cfg, "edge_weight") + _required_weight(cfg, "hyperedge_weight") <= 0
    ):
        raise ValueError(f"task={task!r} requires a positive reconstruction loss weight.")
    if task == "joint" and _required_weight(cfg, "classification_weight") <= 0:
        raise ValueError(f"task={task!r} requires loss.classification_weight > 0.")


def config_name(cfg: DictConfig) -> str:
    """Return the unique human-readable identifier implied by topology and task."""
    topology, task = configured_topology(cfg), configured_task(cfg)
    return f"{topology}_{task}"


def validate_runtime_config(cfg: DictConfig) -> tuple[str, str]:
    """Validate the compact, explicit choices defining a production run."""
    _validate_schema(cfg)
    topology = configured_topology(cfg)
    task = configured_task(cfg)
    if configured_dataset_mode(cfg) == "random_split":
        prediction_split = OmegaConf.select(cfg, "predicting.split", default=None)
        if prediction_split is not None:
            _choice(prediction_split, name="predicting.split", allowed=("train", "val", "test"))
    validate_task_losses(cfg, task)
    return topology, task
