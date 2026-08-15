#!/usr/bin/env python3
"""Write a representation-transfer profile from the canonical local products."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex

import numpy as np


TASKS = ("classification", "reconstruction", "joint")
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", choices=("ttbar1L", "ttH"), required=True)
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=REPOSITORY_ROOT / "local/checkpoints",
        help="Directory containing <topology>_<task> promoted-run links.",
    )
    parser.add_argument(
        "--run-tag", default="physics_selection_20260728T111408Z_retry1"
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def load_manifest(run: Path) -> dict:
    path = run / "run_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing promoted-run manifest: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Promoted-run manifest must be a mapping: {path}")
    return data


def local_product_path(
    run: Path, manifest: dict, key: str, *, required: bool, directory_ok: bool = False
) -> Path | None:
    raw = manifest.get(key)
    if raw is None:
        if required:
            raise KeyError(f"{run / 'run_manifest.json'} is missing required {key!r}.")
        return None
    recorded = Path(str(raw))
    if "training" in recorded.parts:
        relative = Path(*recorded.parts[recorded.parts.index("training"):])
    else:
        relative = Path(recorded.name)
    path = run / relative
    usable = path.is_file() or (directory_ok and path.is_dir() and any(path.iterdir()))
    if not usable:
        raise FileNotFoundError(
            f"Manifest {key}={recorded} is not available through canonical run {run}: {path}"
        )
    return path


def test_count(split: Path) -> int:
    if not split.is_file():
        raise FileNotFoundError(f"Missing canonical split cache: {split}")
    with np.load(split, allow_pickle=False) as data:
        if "test_idx" not in data.files:
            raise KeyError(f"{split} is missing required test_idx; keys={data.files}")
        return int(len(data["test_idx"]))


def q(value: object) -> str:
    return shlex.quote(str(value))


def main() -> int:
    args = parse_args()
    topology = args.topology
    checkpoint_root = args.checkpoint_root.expanduser().absolute()
    configs = {
        task: REPOSITORY_ROOT / "configs" / f"{topology}_{task}.yaml"
        for task in TASKS
    }
    runs = {task: checkpoint_root / f"{topology}_{task}" for task in TASKS}
    manifests = {task: load_manifest(run) for task, run in runs.items()}
    checkpoints = {
        task: local_product_path(run, manifests[task], "checkpoint_path", required=True)
        for task, run in runs.items()
    }
    predictions = {
        task: local_product_path(
            run, manifests[task], "prediction_output", required=True, directory_ok=True
        )
        for task, run in runs.items()
        if task != "classification"
    }
    for path in configs.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing standalone production config: {path}")

    data_root = REPOSITORY_ROOT / "local/data"
    h5_name = {
        "ttbar1L": "training_dataset_even.h5",
        "ttH": "hyper_converted_ttH_ttbb_train_10M_23May.h5",
    }[topology]
    h5 = data_root / topology / h5_name
    if not h5.is_file():
        raise FileNotFoundError(f"Missing canonical source H5: {h5}")
    graph_root = REPOSITORY_ROOT / "local/graph_dbs" / topology
    if not graph_root.is_dir():
        raise FileNotFoundError(f"Missing canonical graph DB directory: {graph_root}")
    split = data_root / "splits" / f"{topology}_full_schema4.npz"

    title = (
        r"$t\bar{t}$ single-lepton representation transfer"
        if topology == "ttbar1L"
        else r"$t\bar{t}H$ single-lepton representation transfer"
    )
    score_definition = (
        "p_top1 * p_top2 * p_W1 * p_W2"
        if topology == "ttbar1L"
        else "p_tlep * p_thad * p_Wlep * p_Whad * p_H"
    )
    values = {
        "REP_TOPOLOGY": topology,
        "REP_RUN_TAG": args.run_tag,
        "REP_TITLE": title,
        "REP_CLASS_CONFIG": configs["classification"],
        "REP_RECO_CONFIG": configs["reconstruction"],
        "REP_JOINT_CONFIG": configs["joint"],
        "REP_CLASS_RUN": runs["classification"],
        "REP_RECO_RUN": runs["reconstruction"],
        "REP_JOINT_RUN": runs["joint"],
        "REP_CLASS_CHECKPOINT": checkpoints["classification"],
        "REP_RECO_CHECKPOINT": checkpoints["reconstruction"],
        "REP_JOINT_CHECKPOINT": checkpoints["joint"],
        "REP_RECO_PREDICTIONS": predictions["reconstruction"],
        "REP_JOINT_PREDICTIONS": predictions["joint"],
        "REP_H5": h5,
        "REP_SPLIT_CACHE": split,
        "REP_DATASET_ROOT": graph_root,
        "REP_TEST_EVENTS": test_count(split),
        "REP_RECONSTRUCTION_SCORE_DEFINITION": score_definition,
    }
    output = args.output.expanduser().absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Generated by tools/create_hyper_representation_profile.py",
        f"# checkpoint_root={checkpoint_root}",
    ]
    lines.extend(f"{key}={q(value)}" for key, value in values.items())
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"profile={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
