"""Validation of predefined datasets for Optuna tuning."""

from pathlib import Path
import json

import h5py
import numpy as np


def validate_predefined_tuning_datasets(
    cfg, *, training_count, validation_count
):
    """Validate dedicated training and validation datasets."""

    if cfg.dataset.mode != "predefined_datasets":
        raise ValueError("Expected predefined_datasets mode.")

    root = Path(str(cfg.dataset.root))

    train_name = str(cfg.dataset.train_set)
    val_name = str(cfg.dataset.val_set)

    if train_name == val_name:
        raise ValueError("Training and validation must be distinct.")

    if cfg.dataset.predict_set is not None:
        raise ValueError("Prediction dataset must not be used in tuning.")

    for name, expected in [
        (train_name, training_count),
        (val_name, validation_count),
    ]:
        path = root / f"{name}.h5"
        metadata_path = root / f"{name}.cache" / "metadata.json"

        if not path.is_file():
            raise FileNotFoundError(path)

        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)

        with h5py.File(path, "r") as handle:
            labels = np.asarray(handle["LABELS/GLOBAL"]).reshape(-1)

        if len(labels) != expected:
            raise ValueError(
                f"{path}: expected {expected} events, "
                f"found {len(labels)}"
            )

        classes, counts = np.unique(labels, return_counts=True)

        if set(classes.tolist()) != {0, 1}:
            raise ValueError(f"{path}: expected both classes.")

        metadata = json.loads(metadata_path.read_text())

        if int(metadata["size"]) != expected:
            raise ValueError(f"{path}: cache size mismatch.")

        print(
            f"Validated {name}: {expected:,} events, "
            f"class counts={dict(zip(classes.tolist(), counts.tolist()))}"
        )
