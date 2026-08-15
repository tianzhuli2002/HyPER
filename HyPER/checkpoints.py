"""Shared checkpoint selection and metadata helpers."""

from __future__ import annotations

from pathlib import Path

import torch


def resolve_checkpoint(
    selector: str | None,
    *,
    purpose: str = "Checkpoint",
) -> Path:
    if selector is None or not str(selector).strip():
        raise ValueError(f"{purpose} requires an explicit checkpoint path.")
    path = Path(str(selector)).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{purpose} is not a file: {path}")
    return path.resolve()


def checkpoint_metadata(path: str | Path) -> dict:
    path = Path(path)
    checkpoint = torch.load(path, map_location="cpu")
    callbacks = checkpoint.get("callbacks", {})
    monitor = score = None
    for state in callbacks.values():
        if isinstance(state, dict) and state.get("monitor") and "best_model_score" in state:
            monitor = state.get("monitor")
            value = state.get("best_model_score")
            if value is not None:
                score = float(value)
            break
    allowed = {"val_loss", "val_reconstruction_loss", "val_classification_loss"}
    if monitor not in allowed or score is None:
        raise RuntimeError(
            f"Checkpoint {path} does not contain a valid finite monitored callback score; "
            f"found monitor={monitor!r}, score={score!r}."
        )
    return {
        "checkpoint_path": str(path.resolve()),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_global_step": checkpoint.get("global_step"),
        "checkpoint_monitor": monitor,
        "checkpoint_score": score,
    }
