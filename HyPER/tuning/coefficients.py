"""Translate tuning-level alpha/beta values into production loss weights."""

from __future__ import annotations

import math


ALPHA_GRID = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
BETA_GRID = (0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.30, 0.50, 0.70)


def loss_coefficients(alpha: float, beta: float) -> dict[str, float]:
    alpha = float(alpha)
    beta = float(beta)
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be finite and in [0, 1].")
    if not math.isfinite(beta) or not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be finite and in [0, 1].")
    values = {
        "edge_weight": (1.0 - beta) * (1.0 - alpha),
        "hyperedge_weight": (1.0 - beta) * alpha,
        "classification_weight": beta,
    }
    if not math.isclose(sum(values.values()), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ArithmeticError("Translated HyPER loss coefficients do not sum to one.")
    return values
