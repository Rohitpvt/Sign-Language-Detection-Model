"""Mamdani Fuzzy Inference System for steady-sign acceptance in live webcam mode."""

import numpy as np


def _trimf(x: float | np.ndarray, abc: tuple[float, float, float]) -> float | np.ndarray:
    a, b, c = abc
    left = np.ones_like(x, dtype=float) if a == b else (x - a) / (b - a)
    right = np.ones_like(x, dtype=float) if b == c else (c - x) / (c - b)
    return np.maximum(0.0, np.minimum(left, right))


def evaluate_fuzzy_gate(confidence: float, streak_ratio: float) -> tuple[float, str]:
    """Combine softmax confidence and frame-hold streak ratio into AUTO_APPEND / HOLD_VERIFY / REJECT."""
    conf = float(np.clip(confidence, 0.0, 1.0))
    streak = float(np.clip(streak_ratio, 0.0, 1.0))

    c_low = _trimf(conf, (0.0, 0.0, 0.60))
    c_med = _trimf(conf, (0.45, 0.70, 0.88))
    c_high = _trimf(conf, (0.75, 1.0, 1.0))

    s_short = _trimf(streak, (0.0, 0.0, 0.50))
    s_mod = _trimf(streak, (0.30, 0.60, 0.90))
    s_long = _trimf(streak, (0.70, 1.0, 1.0))

    r_accept = max(min(c_high, s_long), min(c_high, s_mod) * 0.75)
    r_hold = max(min(c_med, s_long), min(c_med, s_mod), min(c_high, s_short))
    r_reject = max(c_low, min(c_med, s_short))

    z = np.linspace(0.0, 1.0, 101)
    agg = np.maximum(
        np.minimum(r_reject, _trimf(z, (0.0, 0.0, 0.45))),
        np.maximum(
            np.minimum(r_hold, _trimf(z, (0.30, 0.55, 0.80))),
            np.minimum(r_accept, _trimf(z, (0.65, 1.0, 1.0))),
        ),
    )
    denom = float(agg.sum())
    score = float((z * agg).sum() / denom) if denom > 1e-8 else 0.0

    if score >= 0.72:
        return score, "AUTO_APPEND"
    if score >= 0.45:
        return score, "HOLD_VERIFY"
    return score, "REJECT"
