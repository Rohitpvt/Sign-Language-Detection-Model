"""Unit 1: Mamdani Fuzzy Inference System (FIS) for steady-sign acceptance in live webcam mode."""

import numpy as np


def _trimf(x: float | np.ndarray, abc: tuple[float, float, float]) -> float | np.ndarray:
    a, b, c = abc
    left = np.ones_like(x, dtype=float) if a == b else (x - a) / (b - a)
    right = np.ones_like(x, dtype=float) if b == c else (c - x) / (c - b)
    val = np.minimum(left, right)
    return np.maximum(0.0, val)


def evaluate_fuzzy_gate(confidence: float, streak_ratio: float) -> tuple[float, str]:
    """
    Evaluate whether a predicted sign should be auto-appended using Mamdani fuzzy rules.

    Inputs:
        confidence: Softmax probability in [0, 1]
        streak_ratio: frames_held / target_hold_frames in [0, 1]
    Returns:
        (crisp_score in [0, 1], decision in {"AUTO_APPEND", "HOLD_VERIFY", "REJECT"})
    """
    conf = float(np.clip(confidence, 0.0, 1.0))
    streak = float(np.clip(streak_ratio, 0.0, 1.0))

    # Fuzzify inputs
    c_low = _trimf(conf, (0.0, 0.0, 0.60))
    c_med = _trimf(conf, (0.45, 0.70, 0.88))
    c_high = _trimf(conf, (0.75, 1.0, 1.0))

    s_short = _trimf(streak, (0.0, 0.0, 0.50))
    s_mod = _trimf(streak, (0.30, 0.60, 0.90))
    s_long = _trimf(streak, (0.70, 1.0, 1.0))

    # Fuzzy rules (Mamdani min-max)
    r_accept = max(min(c_high, s_long), min(c_high, s_mod) * 0.75)
    r_hold = max(min(c_med, s_long), min(c_med, s_mod), min(c_high, s_short))
    r_reject = max(c_low, min(c_med, s_short))

    # Defuzzify via centroid over [0, 1]
    z = np.linspace(0.0, 1.0, 101)
    out_reject = np.minimum(r_reject, _trimf(z, (0.0, 0.0, 0.45)))
    out_hold = np.minimum(r_hold, _trimf(z, (0.30, 0.55, 0.80)))
    out_accept = np.minimum(r_accept, _trimf(z, (0.65, 1.0, 1.0)))

    agg = np.maximum(out_reject, np.maximum(out_hold, out_accept))
    denom = float(agg.sum())
    score = float((z * agg).sum() / denom) if denom > 1e-8 else 0.0

    if score >= 0.72:
        return score, "AUTO_APPEND"
    if score >= 0.45:
        return score, "HOLD_VERIFY"
    return score, "REJECT"
