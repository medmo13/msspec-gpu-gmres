"""Exact pattern metrics and accuracy assertions matching m4_jctc_enrichment.py."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_5_metrics(
    cs: np.ndarray,
    ref: np.ndarray,
    theta: np.ndarray | None = None,
    is_polar: bool = True,
) -> dict[str, float]:
    """Compute exact 5-metric suite from benchmarks/m4_jctc_enrichment.py."""
    cs_arr = np.asarray(cs, dtype=np.float64)
    ref_arr = np.asarray(ref, dtype=np.float64)
    if cs_arr.shape != ref_arr.shape:
        raise ValueError(f"Shape mismatch: cs={cs_arr.shape} vs ref={ref_arr.shape}")

    ref_norm = float(np.linalg.norm(ref_arr))
    eps2 = float(np.linalg.norm(cs_arr - ref_arr) / ref_norm) if ref_norm > 0.0 else 0.0

    ref_max = float(np.max(np.abs(ref_arr)))
    denom_inf = np.maximum(np.abs(ref_arr), 0.01 * ref_max) if ref_max > 0.0 else np.ones_like(ref_arr)
    eps_inf = float(np.max(np.abs(cs_arr - ref_arr) / denom_inf))

    var_denom = float(np.sum((ref_arr - np.mean(ref_arr)) ** 2))
    r2 = float(np.sqrt(np.sum((cs_arr - ref_arr) ** 2) / var_denom)) if var_denom > 0.0 else 0.0

    if np.std(cs_arr) > 0.0 and np.std(ref_arr) > 0.0:
        one_minus_r = float(1.0 - np.corrcoef(cs_arr, ref_arr)[0, 1])
    else:
        one_minus_r = 0.0 if np.allclose(cs_arr, ref_arr) else 1.0

    if is_polar and theta is not None and len(theta) == 180 and np.all(np.diff(theta) > 0):
        v = 0.05 * ref_max
        di = np.gradient(cs_arr, theta)
        di_ref = np.gradient(ref_arr, theta)
        l_vec = di / (cs_arr ** 2 + v ** 2)
        l_ref = di_ref / (ref_arr ** 2 + v ** 2)
        denom = float(np.sum(l_vec ** 2 + l_ref ** 2))
        r_pendry = float(np.sum((l_vec - l_ref) ** 2) / denom) if denom > 0.0 else 0.0
    else:
        r_pendry = float("nan")

    return {
        "eps_2": eps2,
        "eps_2_pct": 100.0 * eps2,
        "eps_inf": eps_inf,
        "eps_inf_pct": 100.0 * eps_inf,
        "R_pendry": r_pendry,
        "R2": r2,
        "one_minus_r": one_minus_r,
    }


def validate_cross_section(cs: np.ndarray, expected_len: int | None = None) -> tuple[bool, str]:
    arr = np.asarray(cs, dtype=np.float64)
    if arr.size == 0:
        return False, "empty cross_section"
    if expected_len is not None and len(arr) != expected_len:
        return False, f"expected length {expected_len}, got {len(arr)}"
    if not np.all(np.isfinite(arr)):
        return False, "non-finite values in cross_section"
    if not np.all(arr >= 0.0):
        return False, f"negative cross_section values (min={float(np.min(arr)):.3e})"
    return True, "ok"


def validate_coordinate_parity(a: np.ndarray, b: np.ndarray, label: str = "coord") -> tuple[bool, str]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        return False, f"{label} shape mismatch: {arr_a.shape} vs {arr_b.shape}"
    if not (np.array_equal(arr_a, arr_b) or np.allclose(arr_a, arr_b, rtol=0.0, atol=1e-12)):
        max_d = float(np.max(np.abs(arr_a - arr_b)))
        return False, f"{label} value mismatch (max_diff={max_d:.3e})"
    return True, "ok"


def check_accuracy_gate(eps_2: float, threshold: float = 0.10) -> bool:
    return bool(math.isfinite(eps_2) and eps_2 < threshold)


def max_abs_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    denom = float(np.max(np.abs(bb)))
    return float(np.max(np.abs(aa - bb)) / denom) if denom > 0.0 else float(np.max(np.abs(aa - bb)))
