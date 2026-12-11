"""Verified 39-regime baseline specification and extended experimental regimes."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from tests.e2e_suite import RESULTS_DIR

PATTERN_METRICS_CSV: Path = RESULTS_DIR / "m4" / "pattern_metrics.csv"

# Config-to-environment mapping matching benchmarks/m2_ablation.py & m3_paper_bench.py.
CONFIG_SPECS: dict[str, dict[str, Any]] = {
    "K0": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
            "MSSPEC_GPU_GMRES_KERNEL": "k0_fp64_axial",
            "MSSPEC_GPU_GMRES_PREC": "fp64",
            "MSSPEC_GPU_POST": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 0, "phagen_cache": False,
    },
    "K1": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
            "MSSPEC_GPU_GMRES_KERNEL": "k1_tiled_gaunt",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_POST": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 0, "phagen_cache": False,
    },
    "K2": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
            "MSSPEC_GPU_GMRES_KERNEL": "k2_axial_onthefly",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_POST": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 0, "phagen_cache": False,
    },
    "K3_v3": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
            "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_POST": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 0, "phagen_cache": False,
    },
    "K5_ltrunc_1e2": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
            "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
            "MSSPEC_GPU_GMRES_PRUNE_TAU": "0",
            "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_POST": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 0, "phagen_cache": False,
    },
    "K5_combo": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
            "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
            "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3",
            "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_POST": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 0, "phagen_cache": False,
    },
    "K3_P1": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 120, "restart": 6, "gpu_post": 1, "phagen_cache": False,
    },
    "K3_P1_gpuPost": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 1, "phagen_cache": False,
    },
    "K3_P3_ord2": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
            "MSSPEC_GPU_GMRES_P3_ORDER": "2",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 1, "phagen_cache": False,
    },
    "BEST_P3_gpuPost": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
            "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3",
            "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
            "MSSPEC_GPU_GMRES_P3_ORDER": "2",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 1, "phagen_cache": False,
    },
    "BEST_P3_gpuPost_cachedPH": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
            "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3",
            "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
            "MSSPEC_GPU_GMRES_P3_ORDER": "2",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 1, "phagen_cache": True,
    },
    "K5_combo_P3_ord2": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
            "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3",
            "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
            "MSSPEC_GPU_GMRES_P3_ORDER": "2",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 1, "phagen_cache": False,
    },
    "K5_combo_P3_ord2_cachedPH": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
            "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3",
            "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
            "MSSPEC_GPU_GMRES_P3_ORDER": "2",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 1, "phagen_cache": True,
    },
    "K5_drop_P3_ord2": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
            "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3",
            "MSSPEC_GPU_GMRES_LTRUNC_TAU": "0",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
            "MSSPEC_GPU_GMRES_P3_ORDER": "2",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 1, "phagen_cache": False,
    },
    "K5_drop_1e2_P3_ord2": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
            "MSSPEC_GPU_GMRES_PRUNE_TAU": "1e-2",
            "MSSPEC_GPU_GMRES_LTRUNC_TAU": "0",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
            "MSSPEC_GPU_GMRES_P3_ORDER": "2",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 1, "phagen_cache": False,
    },
    "BEST_P2_core8": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
            "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3",
            "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "block_3d",
            "MSSPEC_GPU_GMRES_P2_K": "4",
            "MSSPEC_GPU_GMRES_P2_CORE": "8",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 120, "restart": 6, "gpu_post": 1, "phagen_cache": False,
    },
    "K5_combo_P2_core8": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
            "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3",
            "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "block_3d",
            "MSSPEC_GPU_GMRES_P2_K": "4",
            "MSSPEC_GPU_GMRES_P2_CORE": "8",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 60, "restart": 6, "gpu_post": 1, "phagen_cache": False,
    },
    "BEST_P2_core8_tol2e4": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
            "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3",
            "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "block_3d",
            "MSSPEC_GPU_GMRES_P2_K": "4",
            "MSSPEC_GPU_GMRES_P2_CORE": "8",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 2e-4, "cap": 120, "restart": 6, "gpu_post": 1, "phagen_cache": False,
    },
    "mp32_ref_tol4": {
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
            "MSSPEC_GPU_GMRES_PREC": "mp32_ref",
            "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
            "MSSPEC_GPU_GMRES_P3_ORDER": "2",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-4, "cap": 60, "restart": 6, "gpu_post": 1, "phagen_cache": False,
    },
}


def _reg(
    idx: int,
    case: str,
    scan: str,
    config: str,
    source: str,
    ref: str,
    na: int,
    n: int,
    nrhs: int,
    baseline_gsolve_s: float,
    baseline_wall_s: float,
    baseline_vram_mb: float,
    baseline_eps_2: float,
    *,
    cap_override: int | None = None,
    phagen_cache_override: bool | None = None,
) -> dict[str, Any]:
    spec = CONFIG_SPECS[config]
    return {
        "id": idx,
        "case": case,
        "scan": scan,
        "config": config,
        "source": source,
        "ref": ref,
        "n_dirs": 180 if scan == "polar" else 5269,
        "na": na,
        "n": n,
        "nrhs": nrhs,
        "env": dict(spec["env"]),
        "tol": float(spec["tol"]),
        "cap": int(cap_override if cap_override is not None else spec["cap"]),
        "restart": int(spec["restart"]),
        "gpu_post": int(spec["gpu_post"]),
        "phagen_cache": bool(spec["phagen_cache"] if phagen_cache_override is None else phagen_cache_override),
        "baseline_gsolve_s": float(baseline_gsolve_s),
        "baseline_wall_s": float(baseline_wall_s),
        "baseline_vram_mb": float(baseline_vram_mb),
        "baseline_eps_2": float(baseline_eps_2),
    }


# Complete 39-entry baseline table cross-joined from results/m4/pattern_metrics.csv,
# results/m2/summary.csv, and results/m3/summary.csv.
BASELINE_REGIMES: list[dict[str, Any]] = [
    _reg(1,  "C1_cu111_r45",     "polar",  "K3_v3",                     "M2", "cpu_lu",        28,  3411,   6,  0.080200, 1.542108,  985.6, 2.86720378e-04),
    _reg(2,  "C1_cu111_r45",     "polar",  "K5_combo",                  "M2", "cpu_lu",        28,  3411,   6,  0.085900, 1.563045,  985.6, 2.86397316e-04),
    _reg(3,  "C1_cu111_r45",     "stereo", "BEST_P3_gpuPost",           "M3", "cpu_lu",        28,  3411,   6,  0.037800, 0.674802,  967.6, 4.13457920e-04),
    _reg(4,  "C3_cu111_r95",     "polar",  "K0",                        "M2", "cpu_lu",        188, 22748,  6,  2.346300, 7.639951, 1209.6, 4.40486102e-04),
    _reg(5,  "C3_cu111_r95",     "polar",  "K1",                        "M2", "cpu_lu",        188, 22748,  6,  5.245300, 10.109727,1091.6, 4.40302410e-04),
    _reg(6,  "C3_cu111_r95",     "polar",  "K2",                        "M2", "cpu_lu",        188, 22748,  6,  5.759300, 10.562068,1067.6, 4.40427213e-04),
    _reg(7,  "C3_cu111_r95",     "polar",  "K3_v3",                     "M2", "cpu_lu",        188, 22748,  6,  0.355900, 5.214474, 1109.6, 4.40487636e-04),
    _reg(8,  "C3_cu111_r95",     "polar",  "K5_combo",                  "M2", "cpu_lu",        188, 22748,  6,  0.340600, 5.251462, 1111.6, 4.75279380e-04),
    _reg(9,  "C3_cu111_r95",     "polar",  "BEST_P3_gpuPost_cachedPH",  "M3", "cpu_lu",        188, 22748,  6,  0.161800, 0.651172, 1047.6, 4.17078404e-04),
    _reg(10, "C3_cu111_r95",     "stereo", "K3_P1_gpuPost",             "M3", "cpu_lu",        188, 22748,  6,  0.359700, 4.496712, 1109.6, 4.95266495e-04),
    _reg(11, "C3_cu111_r95",     "stereo", "BEST_P3_gpuPost_cachedPH",  "M3", "cpu_lu",        188, 22748,  6,  0.162100, 0.987247, 1047.6, 5.35304559e-04),
    _reg(12, "S4_cu111_rattled", "polar",  "K3_v3",                     "M2", "cpu_lu",        188, 21131,  6,  0.333700, 6.004134, 1411.6, 5.03812091e-04),
    _reg(13, "S4_cu111_rattled", "polar",  "K5_ltrunc_1e2",             "M2", "cpu_lu",        188, 21131,  6,  0.290100, 5.998425, 1411.6, 4.81245665e-04),
    _reg(14, "S4_cu111_rattled", "polar",  "K5_combo",                  "M2", "cpu_lu",        188, 21131,  6,  0.318100, 5.986442, 1413.6, 4.25350043e-04),
    _reg(15, "C6_cu111_r120",    "polar",  "BEST_P3_gpuPost_cachedPH",  "M3", "mp32_ref_tol4", 356, 43076,  6,  0.552100, 2.031757, 1131.6, 3.89282374e-04),
    _reg(16, "C6_cu111_r120",    "stereo", "BEST_P3_gpuPost_cachedPH",  "M3", "mp32_ref_tol4", 356, 43076,  6,  0.548600, 2.483860, 1131.6, 5.02886873e-04),
    _reg(17, "C7_cu111_r140",    "polar",  "BEST_P3_gpuPost_cachedPH",  "M3", "mp32_ref_tol4", 534, 64614,  6,  1.246100, 4.328343, 1251.6, 4.13363189e-04),
    _reg(18, "C7_cu111_r140",    "stereo", "BEST_P3_gpuPost_cachedPH",  "M3", "mp32_ref_tol4", 534, 64614,  6,  1.249900, 4.992502, 1251.6, 5.62813174e-04),
    _reg(19, "C8_cu111_r165",    "polar",  "K3_P3_ord2",                "M3", "mp32_ref_tol4", 852, 103092, 6,  5.441300, 12.935783,1513.6, 4.44918621e-04, phagen_cache_override=True),
    _reg(20, "C8_cu111_r165",    "polar",  "K5_combo_P3_ord2_cachedPH", "M3", "mp32_ref_tol4", 852, 103092, 6,  3.381100, 10.859735,1523.6, 4.99573015e-04),
    _reg(21, "C8_cu111_r165",    "polar",  "K5_drop_1e2_P3_ord2",       "M3", "mp32_ref_tol4", 852, 103092, 6,  3.180000, 10.643099,1519.6, 4.21154113e-04, phagen_cache_override=True),
    _reg(22, "S1_w110_e6_r80",   "polar",  "K3_P1",                     "M3", "cpu_lu",        82,  2050,   14, 0.136800, 1.231438,  967.6, 1.01542174e-03, cap_override=120),
    _reg(23, "S1_w110_e6_r80",   "polar",  "BEST_P2_core8",             "M3", "cpu_lu",        82,  2050,   14, 0.114700, 1.214547, 1005.6, 6.11082496e-04, cap_override=120),
    _reg(24, "S1_w110_e6_r80",   "polar",  "BEST_P2_core8_tol2e4",      "M3", "cpu_lu",        82,  2050,   14, 0.128300, 1.222192, 1005.6, 1.32481924e-04, cap_override=120),
    _reg(25, "S2_ir111_e26_r90", "polar",  "K3_P1",                     "M3", "cpu_lu",        119, 5675,   14, 0.258200, 2.038245,  999.6, 5.34404209e-04, cap_override=120),
    _reg(26, "S2_ir111_e26_r90", "polar",  "BEST_P2_core8",             "M3", "cpu_lu",        119, 5675,   14, 0.126200, 1.907336, 1037.6, 5.30649541e-04, cap_override=120),
    _reg(27, "S3_rh111_e27_r90", "polar",  "K3_P1",                     "M3", "cpu_lu",        131, 6315,   10, 0.197500, 2.121322,  991.6, 3.69509878e-04, cap_override=120),
    _reg(28, "S3_rh111_e27_r90", "polar",  "BEST_P2_core8",             "M3", "cpu_lu",        131, 6315,   10, 0.102500, 2.035523, 1029.6, 5.00616877e-04, cap_override=120),
    _reg(29, "H3_cu111_e500_r60","polar",  "K3_P3_ord2",                "M3", "cpu_lu",        49,  15526,  6,  0.178400, 1.078355, 1007.6, 4.93252042e-04),
    _reg(30, "H3_cu111_e500_r60","polar",  "K5_combo_P3_ord2",          "M3", "cpu_lu",        49,  15526,  6,  0.190900, 1.073721, 1007.6, 3.41771743e-04),
    _reg(31, "H1_cu111_e300_r95","polar",  "K3_P3_ord2",                "M3", "mp32_ref_tol4", 188, 38994,  6,  0.329800, 4.833857, 1119.6, 6.33068402e-04),
    _reg(32, "H1_cu111_e300_r95","polar",  "K5_combo_P3_ord2",          "M3", "mp32_ref_tol4", 188, 38994,  6,  0.326800, 4.843496, 1121.6, 4.44585693e-04),
    _reg(33, "H2_cu111_e500_r95","polar",  "K3_P3_ord2",                "M3", "mp32_ref_tol4", 188, 59617,  6,  3.541500, 9.409769, 1227.6, 6.88483572e-04),
    _reg(34, "H2_cu111_e500_r95","polar",  "K5_combo_P3_ord2",          "M3", "mp32_ref_tol4", 188, 59617,  6,  3.807900, 9.665641, 1229.6, 4.19680783e-04),
    _reg(35, "M1_mgo001_r95",    "polar",  "K5_combo_P3_ord2",          "M3", "cpu_lu",        229, 21132,  6,  0.143500, 4.943532,  993.6, 1.03191652e-03),
    _reg(36, "M1_mgo001_r95",    "polar",  "K5_drop_P3_ord2",           "M3", "cpu_lu",        229, 21132,  6,  0.160200, 4.961117,  993.6, 9.77550229e-04),
    _reg(37, "M1_mgo001_r95",    "polar",  "K5_combo_P2_core8",         "M3", "cpu_lu",        229, 21132,  6,  0.198300, 5.094566, 1121.6, 4.96168908e-04),
    _reg(38, "M2_gaas110_r95",   "polar",  "K5_combo_P3_ord2",          "M3", "cpu_lu",        91,  10759,  10, 0.080800, 1.413623,  999.6, 3.78606293e-04),
    _reg(39, "M3_srtio3_001_r90","polar",  "K5_combo_P3_ord2",          "M3", "cpu_lu",        210, 21486,  6,  0.203600, 4.428143, 1001.6, 8.38858641e-04),
]

SMOKE_REGIME_KEYS: tuple[tuple[str, str, str], ...] = (
    ("C1_cu111_r45", "polar", "K3_v3"),
    ("C1_cu111_r45", "stereo", "BEST_P3_gpuPost"),
    ("S4_cu111_rattled", "polar", "K5_combo"),
    ("S1_w110_e6_r80", "polar", "BEST_P2_core8"),
    ("H3_cu111_e500_r60", "polar", "K5_combo_P3_ord2"),
    ("M2_gaas110_r95", "polar", "K5_combo_P3_ord2"),
)

EXTENDED_REGIMES: list[dict[str, Any]] = [
    {
        "id": "exp_cu807_r95_p2",
        "suite": "exp_cu807",
        "anchor": True,
        "cluster": {"kind": "exp_cu807", "radius_a": 9.5, "emitter_plane": 2},
        "expected_na": 278,
        "scan_kind": "polar",
        "level": "2p",
        "ke": 807.2,
        "phis": [0.0, 60.0],
        "theta_linspace": [-90.0, 89.0, 180],
        "malloc": {"NPH_M": 400000, "NDIM_M": 1200000},
        "params": {
            "source": {"energy": 1740.0},
            "calculation": {"vibrational_damping": None},
        },
        "env": dict(CONFIG_SPECS["BEST_P3_gpuPost"]["env"]),
        "tol": 1e-3, "cap": 60, "restart": 6, "phagen_cache": True,
        "ref_type": "mp32_ref_tol4",
        "baseline_gsolve_s": 19.1993,
        "baseline_wall_s": 71.6376,
        "baseline_vram_mb": 747.2,
    },
    {
        "id": "exp_ag001_r55_p1",
        "suite": "exp_ag001",
        "anchor": True,
        "cluster": {"kind": "exp_ag001", "radius_a": 5.5, "plane_idx": 1},
        "expected_na": 38,
        "scan_kind": "stereo",
        "level": "3d",
        "ke": 1118.70,
        "theta_linspace": [0.0, 72.0, 37],
        "phi_linspace": [0.0, 360.0, 181],
        "malloc": {"NPH_M": 400000, "NDIM_M": 1200000},
        "params": {
            "source": {"energy": 1486.6},
            "calculation": {
                "vibrational_damping": "debye_waller",
                "use_debye_model": True,
                "temperature": 300.0,
                "debye_temperature": 225.0,
            },
        },
        "env": dict(CONFIG_SPECS["BEST_P3_gpuPost"]["env"]),
        "tol": 1e-3, "cap": 60, "restart": 6, "phagen_cache": True,
        "ref_type": "cpu_lu",
        "baseline_gsolve_s": 1.4767,
        "baseline_wall_s": 3.338628,
        "baseline_vram_mb": 204.6,
    },
    {
        "id": "exp_au2sn_r90_em0",
        "suite": "exp_au2sn",
        "anchor": True,
        "cluster": {"kind": "exp_au2sn", "radius_a": 9.0, "emitter_idx": 0},
        "expected_na": 96,
        "scan_kind": "stereo",
        "level": "4d",
        "ke": 211.7,
        "theta_linspace": [2.0, 72.0, 36],
        "phi_linspace": [0.0, 358.2, 200],
        "malloc": {"NPH_M": 400000, "NDIM_M": 1200000},
        "polarization": "linear_qOz",
        "params": {
            "source": {"energy": 236.0, "theta": 55.0, "phi": 0.0},
            "muffintin": {"interstitial_potential": 15.7},
            "calculation": {
                "vibrational_damping": "debye_waller",
                "use_debye_model": True,
                "temperature": 300.0,
                "debye_temperature": 170.0,
            },
        },
        "env": {**CONFIG_SPECS["BEST_P3_gpuPost"]["env"], "MSSPEC_DEBYE_QD": "1.5174"},
        "tol": 1e-3, "cap": 40, "restart": 6, "phagen_cache": True,
        "ref_type": "cpu_lu",
        "baseline_gsolve_s": 0.1371,
        "baseline_wall_s": 1.3927,
        "baseline_vram_mb": 590.5,
    },
    {
        "id": "exp_au2sn_r130_em0",
        "suite": "exp_au2sn",
        "anchor": True,
        "cluster": {"kind": "exp_au2sn", "radius_a": 13.0, "emitter_idx": 0},
        "expected_na": 217,
        "scan_kind": "stereo",
        "level": "4d",
        "ke": 211.7,
        "theta_linspace": [2.0, 72.0, 36],
        "phi_linspace": [0.0, 358.2, 200],
        "malloc": {"NPH_M": 400000, "NDIM_M": 1200000},
        "polarization": "linear_qOz",
        "params": {
            "source": {"energy": 236.0, "theta": 55.0, "phi": 0.0},
            "muffintin": {"interstitial_potential": 15.7},
            "calculation": {
                "vibrational_damping": "debye_waller",
                "use_debye_model": True,
                "temperature": 300.0,
                "debye_temperature": 170.0,
            },
        },
        "env": {**CONFIG_SPECS["BEST_P3_gpuPost"]["env"], "MSSPEC_DEBYE_QD": "1.5174"},
        "tol": 1e-3, "cap": 40, "restart": 6, "phagen_cache": True,
        "ref_type": "mp32_ref_tol4",
        "baseline_gsolve_s": 0.808,
        "baseline_wall_s": 4.7606,
        "baseline_vram_mb": 1324.5,
    },
    {
        "id": "exp_sbag111_hv80_cfg1",
        "suite": "exp_sbag111",
        "anchor": True,
        "cluster": {"kind": "exp_sbag111", "cfg": "cfg1", "radius_a": 13.0},
        "expected_na": 314,
        "scan_kind": "azimuthal",
        "level": "4d",
        "ke": 47.0,
        "theta": 40.0,
        "phi_linspace": [0.0, 120.0, 41],
        "malloc": {"NPH_M": 200000, "NDIM_M": 400000},
        "polarization": "linear_qOz",
        "params": {
            "source": {"energy": 80.0, "theta": 45.0, "phi": 0.0},
            "muffintin": {"interstitial_potential": 20.0},
            "calculation": {"vibrational_damping": None},
        },
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "block_3d",
            "MSSPEC_GPU_GMRES_P2_K": "4",
            "MSSPEC_GPU_GMRES_P2_CORE": "8",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 120, "restart": 6, "phagen_cache": True,
        "ref_type": "cpu_lu",
        "baseline_gsolve_s": 0.8371,
        "baseline_wall_s": 1.5903,
        "baseline_vram_mb": 623.6,
    },
    {
        "id": "exp_sbag111_hv90_cfg1",
        "suite": "exp_sbag111",
        "anchor": True,
        "cluster": {"kind": "exp_sbag111", "cfg": "cfg1", "radius_a": 13.0},
        "expected_na": 314,
        "scan_kind": "azimuthal",
        "level": "4d",
        "ke": 57.0,
        "theta": 40.0,
        "phi_linspace": [0.0, 120.0, 41],
        "malloc": {"NPH_M": 200000, "NDIM_M": 400000},
        "polarization": "linear_qOz",
        "params": {
            "source": {"energy": 90.0, "theta": 45.0, "phi": 0.0},
            "muffintin": {"interstitial_potential": 20.0},
            "calculation": {"vibrational_damping": None},
        },
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "block_3d",
            "MSSPEC_GPU_GMRES_P2_K": "4",
            "MSSPEC_GPU_GMRES_P2_CORE": "8",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 120, "restart": 6, "phagen_cache": True,
        "ref_type": "cpu_lu",
        "baseline_gsolve_s": 1.0912,
        "baseline_wall_s": 1.992,
        "baseline_vram_mb": 669.6,
    },
    # Full-sweep entries activated only with --extended-full
    {
        "id": "exp_ag001_r70_p1",
        "suite": "exp_ag001",
        "anchor": False,
        "cluster": {"kind": "exp_ag001", "radius_a": 7.0, "plane_idx": 1},
        "expected_na": 66,
        "scan_kind": "stereo",
        "level": "3d",
        "ke": 1118.70,
        "theta_linspace": [0.0, 72.0, 37],
        "phi_linspace": [0.0, 360.0, 181],
        "malloc": {"NPH_M": 400000, "NDIM_M": 1200000},
        "params": {
            "source": {"energy": 1486.6},
            "calculation": {
                "vibrational_damping": "debye_waller",
                "use_debye_model": True,
                "temperature": 300.0,
                "debye_temperature": 225.0,
            },
        },
        "env": dict(CONFIG_SPECS["BEST_P3_gpuPost"]["env"]),
        "tol": 1e-3, "cap": 60, "restart": 6, "phagen_cache": True,
        "ref_type": "mp32_ref_tol4",
        "baseline_gsolve_s": 7.9106,
        "baseline_wall_s": 14.0,
        "baseline_vram_mb": 288.8,
    },
    {
        "id": "exp_sbag111_hv80_cfg2",
        "suite": "exp_sbag111",
        "anchor": False,
        "cluster": {"kind": "exp_sbag111", "cfg": "cfg2", "radius_a": 13.0},
        "expected_na": 314,
        "scan_kind": "azimuthal",
        "level": "4d",
        "ke": 47.0,
        "theta": 40.0,
        "phi_linspace": [0.0, 120.0, 41],
        "malloc": {"NPH_M": 200000, "NDIM_M": 400000},
        "polarization": "linear_qOz",
        "params": {
            "source": {"energy": 80.0, "theta": 45.0, "phi": 0.0},
            "muffintin": {"interstitial_potential": 20.0},
            "calculation": {"vibrational_damping": None},
        },
        "env": {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "block_3d",
            "MSSPEC_GPU_GMRES_P2_K": "4",
            "MSSPEC_GPU_GMRES_P2_CORE": "8",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        },
        "tol": 1e-3, "cap": 120, "restart": 6, "phagen_cache": True,
        "ref_type": "cpu_lu",
        "baseline_gsolve_s": 0.6675,
        "baseline_wall_s": 1.2515,
        "baseline_vram_mb": 623.6,
    },
]


def validate_regimes_against_csv() -> dict[str, Any]:
    """Assert exact 39-row, 15-case, 19-ref schema & values against results/m4/pattern_metrics.csv."""
    if not PATTERN_METRICS_CSV.exists():
        raise FileNotFoundError(f"Missing baseline CSV: {PATTERN_METRICS_CSV}")

    with PATTERN_METRICS_CSV.open(newline="", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))

    expected_cols = [
        "case", "scan", "config", "source", "ref", "n_dirs",
        "eps_2", "eps_2_pct", "eps_inf", "eps_inf_pct", "R_pendry", "R2", "one_minus_r",
    ]
    if not csv_rows or list(csv_rows[0].keys()) != expected_cols:
        raise AssertionError(f"Unexpected pattern_metrics.csv columns: {list(csv_rows[0].keys()) if csv_rows else []}")

    if len(csv_rows) != 39:
        raise AssertionError(f"Expected 39 rows in pattern_metrics.csv, got {len(csv_rows)}")
    if len(BASELINE_REGIMES) != 39:
        raise AssertionError(f"Expected 39 entries in BASELINE_REGIMES, got {len(BASELINE_REGIMES)}")

    unique_cases = {r["case"] for r in csv_rows}
    unique_refs = {(r["case"], r["scan"]) for r in csv_rows}
    if len(unique_cases) != 15:
        raise AssertionError(f"Expected 15 unique cases, got {len(unique_cases)}")
    if len(unique_refs) != 19:
        raise AssertionError(f"Expected 19 unique (case, scan) ref pairs, got {len(unique_refs)}")

    for i, (crow, breg) in enumerate(zip(csv_rows, BASELINE_REGIMES), 1):
        for field in ("case", "scan", "config", "source", "ref"):
            if crow[field] != breg[field]:
                raise AssertionError(f"Row {i} mismatch on {field}: CSV={crow[field]} vs table={breg[field]}")
        if int(crow["n_dirs"]) != breg["n_dirs"]:
            raise AssertionError(f"Row {i} n_dirs mismatch: CSV={crow['n_dirs']} vs table={breg['n_dirs']}")
        csv_eps2 = float(crow["eps_2"])
        if not math.isclose(csv_eps2, breg["baseline_eps_2"], rel_tol=1e-6, abs_tol=1e-12):
            raise AssertionError(f"Row {i} eps_2 mismatch: CSV={csv_eps2} vs table={breg['baseline_eps_2']}")
        if crow["scan"] == "polar" and not crow["R_pendry"]:
            raise AssertionError(f"Row {i} polar missing R_pendry")
        if crow["scan"] == "stereo" and crow["R_pendry"] != "":
            raise AssertionError(f"Row {i} stereo expected empty R_pendry")

    return {
        "passed": True,
        "rows": len(csv_rows),
        "cases": len(unique_cases),
        "ref_pairs": len(unique_refs),
        "cpu_lu_pairs": len({(r["case"], r["scan"]) for r in csv_rows if r["ref"] == "cpu_lu"}),
        "mp32_ref_pairs": len({(r["case"], r["scan"]) for r in csv_rows if r["ref"] == "mp32_ref_tol4"}),
    }
