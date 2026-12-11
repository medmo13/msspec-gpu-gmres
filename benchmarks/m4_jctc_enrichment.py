#!/usr/bin/env python3
"""Phase 2 JCTC enrichment suite (zero solver edits, strictly under results/m4/):

1. provenance.json        : Full hardware/OS/compiler/library/flag provenance.
2. pattern_metrics.csv    : All 5 pattern metrics (eps_2, eps_inf, polar Pendry R, R2, 1-r)
                            across all benchmark regimes plus saved polar_curves.npz
                            and cluster_geometries.npz.
3. cpu_baselines_8t.csv   : Genuine 8-thread CPU baselines (OpenBLAS 8T for Dense LU,
                            OpenMP 8T + linear_solver_threads=8 for CPU GMRES), with
                            sequential execution, warm-up, and 1T-vs-8T parity verification.
4. spectral_radii.csv     : Spectral radius rho(K) via MsSpec EIG power method across clusters.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "msspec_src"
BENCH = ROOT / "benchmarks"
M2_RES = ROOT / "results" / "m2"
M3_RES = ROOT / "results" / "m3"
OUT_DIR = ROOT / "results" / "m4"
PH_CACHE = ROOT / ".work" / "m3_phagen_cache"
WORK_TMP = ROOT / ".work" / "tmp"
WORK_MPL = ROOT / ".work" / "mpl"

for d in (OUT_DIR, WORK_TMP, WORK_MPL, PH_CACHE):
    d.mkdir(parents=True, exist_ok=True)

CASES = {
    "C1_cu111_r45":      {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 4.5,  "ke": 150.0, "level": "3p", "rattle": 0.0,  "cap": 60},
    "C2_cu111_r75":      {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 7.5,  "ke": 150.0, "level": "3p", "rattle": 0.0,  "cap": 60},
    "C3_cu111_r95":      {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 9.5,  "ke": 150.0, "level": "3p", "rattle": 0.0,  "cap": 60},
    "S4_cu111_rattled":  {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 9.5,  "ke": 150.0, "level": "3p", "rattle": 0.08, "cap": 60},
    "C5_w110_r65":       {"formula": "W",   "structure": "bcc",        "a": 3.165, "emitter": "W",  "hkl": [1, 1, 0], "radius": 6.5,  "ke": 100.0, "level": "4f", "rattle": 0.0,  "cap": 60},
    "C6_cu111_r120":     {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 12.0, "ke": 150.0, "level": "3p", "rattle": 0.0,  "cap": 60},
    "C7_cu111_r140":     {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 14.0, "ke": 150.0, "level": "3p", "rattle": 0.0,  "cap": 60},
    "C8_cu111_r165":     {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 16.5, "ke": 150.0, "level": "3p", "rattle": 0.0,  "cap": 60},
    "S1_w110_e6_r80":    {"formula": "W",   "structure": "bcc",        "a": 3.165, "emitter": "W",  "hkl": [1, 1, 0], "radius": 8.0,  "ke": 6.0,   "level": "4f", "rattle": 0.0,  "cap": 120},
    "S2_ir111_e26_r90":  {"formula": "Ir",  "structure": "fcc",        "a": 3.839, "emitter": "Ir", "hkl": [1, 1, 1], "radius": 9.0,  "ke": 26.0,  "level": "4f", "rattle": 0.0,  "cap": 120},
    "S3_rh111_e27_r90":  {"formula": "Rh",  "structure": "fcc",        "a": 3.803, "emitter": "Rh", "hkl": [1, 1, 1], "radius": 9.0,  "ke": 27.0,  "level": "3d", "rattle": 0.0,  "cap": 120},
    "H3_cu111_e500_r60": {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 6.0,  "ke": 500.0, "level": "3p", "rattle": 0.0,  "cap": 60},
    "H1_cu111_e300_r95": {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 9.5,  "ke": 300.0, "level": "3p", "rattle": 0.0,  "cap": 60},
    "H2_cu111_e500_r95": {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 9.5,  "ke": 500.0, "level": "3p", "rattle": 0.0,  "cap": 60},
    "M1_mgo001_r95":     {"formula": "MgO", "structure": "rocksalt",   "a": 4.212, "emitter": "Mg", "hkl": [0, 0, 1], "radius": 9.5,  "ke": 150.0, "level": "2p", "rattle": 0.0,  "cap": 60},
    "M2_gaas110_r95":    {"formula": "GaAs","structure": "zincblende", "a": 5.653, "emitter": "Ga", "hkl": [1, 1, 0], "radius": 9.5,  "ke": 150.0, "level": "3d", "rattle": 0.0,  "cap": 60},
    "M3_srtio3_001_r90": {"custom": "perovskite_srtio3",               "a": 3.905, "emitter": "Ti", "hkl": [0, 0, 1], "radius": 9.0,  "ke": 150.0, "level": "2p", "rattle": 0.0,  "cap": 60},
}


def cmd_out(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True).strip()
    except Exception as ex:
        return f"ERR: {ex}"


def build_cluster_ase(c):
    sys.path.insert(0, str(SRC))
    from ase import Atoms
    from ase.build import bulk
    if c.get("custom") == "perovskite_srtio3":
        a = float(c["a"])
        cell = Atoms(
            symbols=["Sr", "Ti", "O", "O", "O"],
            scaled_positions=[
                [0.0, 0.0, 0.0], [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
            ],
            cell=[a, a, a], pbc=True,
        )
    else:
        cell = bulk(c["formula"], crystalstructure=c["structure"], a=c["a"], cubic=True)
    cell.set_tags([0 if s == c["emitter"] else 1 for s in cell.get_chemical_symbols()])
    normal = np.asarray(c["hkl"], float) @ cell.cell.reciprocal()
    normal /= np.linalg.norm(normal)
    heights = [
        abs(np.dot(cell.cell[i], np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3])))
        / np.linalg.norm(np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3]))
        for i in range(3)
    ]
    radius = float(c["radius"])
    reach = radius + 3 * max(cell.cell.lengths()) + 3.0
    reps = int(math.ceil(2 * reach / min(heights))) + 1
    block = cell.repeat((reps, reps, reps))
    block.positions -= block.positions.mean(axis=0)
    block.rotate(normal, (0, 0, 1), center=(0, 0, 0))
    z = block.positions[:, 2]
    tags = block.get_tags()
    window = np.hypot(block.positions[:, 0], block.positions[:, 1]) < reach * 0.5
    levels = np.unique(np.round(z[window & (np.abs(z) < 2 * max(cell.cell.lengths()))], 2))[::-1]
    surface = levels[np.argmin(np.abs(levels))]
    below = [lv for lv in levels if lv <= surface + 1e-6]
    holding = [lv for lv in below if np.any((np.abs(z - lv) < 0.02) & (tags == 0) & window)]
    emitter_level = holding[0]
    cands = np.where((np.abs(z - emitter_level) < 0.02) & (tags == 0))[0]
    emitter_idx = cands[int(np.argmin(np.hypot(block.positions[cands, 0], block.positions[cands, 1])))]
    block.positions -= block.positions[emitter_idx]
    r = np.linalg.norm(block.positions, axis=1)
    keep = (r <= radius) & (block.positions[:, 2] <= (surface - emitter_level) + 0.02)
    cl = block[keep]
    cl.absorber = int(np.where(np.linalg.norm(cl.positions, axis=1) < 1e-6)[0][0])
    cl.set_pbc(False)
    if float(c.get("rattle", 0.0)) > 0.0:
        rng = np.random.default_rng(42)
        pos = cl.positions.copy()
        disp = rng.normal(0.0, float(c["rattle"]), size=pos.shape)
        disp[cl.absorber] = 0.0
        cl.positions = pos + disp
    return cl


def step_provenance():
    import ctypes
    import numpy, scipy, ase, matplotlib
    try:
        libob = ctypes.CDLL("/usr/lib/x86_64-linux-gnu/libopenblas.so.0")
        ob_def_threads = int(libob.openblas_get_num_threads())
        ob_num_procs = int(libob.openblas_get_num_procs())
    except Exception:
        ob_def_threads = -1
        ob_num_procs = -1
    lscpu_txt = cmd_out("lscpu")
    cpu_model = ""
    cpus_log = ""
    for line in lscpu_txt.splitlines():
        if line.startswith("Model name:"):
            cpu_model = line.split(":", 1)[1].strip()
        elif line.startswith("CPU(s):"):
            cpus_log = line.split(":", 1)[1].strip()
    mem_total = cmd_out("free -h | awk '/^Mem:/ {print $2}'")
    gpu_info = cmd_out("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
    nm_gm = cmd_out(f"nm {SRC}/msspec/spec/fortran/build/phd_gm_noso_nosp_nosym/axb_mat_ms_la.o | grep -i gomp")
    ldd_mi = cmd_out(f"ldd {SRC}/msspec/spec/fortran/_phd_mi_noso_nosp_nosym.so | grep -E 'blas|lapack'")
    ldd_gm = cmd_out(f"ldd {SRC}/msspec/spec/fortran/_phd_gm_noso_nosp_nosym.so | grep -E 'blas|lapack|gomp|cuda|cublas|cusolver'")
    prov = {
        "cpu_model": cpu_model,
        "cpu_logical_threads": cpus_log,
        "openblas_default_threads": ob_def_threads,
        "openblas_num_procs": ob_num_procs,
        "ram_total": mem_total,
        "kernel": cmd_out("uname -r"),
        "os": cmd_out("lsb_release -ds"),
        "gpu_nvidia_smi": gpu_info,
        "device_probe_txt": (ROOT / "results" / "device_probe.txt").read_text().strip(),
        "gfortran": cmd_out("gfortran --version | head -n 1"),
        "nvcc": cmd_out("nvcc --version | tail -n 2"),
        "fflags_global": "-O2 -ffast-math",
        "fflags_axb_mat_ms_la": "-O2 -ffast-math -fno-finite-math-only -fopenmp",
        "nvcc_flags": "-arch=sm_86 -O3 -Xcompiler=-fPIC",
        "axb_mat_ms_la_gomp_symbols": nm_gm.splitlines(),
        "ldd_mi": ldd_mi.splitlines(),
        "ldd_gm": ldd_gm.splitlines(),
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "ase": ase.__version__,
        "matplotlib": matplotlib.__version__,
    }
    (OUT_DIR / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"Wrote provenance.json: {cpu_model}, GPU={gpu_info}")


def load_npz_curve(path: Path):
    d = np.load(path)
    if "cs" in d and "theta" in d:
        return np.asarray(d["theta"], float), np.asarray(d["cs"], float)
    return np.asarray(d["theta_0"], float), np.asarray(d["cs_0"], float)


def compute_5_metrics(cs: np.ndarray, ref: np.ndarray, theta: np.ndarray | None = None, is_polar: bool = True):
    eps2 = float(np.linalg.norm(cs - ref) / np.linalg.norm(ref))
    denom_inf = np.maximum(np.abs(ref), 0.01 * np.max(np.abs(ref)))
    eps_inf = float(np.max(np.abs(cs - ref) / denom_inf))
    r2 = float(np.sqrt(np.sum((cs - ref) ** 2) / np.sum((ref - np.mean(ref)) ** 2)))
    one_minus_r = float(1.0 - np.corrcoef(cs, ref)[0, 1])
    if is_polar and theta is not None and len(theta) == 180 and np.all(np.diff(theta) > 0):
        v = 0.05 * np.max(np.abs(ref))
        di = np.gradient(cs, theta)
        di_ref = np.gradient(ref, theta)
        l_vec = di / (cs ** 2 + v ** 2)
        l_ref = di_ref / (ref ** 2 + v ** 2)
        denom = float(np.sum(l_vec ** 2 + l_ref ** 2))
        r_pendry = float(np.sum((l_vec - l_ref) ** 2) / denom) if denom > 0 else 0.0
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


def step_pattern_metrics():
    specs = [
        # (case, scan, cfg, source, ref_label, test_npz, ref_npz)
        ("C1_cu111_r45", "polar", "K3_v3", "M2", "cpu_lu",
         M2_RES / "A_kernel_ladder/C1_cu111_r45/polar/K3_v3/result.npz",
         M2_RES / "A_kernel_ladder/C1_cu111_r45/polar/cpu_lu/result.npz"),
        ("C1_cu111_r45", "polar", "K5_combo", "M2", "cpu_lu",
         M2_RES / "A_kernel_ladder/C1_cu111_r45/polar/K5_combo/result.npz",
         M2_RES / "A_kernel_ladder/C1_cu111_r45/polar/cpu_lu/result.npz"),
        ("C1_cu111_r45", "stereo", "BEST_P3_gpuPost", "M3", "cpu_lu",
         M3_RES / "M3_4_extreme_stereo/C1_cu111_r45/stereo/BEST_P3_gpuPost/result.npz",
         M3_RES / "M3_4_extreme_stereo/C1_cu111_r45/stereo/cpu_lu/result.npz"),
        ("C3_cu111_r95", "polar", "K0", "M2", "cpu_lu",
         M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/K0/result.npz",
         M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/cpu_lu/result.npz"),
        ("C3_cu111_r95", "polar", "K1", "M2", "cpu_lu",
         M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/K1/result.npz",
         M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/cpu_lu/result.npz"),
        ("C3_cu111_r95", "polar", "K2", "M2", "cpu_lu",
         M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/K2/result.npz",
         M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/cpu_lu/result.npz"),
        ("C3_cu111_r95", "polar", "K3_v3", "M2", "cpu_lu",
         M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/K3_v3/result.npz",
         M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/cpu_lu/result.npz"),
        ("C3_cu111_r95", "polar", "K5_combo", "M2", "cpu_lu",
         M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/K5_combo/result.npz",
         M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/cpu_lu/result.npz"),
        ("C3_cu111_r95", "polar", "BEST_P3_gpuPost_cachedPH", "M3", "cpu_lu",
         M3_RES / "M3_1_combined_amdahl/C3_cu111_r95/polar/BEST_P3_gpuPost_cachedPH/result.npz",
         M3_RES / "M3_1_combined_amdahl/C3_cu111_r95/polar/cpu_lu/result.npz"),
        ("C3_cu111_r95", "stereo", "K3_P1_gpuPost", "M3", "cpu_lu",
         M3_RES / "M3_1_combined_amdahl/C3_cu111_r95/stereo/K3_P1_gpuPost/result.npz",
         M3_RES / "M3_1_combined_amdahl/C3_cu111_r95/stereo/cpu_lu/result.npz"),
        ("C3_cu111_r95", "stereo", "BEST_P3_gpuPost_cachedPH", "M3", "cpu_lu",
         M3_RES / "M3_1_combined_amdahl/C3_cu111_r95/stereo/BEST_P3_gpuPost_cachedPH/result.npz",
         M3_RES / "M3_1_combined_amdahl/C3_cu111_r95/stereo/cpu_lu/result.npz"),
        ("S4_cu111_rattled", "polar", "K3_v3", "M2", "cpu_lu",
         M2_RES / "A_kernel_ladder/S4_cu111_rattled/polar/K3_v3/result.npz",
         M2_RES / "A_kernel_ladder/S4_cu111_rattled/polar/cpu_lu/result.npz"),
        ("S4_cu111_rattled", "polar", "K5_ltrunc_1e2", "M2", "cpu_lu",
         M2_RES / "A_kernel_ladder/S4_cu111_rattled/polar/K5_ltrunc_1e2/result.npz",
         M2_RES / "A_kernel_ladder/S4_cu111_rattled/polar/cpu_lu/result.npz"),
        ("S4_cu111_rattled", "polar", "K5_combo", "M2", "cpu_lu",
         M2_RES / "A_kernel_ladder/S4_cu111_rattled/polar/K5_combo/result.npz",
         M2_RES / "A_kernel_ladder/S4_cu111_rattled/polar/cpu_lu/result.npz"),
        ("C6_cu111_r120", "polar", "BEST_P3_gpuPost_cachedPH", "M3", "mp32_ref_tol4",
         M3_RES / "M3_1_combined_amdahl/C6_cu111_r120/polar/BEST_P3_gpuPost_cachedPH/result.npz",
         M3_RES / "M3_1_combined_amdahl/C6_cu111_r120/polar/mp32_ref_tol4/result.npz"),
        ("C6_cu111_r120", "stereo", "BEST_P3_gpuPost_cachedPH", "M3", "mp32_ref_tol4",
         M3_RES / "M3_1_combined_amdahl/C6_cu111_r120/stereo/BEST_P3_gpuPost_cachedPH/result.npz",
         M3_RES / "M3_1_combined_amdahl/C6_cu111_r120/stereo/mp32_ref_tol4/result.npz"),
        ("C7_cu111_r140", "polar", "BEST_P3_gpuPost_cachedPH", "M3", "mp32_ref_tol4",
         M3_RES / "M3_1_combined_amdahl/C7_cu111_r140/polar/BEST_P3_gpuPost_cachedPH/result.npz",
         M3_RES / "M3_1_combined_amdahl/C7_cu111_r140/polar/mp32_ref_tol4/result.npz"),
        ("C7_cu111_r140", "stereo", "BEST_P3_gpuPost_cachedPH", "M3", "mp32_ref_tol4",
         M3_RES / "M3_1_combined_amdahl/C7_cu111_r140/stereo/BEST_P3_gpuPost_cachedPH/result.npz",
         M3_RES / "M3_1_combined_amdahl/C7_cu111_r140/stereo/mp32_ref_tol4/result.npz"),
        ("C8_cu111_r165", "polar", "K3_P3_ord2", "M3", "mp32_ref_tol4",
         M3_RES / "M3_4_extreme_stereo/C8_cu111_r165/polar/K3_P3_ord2/result.npz",
         M3_RES / "M3_4_extreme_stereo/C8_cu111_r165/polar/mp32_ref_tol4/result.npz"),
        ("C8_cu111_r165", "polar", "K5_combo_P3_ord2_cachedPH", "M3", "mp32_ref_tol4",
         M3_RES / "M3_4_extreme_stereo/C8_cu111_r165/polar/K5_combo_P3_ord2_cachedPH/result.npz",
         M3_RES / "M3_4_extreme_stereo/C8_cu111_r165/polar/mp32_ref_tol4/result.npz"),
        ("C8_cu111_r165", "polar", "K5_drop_1e2_P3_ord2", "M3", "mp32_ref_tol4",
         M3_RES / "M3_4_extreme_stereo/C8_cu111_r165/polar/K5_drop_1e2_P3_ord2/result.npz",
         M3_RES / "M3_4_extreme_stereo/C8_cu111_r165/polar/mp32_ref_tol4/result.npz"),
        ("S1_w110_e6_r80", "polar", "K3_P1", "M3", "cpu_lu",
         M3_RES / "M3_1_combined_amdahl/S1_w110_e6_r80/polar/K3_P1/result.npz",
         M3_RES / "M3_1_combined_amdahl/S1_w110_e6_r80/polar/cpu_lu/result.npz"),
        ("S1_w110_e6_r80", "polar", "BEST_P2_core8", "M3", "cpu_lu",
         M3_RES / "M3_1_combined_amdahl/S1_w110_e6_r80/polar/BEST_P2_core8/result.npz",
         M3_RES / "M3_1_combined_amdahl/S1_w110_e6_r80/polar/cpu_lu/result.npz"),
        ("S1_w110_e6_r80", "polar", "BEST_P2_core8_tol2e4", "M3", "cpu_lu",
         M3_RES / "M3_1_combined_amdahl/S1_w110_e6_r80/polar/BEST_P2_core8_tol2e4/result.npz",
         M3_RES / "M3_1_combined_amdahl/S1_w110_e6_r80/polar/cpu_lu/result.npz"),
        ("S2_ir111_e26_r90", "polar", "K3_P1", "M3", "cpu_lu",
         M3_RES / "M3_1_combined_amdahl/S2_ir111_e26_r90/polar/K3_P1/result.npz",
         M3_RES / "M3_1_combined_amdahl/S2_ir111_e26_r90/polar/cpu_lu/result.npz"),
        ("S2_ir111_e26_r90", "polar", "BEST_P2_core8", "M3", "cpu_lu",
         M3_RES / "M3_1_combined_amdahl/S2_ir111_e26_r90/polar/BEST_P2_core8/result.npz",
         M3_RES / "M3_1_combined_amdahl/S2_ir111_e26_r90/polar/cpu_lu/result.npz"),
        ("S3_rh111_e27_r90", "polar", "K3_P1", "M3", "cpu_lu",
         M3_RES / "M3_1_combined_amdahl/S3_rh111_e27_r90/polar/K3_P1/result.npz",
         M3_RES / "M3_1_combined_amdahl/S3_rh111_e27_r90/polar/cpu_lu/result.npz"),
        ("S3_rh111_e27_r90", "polar", "BEST_P2_core8", "M3", "cpu_lu",
         M3_RES / "M3_1_combined_amdahl/S3_rh111_e27_r90/polar/BEST_P2_core8/result.npz",
         M3_RES / "M3_1_combined_amdahl/S3_rh111_e27_r90/polar/cpu_lu/result.npz"),
        ("H3_cu111_e500_r60", "polar", "K3_P3_ord2", "M3", "cpu_lu",
         M3_RES / "M3_2_high_ke/H3_cu111_e500_r60/polar/K3_P3_ord2/result.npz",
         M3_RES / "M3_2_high_ke/H3_cu111_e500_r60/polar/cpu_lu/result.npz"),
        ("H3_cu111_e500_r60", "polar", "K5_combo_P3_ord2", "M3", "cpu_lu",
         M3_RES / "M3_2_high_ke/H3_cu111_e500_r60/polar/K5_combo_P3_ord2/result.npz",
         M3_RES / "M3_2_high_ke/H3_cu111_e500_r60/polar/cpu_lu/result.npz"),
        ("H1_cu111_e300_r95", "polar", "K3_P3_ord2", "M3", "mp32_ref_tol4",
         M3_RES / "M3_2_high_ke/H1_cu111_e300_r95/polar/K3_P3_ord2/result.npz",
         M3_RES / "M3_2_high_ke/H1_cu111_e300_r95/polar/mp32_ref_tol4/result.npz"),
        ("H1_cu111_e300_r95", "polar", "K5_combo_P3_ord2", "M3", "mp32_ref_tol4",
         M3_RES / "M3_2_high_ke/H1_cu111_e300_r95/polar/K5_combo_P3_ord2/result.npz",
         M3_RES / "M3_2_high_ke/H1_cu111_e300_r95/polar/mp32_ref_tol4/result.npz"),
        ("H2_cu111_e500_r95", "polar", "K3_P3_ord2", "M3", "mp32_ref_tol4",
         M3_RES / "M3_2_high_ke/H2_cu111_e500_r95/polar/K3_P3_ord2/result.npz",
         M3_RES / "M3_2_high_ke/H2_cu111_e500_r95/polar/mp32_ref_tol4/result.npz"),
        ("H2_cu111_e500_r95", "polar", "K5_combo_P3_ord2", "M3", "mp32_ref_tol4",
         M3_RES / "M3_2_high_ke/H2_cu111_e500_r95/polar/K5_combo_P3_ord2/result.npz",
         M3_RES / "M3_2_high_ke/H2_cu111_e500_r95/polar/mp32_ref_tol4/result.npz"),
        ("M1_mgo001_r95", "polar", "K5_combo_P3_ord2", "M3", "cpu_lu",
         M3_RES / "M3_3_compounds/M1_mgo001_r95/polar/K5_combo_P3_ord2/result.npz",
         M3_RES / "M3_3_compounds/M1_mgo001_r95/polar/cpu_lu/result.npz"),
        ("M1_mgo001_r95", "polar", "K5_drop_P3_ord2", "M3", "cpu_lu",
         M3_RES / "M3_3_compounds/M1_mgo001_r95/polar/K5_drop_P3_ord2/result.npz",
         M3_RES / "M3_3_compounds/M1_mgo001_r95/polar/cpu_lu/result.npz"),
        ("M1_mgo001_r95", "polar", "K5_combo_P2_core8", "M3", "cpu_lu",
         M3_RES / "M3_3_compounds/M1_mgo001_r95/polar/K5_combo_P2_core8/result.npz",
         M3_RES / "M3_3_compounds/M1_mgo001_r95/polar/cpu_lu/result.npz"),
        ("M2_gaas110_r95", "polar", "K5_combo_P3_ord2", "M3", "cpu_lu",
         M3_RES / "M3_3_compounds/M2_gaas110_r95/polar/K5_combo_P3_ord2/result.npz",
         M3_RES / "M3_3_compounds/M2_gaas110_r95/polar/cpu_lu/result.npz"),
        ("M3_srtio3_001_r90", "polar", "K5_combo_P3_ord2", "M3", "cpu_lu",
         M3_RES / "M3_3_compounds/M3_srtio3_001_r90/polar/K5_combo_P3_ord2/result.npz",
         M3_RES / "M3_3_compounds/M3_srtio3_001_r90/polar/cpu_lu/result.npz"),
    ]

    rows = []
    for cid, sc, cfg, src_tag, ref_tag, tp, rp in specs:
        th, cs = load_npz_curve(tp)
        _, ref = load_npz_curve(rp)
        met = compute_5_metrics(cs, ref, th, is_polar=(sc == "polar"))
        rows.append({
            "case": cid, "scan": sc, "config": cfg, "source": src_tag, "ref": ref_tag,
            "n_dirs": len(cs),
            "eps_2": f"{met['eps_2']:.8e}",
            "eps_2_pct": f"{met['eps_2_pct']:.6f}",
            "eps_inf": f"{met['eps_inf']:.8e}",
            "eps_inf_pct": f"{met['eps_inf_pct']:.6f}",
            "R_pendry": "" if math.isnan(met["R_pendry"]) else f"{met['R_pendry']:.8e}",
            "R2": f"{met['R2']:.8e}",
            "one_minus_r": f"{met['one_minus_r']:.8e}",
        })

    fields = ["case", "scan", "config", "source", "ref", "n_dirs",
              "eps_2", "eps_2_pct", "eps_inf", "eps_inf_pct", "R_pendry", "R2", "one_minus_r"]
    with open(OUT_DIR / "pattern_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to pattern_metrics.csv")

    # Export polar curves for Fig. 1 and Fig. S2
    curve_specs = {
        "C3": (M3_RES / "M3_1_combined_amdahl/C3_cu111_r95/polar/cpu_lu/result.npz",
               M3_RES / "M3_1_combined_amdahl/C3_cu111_r95/polar/BEST_P3_gpuPost_cachedPH/result.npz", None),
        "S2": (M3_RES / "M3_1_combined_amdahl/S2_ir111_e26_r90/polar/cpu_lu/result.npz",
               M3_RES / "M3_1_combined_amdahl/S2_ir111_e26_r90/polar/BEST_P2_core8/result.npz", None),
        "H3": (M3_RES / "M3_2_high_ke/H3_cu111_e500_r60/polar/cpu_lu/result.npz",
               M3_RES / "M3_2_high_ke/H3_cu111_e500_r60/polar/K5_combo_P3_ord2/result.npz", None),
        "M3": (M3_RES / "M3_3_compounds/M3_srtio3_001_r90/polar/cpu_lu/result.npz",
               M3_RES / "M3_3_compounds/M3_srtio3_001_r90/polar/K5_combo_P3_ord2/result.npz", None),
        "M1": (M3_RES / "M3_3_compounds/M1_mgo001_r95/polar/cpu_lu/result.npz",
               M3_RES / "M3_3_compounds/M1_mgo001_r95/polar/K5_drop_P3_ord2/result.npz",
               M3_RES / "M3_3_compounds/M1_mgo001_r95/polar/K5_combo_P3_ord2/result.npz"),
        "M2": (M3_RES / "M3_3_compounds/M2_gaas110_r95/polar/cpu_lu/result.npz",
               M3_RES / "M3_3_compounds/M2_gaas110_r95/polar/K5_combo_P3_ord2/result.npz", None),
        "S4": (M2_RES / "A_kernel_ladder/S4_cu111_rattled/polar/cpu_lu/result.npz",
               M2_RES / "A_kernel_ladder/S4_cu111_rattled/polar/K5_ltrunc_1e2/result.npz",
               M2_RES / "A_kernel_ladder/S4_cu111_rattled/polar/K3_v3/result.npz"),
        "S1": (M3_RES / "M3_1_combined_amdahl/S1_w110_e6_r80/polar/cpu_lu/result.npz",
               M3_RES / "M3_1_combined_amdahl/S1_w110_e6_r80/polar/BEST_P2_core8_tol2e4/result.npz",
               M3_RES / "M3_1_combined_amdahl/S1_w110_e6_r80/polar/BEST_P2_core8/result.npz"),
        "S3": (M3_RES / "M3_1_combined_amdahl/S3_rh111_e27_r90/polar/cpu_lu/result.npz",
               M3_RES / "M3_1_combined_amdahl/S3_rh111_e27_r90/polar/BEST_P2_core8/result.npz", None),
        "H1": (M3_RES / "M3_2_high_ke/H1_cu111_e300_r95/polar/mp32_ref_tol4/result.npz",
               M3_RES / "M3_2_high_ke/H1_cu111_e300_r95/polar/K5_combo_P3_ord2/result.npz", None),
    }
    pc = {}
    for k, (rp, gp, ap) in curve_specs.items():
        th, ref = load_npz_curve(rp)
        _, gpu = load_npz_curve(gp)
        pc[f"{k}_theta"] = th
        pc[f"{k}_ref"] = ref
        pc[f"{k}_gpu"] = gpu
        if ap is not None:
            _, alt = load_npz_curve(ap)
            pc[f"{k}_alt"] = alt
    np.savez(OUT_DIR / "polar_curves.npz", **pc)

    # Save exact cluster coordinates/symbols for insets & Table S1 validation
    geom = {}
    for cid, spec in CASES.items():
        cl = build_cluster_ase(spec)
        geom[f"{cid}_pos"] = np.asarray(cl.positions, dtype=np.float64)
        geom[f"{cid}_sym"] = np.asarray(cl.get_chemical_symbols(), dtype="U4")
        geom[f"{cid}_abs"] = np.asarray(cl.absorber, dtype=np.int32)
    np.savez(OUT_DIR / "cluster_geometries.npz", **geom)
    print(f"Wrote polar_curves.npz and cluster_geometries.npz ({len(CASES)} geometries)")


WORKER_CPU = r"""
import json, math, os, resource, sys, time
import numpy as np

soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))

from ase import Atoms
from ase.build import bulk

cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg['src'])
sys.path.insert(0, cfg['bench'])
from msspec.calculator import MSSPEC
from phagen_cache import wrap_calc_phagen

def build_cluster(c):
    if c.get('custom') == 'perovskite_srtio3':
        a = float(c['a'])
        cell = Atoms(
            symbols=['Sr', 'Ti', 'O', 'O', 'O'],
            scaled_positions=[
                [0.0, 0.0, 0.0], [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
            ],
            cell=[a, a, a], pbc=True,
        )
    else:
        cell = bulk(c['formula'], crystalstructure=c['structure'], a=c['a'], cubic=True)
    cell.set_tags([0 if s == c['emitter'] else 1 for s in cell.get_chemical_symbols()])
    normal = np.asarray(c['hkl'], float) @ cell.cell.reciprocal()
    normal /= np.linalg.norm(normal)
    heights = [
        abs(np.dot(cell.cell[i], np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3])))
        / np.linalg.norm(np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3]))
        for i in range(3)
    ]
    radius = float(c['radius'])
    reach = radius + 3 * max(cell.cell.lengths()) + 3.0
    reps = int(math.ceil(2 * reach / min(heights))) + 1
    block = cell.repeat((reps, reps, reps))
    block.positions -= block.positions.mean(axis=0)
    block.rotate(normal, (0, 0, 1), center=(0, 0, 0))
    z = block.positions[:, 2]
    tags = block.get_tags()
    window = np.hypot(block.positions[:, 0], block.positions[:, 1]) < reach * 0.5
    levels = np.unique(np.round(z[window & (np.abs(z) < 2 * max(cell.cell.lengths()))], 2))[::-1]
    surface = levels[np.argmin(np.abs(levels))]
    below = [lv for lv in levels if lv <= surface + 1e-6]
    holding = [lv for lv in below if np.any((np.abs(z - lv) < 0.02) & (tags == 0) & window)]
    emitter_level = holding[0]
    cands = np.where((np.abs(z - emitter_level) < 0.02) & (tags == 0))[0]
    emitter_idx = cands[int(np.argmin(np.hypot(block.positions[cands, 0], block.positions[cands, 1])))]
    block.positions -= block.positions[emitter_idx]
    r = np.linalg.norm(block.positions, axis=1)
    keep = (r <= radius) & (block.positions[:, 2] <= (surface - emitter_level) + 0.02)
    cl = block[keep]
    cl.absorber = int(np.where(np.linalg.norm(cl.positions, axis=1) < 1e-6)[0][0])
    cl.set_pbc(False)
    if float(c.get('rattle', 0.0)) > 0.0:
        rng = np.random.default_rng(42)
        pos = cl.positions.copy()
        disp = rng.normal(0.0, float(c['rattle']), size=pos.shape)
        disp[cl.absorber] = 0.0
        cl.positions = pos + disp
    return cl

c = cfg['case_spec']
cl = build_cluster(c)
if cfg['alg'] == 'gmres':
    calc = MSSPEC(spectroscopy='PED', algorithm='gmres', folder=cfg['folder'], txt=None)
    calc.calculation_parameters.set_parameter('linear_solver_tolerance', float(cfg['tol']))
    calc.calculation_parameters.set_parameter('linear_solver_max_iterations', int(cfg['cap']))
    calc.calculation_parameters.set_parameter('linear_solver_restart', 6)
    calc.calculation_parameters.set_parameter('linear_solver_threads', int(cfg['threads']))
else:
    calc = MSSPEC(spectroscopy='PED', algorithm='inversion', folder=cfg['folder'], txt=None)
calc.set_atoms(cl)

ph_calls, ph_hits = [], []
wrap_calc_phagen(calc, cfg['phagen_cache_dir'], phagen_calls_list=ph_calls, hit_flags_list=ph_hits)

spec_calls = []
orig_sp = calc.run_spec
def timed_sp(malloc={}):
    ts0 = time.perf_counter()
    res = orig_sp(malloc=malloc)
    spec_calls.append(time.perf_counter() - ts0)
    return res
calc.run_spec = timed_sp

malloc = {'NPH_M': 200000, 'NDIM_M': 400000}
tw0 = time.perf_counter()
if cfg['scan'] == 'stereo':
    data = calc.get_theta_phi_scan(
        level=c['level'], theta=np.linspace(0, 90, 46), phi=np.linspace(0, 360, 181),
        kinetic_energy=float(c['ke']), malloc=malloc)
else:
    data = calc.get_theta_scan(
        level=c['level'], theta=np.linspace(-90, 89, 180), phi=0.0,
        kinetic_energy=float(c['ke']), malloc=malloc)
wall = time.perf_counter() - tw0
ds = data.get_last_dset()
np.savez(cfg['out_npz'], cs=np.asarray(ds.cross_section, float), theta=np.asarray(ds.theta, float))
rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
print(f"PY_CPU na={len(cl)} nlmax={int(calc.phagenio.nlmax)} phagen_s={sum(ph_calls):.6f} phagen_hit={ph_hits[0] if ph_hits else 0} spec_s={sum(spec_calls):.6f} wall_s={wall:.6f} peak_rss_mib={rss_mib:.3f}")
"""


def _read_proc_stat_cpu():
    with open("/proc/stat") as f:
        parts = [int(x) for x in f.readline().split()[1:9]]
    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
    total = sum(parts)
    return idle, total


def wait_cpu_idle(max_busy_pct=15.0, max_wait_s=15.0):
    time.sleep(2.0)
    t_start = time.perf_counter()
    while (time.perf_counter() - t_start) < max_wait_s:
        i0, tot0 = _read_proc_stat_cpu()
        time.sleep(1.0)
        i1, tot1 = _read_proc_stat_cpu()
        dt = max(1, tot1 - tot0)
        busy_pct = 100.0 * (1.0 - (i1 - i0) / dt)
        if busy_pct <= max_busy_pct:
            return


def run_cpu_one(cid, scan, method, alg, threads, ref_npz_1t: Path | None, timeout=300):
    c = CASES[cid]
    folder = ROOT / ".work" / "m4_calc" / f"{cid}_{scan}_{method}"
    out_npz = OUT_DIR / "cpu_npz" / f"{cid}_{scan}_{method}.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(folder, ignore_errors=True)
    if out_npz.exists():
        out_npz.unlink()

    wait_cpu_idle(max_busy_pct=15.0, max_wait_s=15.0)
    load1m = os.getloadavg()[0]

    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("MSSPEC_"):
            del env[k]
    env["TMPDIR"] = str(WORK_TMP)
    env["MPLCONFIGDIR"] = str(WORK_MPL)
    if alg == "inversion":
        env["OPENBLAS_NUM_THREADS"] = str(threads)
        env["MKL_NUM_THREADS"] = str(threads)
        env["OMP_NUM_THREADS"] = "1"
    else:
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = str(threads)
        env["MSSPEC_TREE_ACTION_THREADS"] = str(threads)
        env["MSSPEC_GPU_GMRES"] = "0"
        env["MSSPEC_FALLBACK_DENSE_MAX_MIB"] = "0"

    cfg = {
        "src": str(SRC), "bench": str(BENCH), "case_spec": c, "alg": alg,
        "folder": str(folder), "out_npz": str(out_npz), "tol": 1e-3,
        "cap": int(c["cap"]), "threads": int(threads), "scan": scan,
        "phagen_cache_dir": str(PH_CACHE),
    }

    t0 = time.perf_counter()
    timed_out = False
    try:
        p = subprocess.run([sys.executable, "-c", WORKER_CPU, json.dumps(cfg)],
                           env=env, capture_output=True, text=True, timeout=timeout)
        rc = p.returncode
        txt = p.stdout + "\n" + p.stderr
    except subprocess.TimeoutExpired as ex:
        timed_out = True
        rc = -9
        ob = ex.stdout.decode(errors="replace") if isinstance(ex.stdout, bytes) else (ex.stdout or "")
        eb = ex.stderr.decode(errors="replace") if isinstance(ex.stderr, bytes) else (ex.stderr or "")
        txt = ob + "\n" + eb
    wall_sub = time.perf_counter() - t0

    py = {}
    tree_s = 0.0
    ms_solve_s = 0.0
    n_mat = 0
    na = 0
    nlmax = 0
    rhs_iters = []
    for line in txt.splitlines():
        if line.startswith("PY_CPU "):
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    py[k] = float(v)
        elif "MSSPEC_TIMING" in line and "=" in line:
            parts = line.split("=", 1)[1].strip().split()
            if len(parts) >= 5:
                tree_s = float(parts[1])
                ms_solve_s = float(parts[2])
                n_mat = int(float(parts[3]))
                na = int(float(parts[4]))
        elif "TREE_GMRES iterations,rhs=" in line and "=" in line:
            rhs_iters.append(int(float(line.split("=", 1)[1].strip().split()[0])))

    na = int(py.get("na", na))
    nlmax = int(py.get("nlmax", 0))
    if n_mat == 0 and na > 0 and nlmax > 0:
        n_mat = na * (nlmax + 1) ** 2
    spec_s = float(py.get("spec_s", 0.0))
    gsolve_s = ms_solve_s if alg == "gmres" else spec_s
    iters = max(rhs_iters) if rhs_iters else 0
    status = "timeout" if timed_out else ("ok" if rc == 0 and out_npz.exists() else "error")

    eps_vs_1t = ""
    if status == "ok" and ref_npz_1t is not None and ref_npz_1t.exists():
        _, cs = load_npz_curve(out_npz)
        _, ref = load_npz_curve(ref_npz_1t)
        eps_vs_1t = f"{np.linalg.norm(cs - ref) / np.linalg.norm(ref):.3e}"

    shutil.rmtree(folder, ignore_errors=True)
    row = {
        "case": cid, "scan": scan, "method": method, "alg": alg, "threads": threads,
        "na": na, "lmax": nlmax, "n": n_mat, "status": status, "iters": iters,
        "tree_s": f"{tree_s:.6f}", "gsolve_s": f"{gsolve_s:.6f}", "spec_s": f"{spec_s:.6f}",
        "phagen_s": f"{float(py.get('phagen_s', 0.0)):.6f}",
        "wall_s": f"{float(py.get('wall_s', wall_sub)):.6f}",
        "peak_rss_mib": f"{float(py.get('peak_rss_mib', 0.0)):.3f}",
        "eps_2_vs_1t": eps_vs_1t, "load1m": f"{load1m:.2f}",
    }
    print(f"  [CPU {cid} {scan} {method}] status={status} solve={gsolve_s:.3f}s spec={spec_s:.3f}s it={iters} eps_vs_1t={eps_vs_1t}", flush=True)
    return row


def step_cpu_baselines(force=False):
    csv_path = OUT_DIR / "cpu_baselines_8t.csv"
    fields = ["case", "scan", "method", "alg", "threads", "na", "lmax", "n", "status",
              "iters", "tree_s", "gsolve_s", "spec_s", "phagen_s", "wall_s", "peak_rss_mib",
              "eps_2_vs_1t", "load1m"]
    existing = {}
    if csv_path.exists() and not force:
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                if r["status"] in ("ok", "timeout"):
                    existing[(r["case"], r["scan"], r["method"])] = r

    # Warmup C1 once
    run_cpu_one("C1_cu111_r45", "polar", "_warmup_lu8", "inversion", 8, None, timeout=60)
    shutil.rmtree(OUT_DIR / "cpu_npz", ignore_errors=True)

    jobs = [
        # Group 1: All 11 genuine 8-thread OpenMP CPU Tree-GMRES baselines
        ("C3_cu111_r95",      "polar",  "cpu_gmres_8t", "gmres",     8, M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/cpu_gmres/result.npz"),
        ("C6_cu111_r120",     "polar",  "cpu_gmres_8t", "gmres",     8, M2_RES / "A_kernel_ladder/C6_cu111_r120/polar/cpu_gmres/result.npz"),
        ("H3_cu111_e500_r60", "polar",  "cpu_gmres_8t", "gmres",     8, M3_RES / "M3_2_high_ke/H3_cu111_e500_r60/polar/cpu_gmres/result.npz"),
        ("H1_cu111_e300_r95", "polar",  "cpu_gmres_8t", "gmres",     8, M3_RES / "M3_2_high_ke/H1_cu111_e300_r95/polar/cpu_gmres/result.npz"),
        ("H2_cu111_e500_r95", "polar",  "cpu_gmres_8t", "gmres",     8, M3_RES / "M3_2_high_ke/H2_cu111_e500_r95/polar/cpu_gmres/result.npz"),
        ("M1_mgo001_r95",     "polar",  "cpu_gmres_8t", "gmres",     8, M3_RES / "M3_3_compounds/M1_mgo001_r95/polar/cpu_gmres/result.npz"),
        ("M2_gaas110_r95",    "polar",  "cpu_gmres_8t", "gmres",     8, M3_RES / "M3_3_compounds/M2_gaas110_r95/polar/cpu_gmres/result.npz"),
        ("M3_srtio3_001_r90", "polar",  "cpu_gmres_8t", "gmres",     8, M3_RES / "M3_3_compounds/M3_srtio3_001_r90/polar/cpu_gmres/result.npz"),
        ("S1_w110_e6_r80",    "polar",  "cpu_gmres_8t", "gmres",     8, M2_RES / "B_precond_showdown/S1_w110_e6_r80/polar/cpu_gmres/result.npz"),
        ("S2_ir111_e26_r90",  "polar",  "cpu_gmres_8t", "gmres",     8, M2_RES / "B_precond_showdown/S2_ir111_e26_r90/polar/cpu_gmres/result.npz"),
        ("S3_rh111_e27_r90",  "polar",  "cpu_gmres_8t", "gmres",     8, M2_RES / "B_precond_showdown/S3_rh111_e27_r90/polar/cpu_gmres/result.npz"),
        # Group 2: Multi-core thread-scaling verification (1T / 8T / 14T / 20T)
        ("C3_cu111_r95",      "polar",  "cpu_gmres_1t",  "gmres",     1,  M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/cpu_gmres/result.npz"),
        ("C3_cu111_r95",      "polar",  "cpu_gmres_14t", "gmres",    14,  M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/cpu_gmres/result.npz"),
        ("S2_ir111_e26_r90",  "polar",  "cpu_lu_1t",     "inversion", 1,  M3_RES / "M3_1_combined_amdahl/S2_ir111_e26_r90/polar/cpu_lu/result.npz"),
        ("S2_ir111_e26_r90",  "polar",  "cpu_lu_8t",     "inversion", 8,  M3_RES / "M3_1_combined_amdahl/S2_ir111_e26_r90/polar/cpu_lu/result.npz"),
        ("S2_ir111_e26_r90",  "polar",  "cpu_lu_20t",    "inversion", 20, M3_RES / "M3_1_combined_amdahl/S2_ir111_e26_r90/polar/cpu_lu/result.npz"),
        ("M2_gaas110_r95",    "polar",  "cpu_lu_1t",     "inversion", 1,  M3_RES / "M3_3_compounds/M2_gaas110_r95/polar/cpu_lu/result.npz"),
        ("M2_gaas110_r95",    "polar",  "cpu_lu_8t",     "inversion", 8,  M3_RES / "M3_3_compounds/M2_gaas110_r95/polar/cpu_lu/result.npz"),
        ("M2_gaas110_r95",    "polar",  "cpu_lu_20t",    "inversion", 20, M3_RES / "M3_3_compounds/M2_gaas110_r95/polar/cpu_lu/result.npz"),
        ("H3_cu111_e500_r60", "polar",  "cpu_lu_1t",     "inversion", 1,  M3_RES / "M3_2_high_ke/H3_cu111_e500_r60/polar/cpu_lu/result.npz"),
        ("H3_cu111_e500_r60", "polar",  "cpu_lu_8t",     "inversion", 8,  M3_RES / "M3_2_high_ke/H3_cu111_e500_r60/polar/cpu_lu/result.npz"),
        ("H3_cu111_e500_r60", "polar",  "cpu_lu_20t",    "inversion", 20, M3_RES / "M3_2_high_ke/H3_cu111_e500_r60/polar/cpu_lu/result.npz"),
    ]

    for cid, sc, mth, alg, th, refp in jobs:
        if (cid, sc, mth) in existing:
            continue
        r = run_cpu_one(cid, sc, mth, alg, th, refp, timeout=300)
        existing[(cid, sc, mth)] = r
        ordered = [existing[(c, s, m)] for c, s, m, *_ in jobs if (c, s, m) in existing]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(ordered)
    print(f"Finished cpu_baselines_8t.csv ({len(existing)} rows)")


EIG_REF = {
    "C1_cu111_r45": 0.893697,
    "S1_w110_e6_r80": 3.827985,
    "S2_ir111_e26_r90": 3.610493,
    "S3_rh111_e27_r90": 3.630600,
    "C5_w110_r65": 0.843570,
}


WORKER_EIG = r"""
import json, math, os, resource, sys, time
from pathlib import Path
import numpy as np

soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))

from ase import Atoms
from ase.build import bulk

cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg['src'])
sys.path.insert(0, cfg['bench'])
from msspec.calculator import MSSPEC
from phagen_cache import wrap_calc_phagen

c = cfg['case_spec']
if c.get('custom') == 'perovskite_srtio3':
    a = float(c['a'])
    cell = Atoms(
        symbols=['Sr', 'Ti', 'O', 'O', 'O'],
        scaled_positions=[
            [0.0, 0.0, 0.0], [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
        ],
        cell=[a, a, a], pbc=True,
    )
else:
    cell = bulk(c['formula'], crystalstructure=c['structure'], a=c['a'], cubic=True)
cell.set_tags([0 if s == c['emitter'] else 1 for s in cell.get_chemical_symbols()])
normal = np.asarray(c['hkl'], float) @ cell.cell.reciprocal()
normal /= np.linalg.norm(normal)
heights = [
    abs(np.dot(cell.cell[i], np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3])))
    / np.linalg.norm(np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3]))
    for i in range(3)
]
radius = float(c['radius'])
reach = radius + 3 * max(cell.cell.lengths()) + 3.0
reps = int(math.ceil(2 * reach / min(heights))) + 1
block = cell.repeat((reps, reps, reps))
block.positions -= block.positions.mean(axis=0)
block.rotate(normal, (0, 0, 1), center=(0, 0, 0))
z = block.positions[:, 2]
tags = block.get_tags()
window = np.hypot(block.positions[:, 0], block.positions[:, 1]) < reach * 0.5
levels = np.unique(np.round(z[window & (np.abs(z) < 2 * max(cell.cell.lengths()))], 2))[::-1]
surface = levels[np.argmin(np.abs(levels))]
below = [lv for lv in levels if lv <= surface + 1e-6]
holding = [lv for lv in below if np.any((np.abs(z - lv) < 0.02) & (tags == 0) & window)]
emitter_level = holding[0]
cands = np.where((np.abs(z - emitter_level) < 0.02) & (tags == 0))[0]
emitter_idx = cands[int(np.argmin(np.hypot(block.positions[cands, 0], block.positions[cands, 1])))]
block.positions -= block.positions[emitter_idx]
r = np.linalg.norm(block.positions, axis=1)
keep = (r <= radius) & (block.positions[:, 2] <= (surface - emitter_level) + 0.02)
cl = block[keep]
cl.absorber = int(np.where(np.linalg.norm(cl.positions, axis=1) < 1e-6)[0][0])
cl.set_pbc(False)
if float(c.get('rattle', 0.0)) > 0.0:
    rng = np.random.default_rng(42)
    pos = cl.positions.copy()
    disp = rng.normal(0.0, float(c['rattle']), size=pos.shape)
    disp[cl.absorber] = 0.0
    cl.positions = pos + disp

calc = MSSPEC(spectroscopy='PED', algorithm='gmres', folder=cfg['folder'], txt=None)
calc.calculation_parameters.set_parameter('linear_solver_tolerance', 1e-3)
calc.calculation_parameters.set_parameter('linear_solver_max_iterations', int(c['cap']))
calc.calculation_parameters.set_parameter('linear_solver_restart', 6)
if cfg.get('lmaxt') is not None:
    calc.tmatrix_parameters.set_parameter('lmax_mode', 'imposed')
    calc.tmatrix_parameters.set_parameter('lmaxt', int(cfg['lmaxt']))
calc.set_atoms(cl)
if cfg.get('use_phagen_cache', True):
    wrap_calc_phagen(calc, cfg['phagen_cache_dir'])

t0 = time.perf_counter()
try:
    calc.get_theta_scan(
        level=c['level'], theta=np.linspace(-90, 89, 180), phi=0.0,
        kinetic_energy=float(c['ke']), malloc={'NPH_M': 200000, 'NDIM_M': 400000})
finally:
    wall = time.perf_counter() - t0
    try:
        calc.shutdown()
    except Exception:
        pass
nlmax = int(calc.phagenio.nlmax)
n_mat = len(cl) * (nlmax + 1) ** 2
print(f"PY_RHO na={len(cl)} nlmax={nlmax} n={n_mat} wall_s={wall:.4f}")
"""


def _read_hessenberg_bin(path: Path):
    raw = path.read_bytes()
    m_done = int(np.frombuffer(raw, dtype=np.int32, count=1, offset=0)[0])
    need = 4 + 16 * m_done * m_done
    if len(raw) < need or m_done <= 0:
        raise ValueError(f"Corrupt Hessenberg binary {path}: len={len(raw)}, m={m_done}")
    return np.frombuffer(raw, dtype=np.complex128, count=m_done * m_done, offset=4).reshape(m_done, m_done)


def _run_gpu_rho_one(cid, rho_m, rho_precond, precond_kind, use_phagen_cache=True, lmaxt=None,
                      p3_order=2, p2_k=4, p2_core=8, kernel="k3_axial_cached", prec="mp32_ref", timeout=120):
    tag_l = f"l{lmaxt}" if lmaxt is not None else "ped"
    folder = ROOT / ".work" / "m4_eig" / f"{cid}_{rho_precond}_{precond_kind}_{tag_l}"
    dump_bin = ROOT / ".work" / "m4_eig" / f"{cid}_{rho_precond}_{precond_kind}_{tag_l}.bin"
    shutil.rmtree(folder, ignore_errors=True)
    if dump_bin.exists():
        dump_bin.unlink()
    dump_bin.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("MSSPEC_"):
            del env[k]
    env["TMPDIR"] = str(WORK_TMP)
    env["MPLCONFIGDIR"] = str(WORK_MPL)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MSSPEC_GPU_GMRES"] = "1"
    env["MSSPEC_GPU_GMRES_KERNEL"] = kernel
    env["MSSPEC_GPU_GMRES_PREC"] = prec
    env["MSSPEC_GPU_GMRES_PRECOND"] = precond_kind
    env["MSSPEC_GPU_GMRES_P3_ORDER"] = str(p3_order)
    env["MSSPEC_GPU_GMRES_P3_RCUT_MULT"] = "1.15"
    env["MSSPEC_GPU_GMRES_P2_K"] = str(p2_k)
    env["MSSPEC_GPU_GMRES_P2_CORE"] = str(p2_core)
    env["MSSPEC_GPU_RHO_PROBE"] = str(rho_m)
    env["MSSPEC_GPU_RHO_PRECOND"] = str(rho_precond)
    env["MSSPEC_GPU_RHO_EXIT"] = "1"
    env["MSSPEC_GPU_RHO_DUMP"] = str(dump_bin)
    env["MSSPEC_FALLBACK_DENSE_MAX_MIB"] = "0"

    cfg = {
        "src": str(SRC),
        "bench": str(BENCH),
        "case_spec": CASES[cid],
        "folder": str(folder),
        "phagen_cache_dir": str(PH_CACHE),
        "use_phagen_cache": bool(use_phagen_cache),
        "lmaxt": lmaxt,
    }
    t0 = time.perf_counter()
    timed_out = False
    try:
        p = subprocess.run([sys.executable, "-c", WORKER_EIG, json.dumps(cfg)],
                           env=env, capture_output=True, text=True, timeout=timeout)
        rc = p.returncode
        txt = p.stdout + "\n" + p.stderr
    except subprocess.TimeoutExpired:
        timed_out = True
        rc = -9
        txt = ""
    wall = time.perf_counter() - t0

    py = {}
    probe_s = wall
    m_done = 0
    for line in txt.splitlines():
        if line.startswith("PY_RHO "):
            for tok in line.split()[1:]:
                k, v = tok.split("=", 1)
                py[k] = float(v)
        elif line.startswith("GPU_RHO_PROBE "):
            for tok in line.split()[1:]:
                k, v = tok.split("=", 1)
                if k == "wall_s":
                    probe_s = float(v)
                elif k == "m":
                    m_done = int(v)

    ok = (not timed_out) and rc == 0 and dump_bin.exists()
    out = {
        "status": "timeout" if timed_out else ("ok" if ok else "error"),
        "rc": rc,
        "na": int(py.get("na", 0)),
        "lmax": int(py.get("nlmax", 0)),
        "n": int(py.get("n", 0)),
        "m_done": m_done,
        "probe_s": probe_s,
        "wall_s": wall,
        "txt_tail": "\n".join(txt.splitlines()[-8:]),
    }
    if ok:
        H = _read_hessenberg_bin(dump_bin)
        m_done = int(H.shape[0])
        out["m_done"] = m_done
        eigs = np.linalg.eigvals(H)
        idx_dom = int(np.argmax(np.abs(eigs)))
        rho = float(np.abs(eigs[idx_dom]))
        prev_m = min(60 if rho_precond == 0 else 40, max(1, m_done - 1))
        eigs_prev = np.linalg.eigvals(H[:prev_m, :prev_m])
        rho_prev = float(np.max(np.abs(eigs_prev)))
        out.update({
            "rho": rho,
            "rho_prev": rho_prev,
            "conv_rel": abs(rho - rho_prev) / max(rho, 1e-12),
            "lambda_re": float(eigs[idx_dom].real),
            "lambda_im": float(eigs[idx_dom].imag),
        })
    shutil.rmtree(folder, ignore_errors=True)
    if dump_bin.exists():
        dump_bin.unlink()
    return out


def step_spectral_radii(force=False):
    # Part A: Unpreconditioned rho(K) across all 15 benchmark clusters
    cases_a = [
        "C1_cu111_r45", "C2_cu111_r75", "C3_cu111_r95", "S4_cu111_rattled",
        "C5_w110_r65", "C6_cu111_r120",
        "S1_w110_e6_r80", "S2_ir111_e26_r90", "S3_rh111_e27_r90",
        "H3_cu111_e500_r60", "H1_cu111_e300_r95", "H2_cu111_e500_r95",
        "M1_mgo001_r95", "M2_gaas110_r95", "M3_srtio3_001_r90",
    ]
    rows_a = []
    for cid in cases_a:
        r = _run_gpu_rho_one(cid, rho_m=80, rho_precond=0, precond_kind="none",
                             kernel="k3_axial_cached", prec="mp32_ref", timeout=180)
        if r["status"] != "ok":
            r = _run_gpu_rho_one(cid, rho_m=60, rho_precond=0, precond_kind="none",
                                 kernel="k0_fp64_axial", prec="fp64", timeout=180)
        ref = EIG_REF.get(cid)
        rel_eig = ""
        if ref is not None and r["status"] == "ok":
            rel_eig = f"{abs(r['rho'] - ref) / ref:.6e}"
        row = {
            "case": cid,
            "ke": f"{CASES[cid]['ke']:.1f}",
            "na": r["na"],
            "lmax": r["lmax"],
            "n": r["n"],
            "m_arnoldi": r["m_done"],
            "rho": f"{r['rho']:.6f}" if "rho" in r else "",
            "rho_m60": f"{r['rho_prev']:.6f}" if "rho_prev" in r else "",
            "conv_rel": f"{r['conv_rel']:.3e}" if "conv_rel" in r else "",
            "lambda_re": f"{r['lambda_re']:.6f}" if "lambda_re" in r else "",
            "lambda_im": f"{r['lambda_im']:.6f}" if "lambda_im" in r else "",
            "rho_eig_ref": f"{ref:.6f}" if ref is not None else "",
            "rel_diff_vs_eig": rel_eig,
            "status": r["status"],
            "wall_s": f"{r['probe_s']:.3f}",
        }
        rows_a.append(row)
        print(f"  [RHO(K) {cid}] status={r['status']} rho={row['rho']} conv_rel={row['conv_rel']} eig_ref={row['rho_eig_ref']} diff_eig={rel_eig} probe={row['wall_s']}s", flush=True)

    fields_a = ["case", "ke", "na", "lmax", "n", "m_arnoldi", "rho", "rho_m60", "conv_rel",
                "lambda_re", "lambda_im", "rho_eig_ref", "rel_diff_vs_eig", "status", "wall_s"]
    with open(OUT_DIR / "spectral_radii.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields_a)
        w.writeheader()
        w.writerows(rows_a)

    # C1 parity cross-check at lmax=10 (matching EIG's lmax=10)
    l10_c1 = _run_gpu_rho_one("C1_cu111_r45", rho_m=80, rho_precond=0, precond_kind="none",
                              use_phagen_cache=False, lmaxt=10,
                              kernel="k3_axial_cached", prec="mp32_ref", timeout=120)
    l10_diff = abs(l10_c1["rho"] - EIG_REF["C1_cu111_r45"]) / EIG_REF["C1_cu111_r45"] if l10_c1["status"] == "ok" else float("nan")
    (OUT_DIR / "rho_led_crosscheck.json").write_text(json.dumps({
        "case": "C1_cu111_r45", "lmax_imposed": 10,
        "rho_gpu_arnoldi_phd_lmax10": l10_c1.get("rho"),
        "rho_eig_ref_led_lmax10": EIG_REF["C1_cu111_r45"],
        "rel_diff": l10_diff,
        "status": l10_c1["status"],
    }, indent=2) + "\n")
    rho_str = f"{l10_c1['rho']:.6f}" if "rho" in l10_c1 else "ERR"
    print(f"  [C1 lmax=10 CHECK] rho_gpu={rho_str} vs EIG={EIG_REF['C1_cu111_r45']:.6f} rel_diff={l10_diff:.3e}", flush=True)

    # Part B: Preconditioned error spectral radius rho(I - M^-1 A) on 8 crossover systems
    cases_b = [
        "C3_cu111_r95", "S4_cu111_rattled", "H3_cu111_e500_r60",
        "M1_mgo001_r95", "M2_gaas110_r95",
        "S1_w110_e6_r80", "S2_ir111_e26_r90", "S3_rh111_e27_r90",
    ]
    preconds_b = [
        ("poly_ord2",   "poly_near"),
        ("core8_block", "block_3d"),
    ]
    rows_b = []
    for cid in cases_b:
        for pname, pkind in preconds_b:
            r = _run_gpu_rho_one(cid, rho_m=60, rho_precond=1, precond_kind=pkind,
                                 p3_order=2, p2_k=4, p2_core=8,
                                 kernel="k3_axial_cached", prec="mp32_ref", timeout=180)
            row = {
                "case": cid,
                "ke": f"{CASES[cid]['ke']:.1f}",
                "na": r["na"],
                "lmax": r["lmax"],
                "n": r["n"],
                "precond": pname,
                "m_arnoldi": r["m_done"],
                "rho_err": f"{r['rho']:.6f}" if "rho" in r else "",
                "rho_err_m40": f"{r['rho_prev']:.6f}" if "rho_prev" in r else "",
                "conv_rel": f"{r['conv_rel']:.3e}" if "conv_rel" in r else "",
                "status": r["status"],
                "wall_s": f"{r['probe_s']:.3f}",
            }
            rows_b.append(row)
            print(f"  [RHO(E) {cid} {pname}] status={r['status']} rho_err={row['rho_err']} conv_rel={row['conv_rel']} probe={row['wall_s']}s", flush=True)

    fields_b = ["case", "ke", "na", "lmax", "n", "precond", "m_arnoldi", "rho_err", "rho_err_m40", "conv_rel", "status", "wall_s"]
    with open(OUT_DIR / "precond_spectral_radii.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields_b)
        w.writeheader()
        w.writerows(rows_b)
    print(f"Finished spectral_radii.csv ({len(rows_a)} rows) and precond_spectral_radii.csv ({len(rows_b)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "meta", "cpu", "eig"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.part in ("all", "meta"):
        step_provenance()
        step_pattern_metrics()
    if args.part in ("all", "cpu"):
        step_cpu_baselines(force=args.force)
    if args.part in ("all", "eig"):
        step_spectral_radii(force=args.force)


if __name__ == "__main__":
    main()
