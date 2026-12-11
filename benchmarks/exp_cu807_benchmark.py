#!/usr/bin/env python3
"""
High-energy Cu(111) Cu 2p3/2 (E_k = 807.2 eV, Si K-alpha 1740 eV) benchmark
inspired by Despont et al. (Surf. Sci. 600, 380-385, 2006).

Compares exact full-cluster GPU GMRES (Conv_EYE) at converged lmax against:
  1. Tight-tolerance GPU GMRES reference (tau = 1e-4, k3_axial_cached, mp32_ref).
  2. Production GPU GMRES (tau = 1e-3, k5_att_pruned, mp32, poly_near order 2).
  3. Angular-momentum truncation lmax = 8 (as used in Despont et al., 2006).
  4. Factorised Edge Recursion multiple-scattering series expansion
     (MsSpec_SE_fast: MSSPEC_EDGEDP=1, MSSPEC_EDGEDP_FACT=1, algorithm='expansion')
     for Rehr-Albers cutoffs N_RA in {3, 6} and scattering orders n in {2..10}.
  5. Spectral radius rho(K) via GPU Arnoldi probe (exact PED operator K and
     preconditioned E_poly) and MsSpec EIG power iteration.

All runs enforce rigid-lattice parity (vibrational_damping = None) and identical
atomic coordinates (fcc Cu(111), a = 3.615 A, subsurface emitter plane = 2,
polar scans theta in [-90, 89] deg at phi = 0.0 and phi = 60.0 deg).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/home/mohammed/Desktop/REAL-WORK/Conv_EYE")
SRC_GPU = ROOT / "msspec_src"
SRC_SE_FAST = Path(
    "/home/mohammed/Desktop/REAL-WORK/MsSpec_SE_fast/release/msspec_fast_SE_fact/code/src"
)
RES_DIR = ROOT / "results" / "exp_cu807"
RUNS_DIR = RES_DIR / "runs"
WORK_DIR = ROOT / ".work" / "exp_cu807"
WORK_TMP = ROOT / ".work" / "tmp"
WORK_MPL = ROOT / ".work" / "mpl"

for _d in (RES_DIR, RUNS_DIR, WORK_DIR, WORK_TMP, WORK_MPL):
    _d.mkdir(parents=True, exist_ok=True)

ENV_MP32_REF_P3 = {
    "MSSPEC_GPU_GMRES": "1",
    "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
    "MSSPEC_GPU_GMRES_PREC": "mp32_ref",
    "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
    "MSSPEC_GPU_GMRES_P3_ORDER": "2",
    "MSSPEC_GPU_POST": "1",
    "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
}

ENV_BEST_P3 = {
    "MSSPEC_GPU_GMRES": "1",
    "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
    "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3",
    "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
    "MSSPEC_GPU_GMRES_PREC": "mp32",
    "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
    "MSSPEC_GPU_GMRES_P3_ORDER": "2",
    "MSSPEC_GPU_POST": "1",
    "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
}

ENV_SE_FAST_BASE = {
    "MSSPEC_EDGEDP": "1",
    "MSSPEC_EDGEDP_FACT": "1",
    "MSSPEC_EDGEDP_MAXGB": "6",
    "OPENBLAS_NUM_THREADS": "1",
}

PHIS_DEG = (0.0, 60.0)


def build_cu111_cluster_dict(radius_a: float, emitter_plane: int = 2) -> dict[str, Any]:
    """Deterministic fcc Cu(111) hemispherical cluster with [11-2] along +x, [111] along +z."""
    from ase.build import bulk

    a = 3.615
    cell = bulk("Cu", crystalstructure="fcc", a=a, cubic=True)
    z_hat = np.array([1.0, 1.0, 1.0], dtype=float) / math.sqrt(3.0)
    x_hat = np.array([1.0, 1.0, -2.0], dtype=float) / math.sqrt(6.0)
    y_hat = np.cross(z_hat, x_hat)
    y_hat /= np.linalg.norm(y_hat)
    rot = np.vstack([x_hat, y_hat, z_hat])

    reach = radius_a + 3.0 * a + 3.0
    reps = int(math.ceil(2.0 * reach / a)) + 1
    block = cell.repeat((reps, reps, reps))
    pos = block.positions - block.positions.mean(axis=0)
    pos = pos @ rot.T

    z = pos[:, 2]
    window = np.hypot(pos[:, 0], pos[:, 1]) < reach * 0.5
    levels = np.unique(np.round(z[window & (np.abs(z) < 2.0 * a)], 3))[::-1]
    surface = float(levels[np.argmin(np.abs(levels))])
    below = [float(lv) for lv in levels if lv <= surface + 1e-4]
    emitter_level = below[emitter_plane]

    cands = np.where(np.abs(z - emitter_level) < 0.02)[0]
    emitter_idx = int(cands[int(np.argmin(np.hypot(pos[cands, 0], pos[cands, 1])))])
    pos = pos - pos[emitter_idx]

    z_surf = surface - emitter_level
    r = np.linalg.norm(pos, axis=1)
    keep = (r <= radius_a + 1e-6) & (pos[:, 2] <= z_surf + 0.02)
    pos_keep = pos[keep]
    absorber = int(np.where(np.linalg.norm(pos_keep, axis=1) < 1e-6)[0][0])

    return {
        "radius_a": float(radius_a),
        "emitter_plane": int(emitter_plane),
        "emitter_depth_a": float(z_surf),
        "n_atoms": int(len(pos_keep)),
        "absorber": absorber,
        "positions": pos_keep.tolist(),
    }


def compute_5_metrics(
    cs: np.ndarray, ref: np.ndarray, theta: np.ndarray | None = None, is_polar: bool = True
) -> dict[str, float]:
    """Exact 5-metric suite from m4_jctc_enrichment.py."""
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


WORKER_PED = r"""
import json, os, resource, sys, time
import numpy as np
from ase import Atoms

soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))

cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg["src"])
from msspec.calculator import MSSPEC

pos = np.asarray(cfg["positions"], dtype=float)
cl = Atoms(symbols=["Cu"] * len(pos), positions=pos, pbc=False)
cl.absorber = int(cfg["absorber"])

alg = cfg["algorithm"]
calc = MSSPEC(spectroscopy="PED", algorithm=alg, folder=cfg["folder"], txt=None)
calc.source_parameters.set_parameter("energy", 1740.0)
calc.calculation_parameters.set_parameter("vibrational_damping", None)

if alg == "gmres":
    calc.calculation_parameters.set_parameter("linear_solver_tolerance", float(cfg["tol"]))
    calc.calculation_parameters.set_parameter("linear_solver_max_iterations", int(cfg["cap"]))
    calc.calculation_parameters.set_parameter("linear_solver_restart", int(cfg["restart"]))
elif alg == "expansion":
    calc.calculation_parameters.set_parameter("RA_cutoff", int(cfg["ra_cutoff"]))
    calc.calculation_parameters.set_parameter("scattering_order", int(cfg["scattering_order"]))

if cfg.get("lmaxt") is not None:
    calc.tmatrix_parameters.set_parameter("lmax_mode", "imposed")
    calc.tmatrix_parameters.set_parameter("lmaxt", int(cfg["lmaxt"]))

calc.set_atoms(cl)

ph_times = []
sp_times = []
orig_tmat = calc.get_tmatrix
orig_spec = calc.run_spec

def wrapped_tmat(*args, **kwargs):
    t0 = time.perf_counter()
    res = orig_tmat(*args, **kwargs)
    ph_times.append(time.perf_counter() - t0)
    return res

def wrapped_spec(*args, **kwargs):
    t0 = time.perf_counter()
    res = orig_spec(*args, **kwargs)
    sp_times.append(time.perf_counter() - t0)
    return res

calc.get_tmatrix = wrapped_tmat
calc.run_spec = wrapped_spec

theta_grid = np.linspace(-90.0, 89.0, 180)
save_dict = {}
t_all0 = time.perf_counter()
try:
    for phi_val in cfg["phis"]:
        data = calc.get_theta_scan(
            level="2p",
            theta=theta_grid,
            phi=float(phi_val),
            kinetic_energy=807.2,
            malloc={"NPH_M": 400000, "NDIM_M": 1200000},
        )
        ds = data.get_last_dset()
        key = f"phi{int(round(phi_val))}"
        save_dict[f"theta_{key}"] = np.asarray(ds.theta, dtype=float)
        save_dict[f"cs_{key}"] = np.asarray(ds.cross_section, dtype=float)
    wall_total = time.perf_counter() - t_all0
    nlmax = int(calc.phagenio.nlmax)
    save_dict["nlmax"] = nlmax
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    ph_total = float(sum(ph_times))
    sp_total = float(sum(sp_times))
    sp_first = float(sp_times[0]) if sp_times else 0.0
    sp_second = float(sp_times[1]) if len(sp_times) > 1 else 0.0
    print(
        f"PY_DONE na={len(cl)} nlmax={nlmax} wall_total_s={wall_total:.6f} "
        f"phagen_total_s={ph_total:.6f} spec_total_s={sp_total:.6f} "
        f"spec_phi0_s={sp_first:.6f} spec_phi60_s={sp_second:.6f} rss_mib={rss_mib:.3f}",
        flush=True,
    )
finally:
    if save_dict:
        np.savez(cfg["out_npz"], **save_dict)
    try:
        calc.shutdown()
    except Exception:
        pass
"""


WORKER_RHO_GPU = r"""
import json, os, resource, sys, time
import numpy as np
from ase import Atoms

soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))

cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg["src"])
from msspec.calculator import MSSPEC

pos = np.asarray(cfg["positions"], dtype=float)
cl = Atoms(symbols=["Cu"] * len(pos), positions=pos, pbc=False)
cl.absorber = int(cfg["absorber"])

calc = MSSPEC(spectroscopy="PED", algorithm="gmres", folder=cfg["folder"], txt=None)
calc.source_parameters.set_parameter("energy", 1740.0)
calc.calculation_parameters.set_parameter("vibrational_damping", None)
calc.calculation_parameters.set_parameter("linear_solver_tolerance", 1e-3)
calc.calculation_parameters.set_parameter("linear_solver_max_iterations", 60)
calc.calculation_parameters.set_parameter("linear_solver_restart", 6)
calc.set_atoms(cl)

t0 = time.perf_counter()
try:
    calc.get_theta_scan(
        level="2p",
        theta=np.linspace(-90.0, 89.0, 180),
        phi=0.0,
        kinetic_energy=807.2,
        malloc={"NPH_M": 400000, "NDIM_M": 1200000},
    )
finally:
    wall = time.perf_counter() - t0
    nlmax = int(getattr(calc.phagenio, "nlmax", 0) or 0)
    try:
        calc.shutdown()
    except Exception:
        pass
print(f"PY_RHO na={len(cl)} nlmax={nlmax} wall_s={wall:.4f}", flush=True)
"""


WORKER_EIG_POWER = r"""
import json, os, resource, sys, time
import numpy as np
from ase import Atoms

soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))

cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg["src"])
from msspec.calculator import MSSPEC

pos = np.asarray(cfg["positions"], dtype=float)
cl = Atoms(symbols=["Cu"] * len(pos), positions=pos, pbc=False)
cl.absorber = int(cfg["absorber"])

calc = MSSPEC(spectroscopy="EIG", algorithm="power", folder=cfg["folder"], txt=None)
calc.calculation_parameters.set_parameter("vibrational_damping", None)
calc.set_atoms(cl)

t0 = time.perf_counter()
try:
    data = calc.get_eigen_values(kinetic_energy=807.2)
    ds = data.get_last_dset()
    sr = float(np.asarray(ds.spectral_radius, dtype=float).ravel()[0])
    wall = time.perf_counter() - t0
    nlmax = int(calc.phagenio.nlmax)
    print(f"PY_EIG_POWER na={len(cl)} nlmax={nlmax} rho={sr:.8f} wall_s={wall:.4f}", flush=True)
finally:
    try:
        calc.shutdown()
    except Exception:
        pass
"""


def _clean_env(extra: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("MSSPEC_"):
            del env[k]
    env["TMPDIR"] = str(WORK_TMP)
    env["MPLCONFIGDIR"] = str(WORK_MPL)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    for k, v in extra.items():
        env[k] = str(v)
    return env


def _parse_ped_log(txt: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "py": {},
        "gpu_solve_calls": [],
        "gpu_setup_calls": [],
        "gpu_post_calls": [],
        "gpu_iters_max": [],
        "gpu_vram_mb": [],
        "gpu_res_max": [],
        "edgedp_factorised_lines": [],
        "edgedp_on_factorised": False,
        "edgedp_off_or_fallback": False,
        "edgedp_timings": [],
        "edgedp_stream": None,
        "edgedp_order_lines": [],
    }
    for ln in txt.splitlines():
        s = ln.strip()
        if s.startswith("PY_DONE "):
            for tok in s.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    out["py"][k] = float(v)
        elif s.startswith("GPU_GMRES "):
            kv = {}
            for tok in s.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
            if "solve_s" in kv:
                out["gpu_solve_calls"].append(float(kv["solve_s"]))
            if "setup_s" in kv:
                out["gpu_setup_calls"].append(float(kv["setup_s"]))
            if "iters_max" in kv:
                out["gpu_iters_max"].append(int(float(kv["iters_max"])))
            if "vram_mb" in kv:
                out["gpu_vram_mb"].append(float(kv["vram_mb"]))
            if "res_max" in kv:
                out["gpu_res_max"].append(float(kv["res_max"]))
        elif s.startswith("GPU_POST "):
            for tok in s.split()[1:]:
                if tok.startswith("post_gpu_s="):
                    out["gpu_post_calls"].append(float(tok.split("=", 1)[1]))
        elif "EDGEDP:" in s:
            if "FACTORISED" in s:
                out["edgedp_factorised_lines"].append(s)
                m_st = re.search(r"([TF])\s+([TF])\s*$", s)
                if m_st:
                    out["edgedp_stream"] = (m_st.group(1) == "T")
            if "ON (factorised)" in s:
                out["edgedp_on_factorised"] = True
            if "OFF" in s or "not applicable" in s:
                out["edgedp_off_or_fallback"] = True
            if "seconds geom,bond factors,S1,recur" in s:
                nums = re.findall(r"[-+]?\d*\.\d+(?:[eEdD][-+]?\d+)?", s)
                if len(nums) >= 4:
                    out["edgedp_timings"].append(
                        {
                            "geom_s": float(nums[-4]),
                            "bond_s": float(nums[-3]),
                            "s1_s": float(nums[-2]),
                            "recur_s": float(nums[-1]),
                        }
                    )
            if "EDGEDP: order" in s:
                out["edgedp_order_lines"].append(s)
    return out


def run_ped_job(
    tag: str,
    cluster: dict[str, Any],
    algorithm: str,
    src_path: Path,
    env_extra: dict[str, str],
    *,
    tol: float = 1e-3,
    cap: int = 60,
    restart: int = 6,
    lmaxt: int | None = None,
    ra_cutoff: int | None = None,
    scattering_order: int | None = None,
    phis: tuple[float, ...] = PHIS_DEG,
    timeout: int = 600,
    force: bool = False,
) -> dict[str, Any]:
    run_dir = RUNS_DIR / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    row_path = run_dir / "row.json"
    log_path = run_dir / "run.log"
    npz_path = run_dir / "result.npz"

    if row_path.exists() and npz_path.exists() and not force:
        prev = json.loads(row_path.read_text())
        if prev.get("status") == "ok":
            print(
                f"  [SKIP {tag}] na={prev['na']} lmax={prev['lmax']} "
                f"solve={prev['solve_phi0_s']:.3f}s spec={prev['spec_phi0_s']:.3f}s",
                flush=True,
            )
            return prev

    calc_folder = WORK_DIR / f"calc_{tag}"
    shutil.rmtree(calc_folder, ignore_errors=True)
    if npz_path.exists():
        npz_path.unlink()

    cfg = {
        "src": str(src_path),
        "positions": cluster["positions"],
        "absorber": cluster["absorber"],
        "algorithm": algorithm,
        "folder": str(calc_folder),
        "out_npz": str(npz_path),
        "tol": tol,
        "cap": cap,
        "restart": restart,
        "lmaxt": lmaxt,
        "ra_cutoff": ra_cutoff,
        "scattering_order": scattering_order,
        "phis": list(phis),
    }

    env = _clean_env(env_extra)
    t0 = time.perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(
            [sys.executable, "-c", WORKER_PED, json.dumps(cfg)],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        rc = proc.returncode
        txt = proc.stdout + "\n" + proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = -9
        out_s = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        txt = out_s + "\n" + err_s
    sub_wall = time.perf_counter() - t0
    log_path.write_text(txt)
    shutil.rmtree(calc_folder, ignore_errors=True)

    parsed = _parse_ped_log(txt)
    py = parsed["py"]
    na = int(py.get("na", cluster["n_atoms"]))
    nlmax = int(py.get("nlmax", 0))
    n_mat = na * (nlmax + 1) ** 2 if nlmax > 0 else 0
    dense_gib = (16.0 * (n_mat ** 2)) / (1024.0 ** 3) if n_mat > 0 else 0.0

    ok = (not timed_out) and rc == 0 and npz_path.exists()
    status = "timeout" if timed_out else ("ok" if ok else "error")

    if algorithm == "expansion" and status == "ok":
        if (not parsed["edgedp_on_factorised"]) or parsed["edgedp_off_or_fallback"]:
            status = "fallback_error"

    if algorithm == "gmres":
        solve_phi0 = parsed["gpu_solve_calls"][0] if parsed["gpu_solve_calls"] else 0.0
        solve_mean = (
            float(np.mean(parsed["gpu_solve_calls"])) if parsed["gpu_solve_calls"] else 0.0
        )
        setup_mean = (
            float(np.mean(parsed["gpu_setup_calls"])) if parsed["gpu_setup_calls"] else 0.0
        )
        post_mean = (
            float(np.mean(parsed["gpu_post_calls"])) if parsed["gpu_post_calls"] else 0.0
        )
        iters_max = max(parsed["gpu_iters_max"]) if parsed["gpu_iters_max"] else 0
        vram_mb = max(parsed["gpu_vram_mb"]) if parsed["gpu_vram_mb"] else 0.0
        res_max = max(parsed["gpu_res_max"]) if parsed["gpu_res_max"] else float("nan")
        edgedp_recur_s = 0.0
        edgedp_bond_s = 0.0
        edgedp_geom_s = 0.0
        edgedp_s1_s = 0.0
        edgedp_total_s = 0.0
    else:
        t_list = parsed["edgedp_timings"]
        edgedp_geom_s = float(np.mean([x["geom_s"] for x in t_list])) if t_list else 0.0
        edgedp_bond_s = float(np.mean([x["bond_s"] for x in t_list])) if t_list else 0.0
        edgedp_s1_s = float(np.mean([x["s1_s"] for x in t_list])) if t_list else 0.0
        edgedp_recur_s = float(np.mean([x["recur_s"] for x in t_list])) if t_list else 0.0
        edgedp_total_s = edgedp_geom_s + edgedp_bond_s + edgedp_s1_s + edgedp_recur_s
        solve_phi0 = float(py.get("spec_phi0_s", 0.0))
        solve_mean = float(py.get("spec_total_s", 0.0)) / max(1, len(phis))
        setup_mean = edgedp_geom_s + edgedp_bond_s
        post_mean = 0.0
        iters_max = int(scattering_order or 0)
        vram_mb = 0.0
        res_max = float("nan")

    row = {
        "tag": tag,
        "status": status,
        "rc": rc,
        "algorithm": algorithm,
        "radius_a": cluster["radius_a"],
        "emitter_plane": cluster["emitter_plane"],
        "emitter_depth_a": cluster["emitter_depth_a"],
        "na": na,
        "lmax": nlmax,
        "lmaxt_param": lmaxt,
        "n_mat": n_mat,
        "dense_gib": dense_gib,
        "tol": tol if algorithm == "gmres" else None,
        "ra_cutoff": ra_cutoff,
        "scattering_order": scattering_order,
        "omp_threads": int(env.get("OMP_NUM_THREADS", "1")),
        "solve_phi0_s": solve_phi0,
        "solve_mean_s": solve_mean,
        "setup_mean_s": setup_mean,
        "post_mean_s": post_mean,
        "spec_phi0_s": float(py.get("spec_phi0_s", 0.0)),
        "spec_phi60_s": float(py.get("spec_phi60_s", 0.0)),
        "spec_total_s": float(py.get("spec_total_s", 0.0)),
        "phagen_total_s": float(py.get("phagen_total_s", 0.0)),
        "wall_total_s": float(py.get("wall_total_s", sub_wall)),
        "iters_max": iters_max,
        "vram_mb": vram_mb,
        "rss_mib": float(py.get("rss_mib", 0.0)),
        "res_max": res_max,
        "edgedp_on_factorised": parsed["edgedp_on_factorised"],
        "edgedp_off_or_fallback": parsed["edgedp_off_or_fallback"],
        "edgedp_stream": parsed["edgedp_stream"],
        "edgedp_geom_s": edgedp_geom_s,
        "edgedp_bond_s": edgedp_bond_s,
        "edgedp_s1_s": edgedp_s1_s,
        "edgedp_recur_s": edgedp_recur_s,
        "edgedp_total_s": edgedp_total_s,
        "edgedp_header": (
            parsed["edgedp_factorised_lines"][0] if parsed["edgedp_factorised_lines"] else ""
        ),
    }
    row_path.write_text(json.dumps(row, indent=2) + "\n")
    extra_s = (
        f" fact={parsed['edgedp_on_factorised']} recur={edgedp_recur_s:.3f}s"
        if algorithm == "expansion"
        else ""
    )
    print(
        f"  [{tag}] st={status} na={na} lmax={nlmax} N={n_mat} dense={dense_gib:.1f}GiB "
        f"solve0={solve_phi0:.3f}s spec0={row['spec_phi0_s']:.3f}s vram={vram_mb:.1f}MiB "
        f"it={iters_max} rss={row['rss_mib']:.0f}MiB{extra_s}",
        flush=True,
    )
    if status != "ok":
        tail = "\n".join(txt.splitlines()[-12:])
        print(f"    [WARN {tag}] tail:\n{tail}", flush=True)
    return row


def _read_hessenberg_bin(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    m_done = int(np.frombuffer(raw, dtype=np.int32, count=1, offset=0)[0])
    return np.frombuffer(raw, dtype=np.complex128, count=m_done * m_done, offset=4).reshape(
        m_done, m_done
    )


def run_spectral_probes(cluster: dict[str, Any], force: bool = False) -> dict[str, Any]:
    out_path = RES_DIR / "spectral_radius.json"
    if out_path.exists() and not force:
        prev = json.loads(out_path.read_text())
        if prev.get("gpu_arnoldi_unprecond", {}).get("status") == "ok":
            print(
                f"  [SKIP spectral] rho(K)={prev['gpu_arnoldi_unprecond']['rho']:.6f}, "
                f"rho(E_poly)={prev['gpu_arnoldi_poly2']['rho']:.6f}",
                flush=True,
            )
            return prev

    results: dict[str, Any] = {}
    for label, rho_precond, precond_kind in [
        ("gpu_arnoldi_unprecond", 0, "none"),
        ("gpu_arnoldi_poly2", 1, "poly_near"),
    ]:
        folder = WORK_DIR / f"rho_{label}"
        dump_bin = WORK_DIR / f"rho_{label}.bin"
        shutil.rmtree(folder, ignore_errors=True)
        if dump_bin.exists():
            dump_bin.unlink()

        env = _clean_env(
            {
                "MSSPEC_GPU_GMRES": "1",
                "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                "MSSPEC_GPU_GMRES_PREC": "mp32_ref",
                "MSSPEC_GPU_GMRES_PRECOND": precond_kind,
                "MSSPEC_GPU_GMRES_P3_ORDER": "2",
                "MSSPEC_GPU_GMRES_P3_RCUT_MULT": "1.15",
                "MSSPEC_GPU_RHO_PROBE": "80",
                "MSSPEC_GPU_RHO_PRECOND": str(rho_precond),
                "MSSPEC_GPU_RHO_EXIT": "1",
                "MSSPEC_GPU_RHO_DUMP": str(dump_bin),
                "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
            }
        )
        cfg = {
            "src": str(SRC_GPU),
            "positions": cluster["positions"],
            "absorber": cluster["absorber"],
            "folder": str(folder),
        }
        t0 = time.perf_counter()
        timed_out = False
        try:
            p = subprocess.run(
                [sys.executable, "-c", WORKER_RHO_GPU, json.dumps(cfg)],
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
            )
            rc = p.returncode
            txt = p.stdout + "\n" + p.stderr
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = -9
            txt = ""
        wall = time.perf_counter() - t0
        (RUNS_DIR / f"{label}.log").write_text(txt)
        ok = (not timed_out) and rc == 0 and dump_bin.exists()
        rec: dict[str, Any] = {
            "status": "timeout" if timed_out else ("ok" if ok else "error"),
            "wall_s": wall,
        }
        if ok:
            H = _read_hessenberg_bin(dump_bin)
            m_done = int(H.shape[0])
            eigs = np.linalg.eigvals(H)
            rho = float(np.max(np.abs(eigs)))
            prev_m = min(60, max(1, m_done - 1))
            rho_prev = float(np.max(np.abs(np.linalg.eigvals(H[:prev_m, :prev_m]))))
            rec.update(
                {
                    "m_done": m_done,
                    "rho": rho,
                    "rho_prev_m": prev_m,
                    "rho_prev": rho_prev,
                    "delta_rho": abs(rho - rho_prev),
                }
            )
            dump_bin.unlink()
        shutil.rmtree(folder, ignore_errors=True)
        results[label] = rec
        print(
            f"  [RHO {label}] st={rec['status']} rho={rec.get('rho', float('nan')):.6f} "
            f"m={rec.get('m_done', 0)} wall={wall:.2f}s",
            flush=True,
        )

    eig_folder = WORK_DIR / "eig_power"
    shutil.rmtree(eig_folder, ignore_errors=True)
    env_eig = _clean_env({"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "1"})
    cfg_eig = {
        "src": str(SRC_GPU),
        "positions": cluster["positions"],
        "absorber": cluster["absorber"],
        "folder": str(eig_folder),
    }
    t0 = time.perf_counter()
    timed_out = False
    try:
        p = subprocess.run(
            [sys.executable, "-c", WORKER_EIG_POWER, json.dumps(cfg_eig)],
            env=env_eig,
            capture_output=True,
            text=True,
            timeout=180,
        )
        rc = p.returncode
        txt = p.stdout + "\n" + p.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = -9
        out_s = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        txt = out_s + "\n" + err_s
    wall_eig = time.perf_counter() - t0
    (RUNS_DIR / "eig_power.log").write_text(txt)
    shutil.rmtree(eig_folder, ignore_errors=True)
    eig_rec: dict[str, Any] = {
        "status": "timeout" if timed_out else ("ok" if rc == 0 else "error"),
        "wall_s": wall_eig,
    }
    for ln in txt.splitlines():
        if ln.startswith("PY_EIG_POWER "):
            for tok in ln.split()[1:]:
                k, v = tok.split("=", 1)
                eig_rec[k] = float(v)
    results["msspec_eig_power"] = eig_rec
    print(
        f"  [EIG power] st={eig_rec['status']} rho={eig_rec.get('rho', float('nan'))} "
        f"wall={wall_eig:.2f}s",
        flush=True,
    )

    out_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("probe", "main", "eig", "all"),
        default="all",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    print("=== Step 1A: Probe R = 8.5 A and R = 9.5 A (Cu(111), p = 2, 807.2 eV) ===", flush=True)
    probe_rows = []
    clusters_probe = {}
    for rad in (8.5, 9.5):
        cl = build_cu111_cluster_dict(rad, emitter_plane=2)
        clusters_probe[rad] = cl
        tag = f"probe_R{str(rad).replace('.', 'p')}_gpu_best"
        r = run_ped_job(
            tag,
            cl,
            "gmres",
            SRC_GPU,
            ENV_BEST_P3,
            tol=1e-3,
            cap=60,
            restart=6,
            phis=(0.0,),
            timeout=240,
            force=args.force,
        )
        probe_rows.append(r)

    selected_rad = None
    for r in sorted(probe_rows, key=lambda x: x["radius_a"], reverse=True):
        if r["status"] == "ok" and r["vram_mb"] < 3200.0 and r["solve_phi0_s"] < 120.0:
            selected_rad = r["radius_a"]
            break
    if selected_rad is None:
        raise RuntimeError(f"No probe cluster satisfied VRAM<3200 MiB and solve<120s: {probe_rows}")

    cluster = clusters_probe[selected_rad]
    print(
        f"=== Selected cluster: Cu(111) R={selected_rad:.1f} A, p=2, "
        f"depth={cluster['emitter_depth_a']:.4f} A, na={cluster['n_atoms']} ===",
        flush=True,
    )
    if args.stage == "probe":
        return

    rows: list[dict[str, Any]] = []
    if args.stage in ("main", "all"):
        print("=== Step 1B: GPU GMRES Reference (tau=1e-4), Production (tau=1e-3), and lmax=8 ===", flush=True)
        r_ref = run_ped_job(
            "gpu_ref_tol4",
            cluster,
            "gmres",
            SRC_GPU,
            ENV_MP32_REF_P3,
            tol=1e-4,
            cap=60,
            restart=6,
            timeout=600,
            force=args.force,
        )
        rows.append(r_ref)
        ref_lmax = r_ref["lmax"]
        rows.append(
            run_ped_job(
                "gpu_best",
                cluster,
                "gmres",
                SRC_GPU,
                ENV_BEST_P3,
                tol=1e-3,
                cap=60,
                restart=6,
                timeout=360,
                force=args.force,
            )
        )
        rows.append(
            run_ped_job(
                "gpu_lmax8",
                cluster,
                "gmres",
                SRC_GPU,
                ENV_BEST_P3,
                tol=1e-3,
                cap=60,
                restart=6,
                lmaxt=8,
                timeout=240,
                force=args.force,
            )
        )

        print("=== Step 1C: MsSpec_SE_fast Factorised Edge Recursion Sweep ===", flush=True)
        se_jobs = [
            ("se_ra3_n2_8t", 3, 2, 8),
            ("se_ra3_n3_8t", 3, 3, 8),
            ("se_ra3_n4_8t", 3, 4, 8),
            ("se_ra3_n6_8t", 3, 6, 8),
            ("se_ra3_n8_8t", 3, 8, 8),
            ("se_ra3_n10_8t", 3, 10, 8),
            ("se_ra3_n8_14t", 3, 8, 14),
            ("se_ra6_n4_8t", 6, 4, 8),
            ("se_ra6_n6_8t", 6, 6, 8),
            ("se_ra6_n8_8t", 6, 8, 8),
        ]
        for tag, ra_cut, sc_ord, nthr in se_jobs:
            env_se = {**ENV_SE_FAST_BASE, "OMP_NUM_THREADS": str(nthr)}
            r = run_ped_job(
                tag,
                cluster,
                "expansion",
                SRC_SE_FAST,
                env_se,
                ra_cutoff=ra_cut,
                scattering_order=sc_ord,
                timeout=600,
                force=args.force,
            )
            if r["status"] == "fallback_error":
                raise RuntimeError(
                    f"ABORT: {tag} triggered path-enumeration fallback or EDGEDP OFF! "
                    f"Inspect {RUNS_DIR / tag / 'run.log'}"
                )
            if r["status"] == "ok" and r["lmax"] != ref_lmax:
                raise RuntimeError(
                    f"ABORT: nlmax mismatch between {tag} (lmax={r['lmax']}) and gpu_ref_tol4 (lmax={ref_lmax})!"
                )
            rows.append(r)

    spectral = {}
    if args.stage in ("eig", "all"):
        print("=== Step 1D: Spectral Radius Probes (GPU Arnoldi & EIG power) ===", flush=True)
        spectral = run_spectral_probes(cluster, force=args.force)

    if args.stage not in ("main", "all"):
        return

    ref_npz = np.load(RUNS_DIR / "gpu_ref_tol4" / "result.npz")
    th0_ref = np.asarray(ref_npz["theta_phi0"], dtype=float)
    cs0_ref = np.asarray(ref_npz["cs_phi0"], dtype=float)
    th60_ref = np.asarray(ref_npz["theta_phi60"], dtype=float)
    cs60_ref = np.asarray(ref_npz["cs_phi60"], dtype=float)

    curves_save: dict[str, Any] = {
        "theta_phi0": th0_ref,
        "theta_phi60": th60_ref,
        "radius_a": np.array(selected_rad),
        "n_atoms": np.array(cluster["n_atoms"]),
        "emitter_depth_a": np.array(cluster["emitter_depth_a"]),
    }

    for r in rows:
        tag = r["tag"]
        p_npz = RUNS_DIR / tag / "result.npz"
        if r["status"] != "ok" or not p_npz.exists():
            continue
        d = np.load(p_npz)
        cs0 = np.asarray(d["cs_phi0"], dtype=float)
        cs60 = np.asarray(d["cs_phi60"], dtype=float)
        curves_save[f"cs_phi0_{tag}"] = cs0
        curves_save[f"cs_phi60_{tag}"] = cs60

        m0 = compute_5_metrics(cs0, cs0_ref, th0_ref, is_polar=True)
        m60 = compute_5_metrics(cs60, cs60_ref, th60_ref, is_polar=True)
        m_comb = compute_5_metrics(
            np.concatenate([cs0, cs60]),
            np.concatenate([cs0_ref, cs60_ref]),
            None,
            is_polar=False,
        )
        r["phi0_eps2_pct"] = m0["eps_2_pct"]
        r["phi0_epsinf_pct"] = m0["eps_inf_pct"]
        r["phi0_R_pendry"] = m0["R_pendry"]
        r["phi0_R2"] = m0["R2"]
        r["phi0_one_minus_r"] = m0["one_minus_r"]

        r["phi60_eps2_pct"] = m60["eps_2_pct"]
        r["phi60_epsinf_pct"] = m60["eps_inf_pct"]
        r["phi60_R_pendry"] = m60["R_pendry"]
        r["phi60_R2"] = m60["R2"]
        r["phi60_one_minus_r"] = m60["one_minus_r"]

        r["comb_eps2_pct"] = m_comb["eps_2_pct"]
        r["comb_R2"] = m_comb["R2"]
        r["comb_one_minus_r"] = m_comb["one_minus_r"]
        r["mean_R_pendry"] = 0.5 * (m0["R_pendry"] + m60["R_pendry"])

    np.savez(RES_DIR / "cu807_curves.npz", **curves_save)

    csv_fields = [
        "tag", "status", "algorithm", "radius_a", "na", "lmax", "n_mat", "dense_gib",
        "ra_cutoff", "scattering_order", "omp_threads",
        "solve_phi0_s", "solve_mean_s", "setup_mean_s", "post_mean_s",
        "spec_phi0_s", "spec_phi60_s", "phagen_total_s", "wall_total_s",
        "iters_max", "vram_mb", "rss_mib", "edgedp_on_factorised", "edgedp_stream",
        "edgedp_recur_s", "edgedp_total_s",
        "phi0_eps2_pct", "phi0_epsinf_pct", "phi0_R_pendry", "phi0_R2", "phi0_one_minus_r",
        "phi60_eps2_pct", "phi60_epsinf_pct", "phi60_R_pendry", "phi60_R2", "phi60_one_minus_r",
        "comb_eps2_pct", "mean_R_pendry", "comb_one_minus_r",
    ]
    with open(RES_DIR / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    summary_obj = {
        "cluster": {k: v for k, v in cluster.items() if k != "positions"},
        "probe_rows": probe_rows,
        "rows": rows,
        "spectral": spectral,
    }
    (RES_DIR / "summary.json").write_text(json.dumps(summary_obj, indent=2) + "\n")
    print(f"=== Saved {RES_DIR / 'summary.csv'}, summary.json, cu807_curves.npz ===", flush=True)


if __name__ == "__main__":
    main()
