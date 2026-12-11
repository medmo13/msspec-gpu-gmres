#!/usr/bin/env python3
"""
Extended baseline comparisons for CEA Saclay Ag(001) Ag 3d5/2 (E_k = 1,118.70 eV):
  1A. Verify exact next-shell dense LU memory wall (R = 5.8 A, p = 2) and run direct
      20-thread CPU Dense LU verification on R = 5.5 A (p = 0, p = 2, plus p = 3..5 if fast),
      complementing the already-saved R5.5_p1_cpu_lu_20t run.
  1B. GPU Arnoldi spectral radius probes rho(K) and rho(E_poly) on Ag(001) at 1,118.70 eV.
  1C. Probe and run the maximum practical 6-layer (p = 0..5) series-expansion stereographic
      scan using MsSpec_SE_fast (Factorised Edge Recursion under averaged_tl and triple-table
      Edge DP under debye_waller, plus a vanilla path-enumeration probe for context).

Saves results/exp_ag001/extra_baselines.json and results/exp_ag001/exp_vs_sim_maps_extra.npz
without modifying any existing exp_ag001_benchmark.py outputs.
"""

from __future__ import annotations

import argparse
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
BENCH_DIR = ROOT / "benchmarks"
SRC_GPU = ROOT / "msspec_src"
SRC_SE_FAST = Path(
    "/home/mohammed/Desktop/REAL-WORK/MsSpec_SE_fast/release/msspec_fast_SE_fact/code/src"
)
OUT_DIR = ROOT / "results" / "exp_ag001"
RUNS_DIR = OUT_DIR / "runs"
EXTRA_RUNS = OUT_DIR / "runs_extra"
WORK_DIR = ROOT / ".work" / "exp_ag001_extra"
WORK_TMP = ROOT / ".work" / "tmp"
WORK_MPL = ROOT / ".work" / "mpl"

for _d in (EXTRA_RUNS, WORK_DIR, WORK_TMP, WORK_MPL):
    _d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BENCH_DIR))
from exp_ag001_benchmark import (
    ENV_GPU_BEST,
    eval_anisotropy_2d,
    fit_azimuth_offset,
    resample_osterwalder_to_grid,
    smooth_polar_phi,
)

WORKER_AG001 = r"""
import json, math, os, resource, sys, time
import numpy as np
from ase.build import bulk

soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))

cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg["src"])
from msspec.calculator import MSSPEC

def build_ag001_cluster(radius_ang: float, plane_idx: int):
    a = 4.0853
    cell = bulk("Ag", crystalstructure="fcc", a=a, cubic=True)
    reach = radius_ang + 4.0 * a + 3.0
    reps = int(math.ceil(2.0 * reach / a)) + 1
    block = cell.repeat((reps, reps, reps))
    block.positions -= block.positions.mean(axis=0)
    z = block.positions[:, 2]
    window = np.hypot(block.positions[:, 0], block.positions[:, 1]) < reach * 0.5
    levels = np.unique(np.round(z[window & (np.abs(z) < max(4.0 * a, radius_ang + 2.0 * a))], 3))[::-1]
    surface = levels[np.argmin(np.abs(levels))]
    below = [lv for lv in levels if lv <= surface + 1e-6]
    emitter_level = below[plane_idx]
    cands = np.where(np.abs(z - emitter_level) < 0.02)[0]
    emitter_idx = cands[int(np.argmin(np.hypot(block.positions[cands, 0], block.positions[cands, 1])))]
    block.positions -= block.positions[emitter_idx]
    r = np.linalg.norm(block.positions, axis=1)
    keep = (r <= radius_ang) & (block.positions[:, 2] <= (surface - emitter_level) + 0.02)
    cl = block[keep]
    cl.absorber = int(np.where(np.linalg.norm(cl.positions, axis=1) < 1e-6)[0][0])
    cl.set_pbc(False)
    return cl, float(surface - emitter_level)

cl, emitter_depth = build_ag001_cluster(float(cfg["radius"]), int(cfg["plane"]))
alg = cfg["alg"]
calc = MSSPEC(spectroscopy="PED", algorithm=alg, folder=cfg["folder"], txt=None)
calc.source_parameters.set_parameter("energy", 1486.6)
calc.calculation_parameters.set_parameter("vibrational_damping", cfg["damping"])
if cfg["damping"] is not None:
    calc.calculation_parameters.set_parameter("use_debye_model", True)
    calc.calculation_parameters.set_parameter("temperature", 300.0)
    calc.calculation_parameters.set_parameter("debye_temperature", 225.0)
if alg == "gmres":
    calc.calculation_parameters.set_parameter("linear_solver_tolerance", float(cfg.get("tol", 1e-3)))
    calc.calculation_parameters.set_parameter("linear_solver_max_iterations", int(cfg.get("cap", 60)))
    calc.calculation_parameters.set_parameter("linear_solver_restart", 6)
elif alg == "expansion":
    calc.calculation_parameters.set_parameter("RA_cutoff", int(cfg["ra_cutoff"]))
    calc.calculation_parameters.set_parameter("scattering_order", int(cfg["scattering_order"]))
calc.set_atoms(cl)

ph_s_list = []
sp_s_list = []
orig_tm = calc.get_tmatrix
orig_sp = calc.run_spec

def timed_tm(*args, **kwargs):
    t0 = time.perf_counter()
    res = orig_tm(*args, **kwargs)
    ph_s_list.append(time.perf_counter() - t0)
    return res

def timed_sp(*args, **kwargs):
    t0 = time.perf_counter()
    res = orig_sp(*args, **kwargs)
    sp_s_list.append(time.perf_counter() - t0)
    return res

calc.get_tmatrix = timed_tm
calc.run_spec = timed_sp

malloc = {"NPH_M": 400000, "NDIM_M": 1200000}
theta_grid = np.linspace(0.0, 72.0, 37)
phi_grid = np.linspace(0.0, 360.0, 181)

save_dict = {
    "natoms": len(cl),
    "radius": float(cfg["radius"]),
    "plane": int(cfg["plane"]),
    "emitter_depth_a": emitter_depth,
}
t0 = time.perf_counter()
try:
    data = calc.get_theta_phi_scan(
        level="3d",
        theta=theta_grid,
        phi=phi_grid,
        kinetic_energy=1118.70,
        malloc=malloc,
    )
    wall_s = time.perf_counter() - t0
    ds = data.get_last_dset()
    nlmax = int(calc.phagenio.nlmax)
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    save_dict["theta"] = np.asarray(ds.theta, dtype=float)
    save_dict["phi"] = np.asarray(ds.phi, dtype=float)
    save_dict["cs"] = np.asarray(ds.cross_section, dtype=float)
    save_dict["nlmax"] = nlmax
    print(
        f"PY_DONE natoms={len(cl)} depth_a={emitter_depth:.4f} nlmax={nlmax} "
        f"wall_s={wall_s:.6f} phagen_s={sum(ph_s_list):.6f} spec_s={sum(sp_s_list):.6f} "
        f"rss_mib={rss_mib:.3f}",
        flush=True,
    )
finally:
    if "cs" in save_dict:
        np.savez(cfg["out_npz"], **save_dict)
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


def _parse_log(txt: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "py": {},
        "n_dim": 0,
        "gpu_solve_s": 0.0,
        "gpu_setup_s": 0.0,
        "gpu_vram_mb": 0.0,
        "gpu_iters": 0,
        "edgedp_on_factorised": False,
        "edgedp_on_triple": False,
        "edgedp_off": False,
        "edgedp_not_applicable": False,
        "edgedp_stream": None,
        "edgedp_header": "",
        "edgedp_recur_s": 0.0,
        "edgedp_total_s": 0.0,
    }
    for ln in txt.splitlines():
        s = ln.strip()
        if s.startswith("PY_DONE "):
            for tok in s.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    out["py"][k] = float(v)
        elif s.startswith("GPU_GMRES "):
            for tok in s.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k == "n":
                        out["n_dim"] = int(float(v))
                    elif k == "solve_s":
                        out["gpu_solve_s"] = float(v)
                    elif k == "setup_s":
                        out["gpu_setup_s"] = float(v)
                    elif k == "vram_mb":
                        out["gpu_vram_mb"] = float(v)
                    elif k == "iters_max":
                        out["gpu_iters"] = int(float(v))
        elif "MSSPEC_TIMING" in s and "=" in s:
            parts = s.split("=", 1)[1].strip().split()
            if len(parts) >= 4:
                out["n_dim"] = int(float(parts[3]))
        elif "EDGEDP:" in s:
            if "FACTORISED" in s or "RA order NO=" in s:
                out["edgedp_header"] = s
            if "ON (factorised)" in s:
                out["edgedp_on_factorised"] = True
            elif "EDGEDP: ON, atoms" in s:
                out["edgedp_on_triple"] = True
            if "EDGEDP: OFF" in s:
                out["edgedp_off"] = True
            if "not applicable" in s:
                out["edgedp_not_applicable"] = True
            if "streaming" in s:
                out["edgedp_stream"] = True
            if "seconds geom," in s:
                nums = re.findall(r"[-+]?\d*\.\d+(?:[eEdD][-+]?\d+)?", s)
                if len(nums) >= 4:
                    out["edgedp_recur_s"] = float(nums[-1])
                    out["edgedp_total_s"] = sum(float(x) for x in nums[-4:])
    return out


def run_job(
    tag: str,
    radius: float,
    plane: int,
    alg: str,
    src_path: Path,
    damping: str | None,
    env_extra: dict[str, str],
    *,
    ra_cutoff: int | None = None,
    scattering_order: int | None = None,
    timeout: int = 1200,
    force: bool = False,
) -> dict[str, Any]:
    rdir = EXTRA_RUNS / tag
    rdir.mkdir(parents=True, exist_ok=True)
    row_path = rdir / "row.json"
    log_path = rdir / "run.log"
    npz_path = rdir / "result.npz"

    if row_path.exists() and not force:
        prev = json.loads(row_path.read_text())
        if prev.get("status") == "ok" and npz_path.exists():
            print(
                f"  [SKIP {tag}] na={prev['na']} lmax={prev['nlmax']} spec={prev['spec_s']:.2f}s wall={prev['wall_s']:.2f}s",
                flush=True,
            )
            return prev

    calc_folder = WORK_DIR / f"calc_{tag}"
    shutil.rmtree(calc_folder, ignore_errors=True)
    if npz_path.exists():
        npz_path.unlink()

    cfg = {
        "src": str(src_path),
        "radius": float(radius),
        "plane": int(plane),
        "alg": alg,
        "damping": damping,
        "ra_cutoff": ra_cutoff,
        "scattering_order": scattering_order,
        "folder": str(calc_folder),
        "out_npz": str(npz_path),
    }
    env = _clean_env(env_extra)
    t0 = time.perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(
            [sys.executable, "-c", WORKER_AG001, json.dumps(cfg)],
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

    p = _parse_log(txt)
    py = p["py"]
    na = int(py.get("natoms", 0))
    nlmax = int(py.get("nlmax", 0))
    n_dim = p["n_dim"]
    dense_gib = (16.0 * (n_dim ** 2)) / (1024.0 ** 3) if n_dim > 0 else 0.0
    ok = (not timed_out) and rc == 0 and npz_path.exists()
    status = "timeout" if timed_out else ("ok" if ok else "error")

    row = {
        "tag": tag,
        "status": status,
        "rc": rc,
        "radius": float(radius),
        "plane": int(plane),
        "alg": alg,
        "damping": damping,
        "ra_cutoff": ra_cutoff,
        "scattering_order": scattering_order,
        "na": na,
        "nlmax": nlmax,
        "n": n_dim,
        "dense_gib": dense_gib,
        "gpu_solve_s": p["gpu_solve_s"],
        "gpu_vram_mb": p["gpu_vram_mb"],
        "gpu_iters": p["gpu_iters"],
        "spec_s": float(py.get("spec_s", 0.0)),
        "phagen_s": float(py.get("phagen_s", 0.0)),
        "wall_s": float(py.get("wall_s", sub_wall)),
        "rss_mib": float(py.get("rss_mib", 0.0)),
        "edgedp_on_factorised": p["edgedp_on_factorised"],
        "edgedp_on_triple": p["edgedp_on_triple"],
        "edgedp_off": p["edgedp_off"],
        "edgedp_not_applicable": p["edgedp_not_applicable"],
        "edgedp_stream": p["edgedp_stream"],
        "edgedp_recur_s": p["edgedp_recur_s"],
        "edgedp_total_s": p["edgedp_total_s"],
        "edgedp_header": p["edgedp_header"],
    }
    row_path.write_text(json.dumps(row, indent=2) + "\n")
    print(
        f"  [{tag}] st={status} na={na} lmax={nlmax} N={n_dim} dense={dense_gib:.2f}GiB "
        f"spec={row['spec_s']:.2f}s wall={row['wall_s']:.2f}s rss={row['rss_mib']:.0f}MiB "
        f"fact={row['edgedp_on_factorised']} trip={row['edgedp_on_triple']}",
        flush=True,
    )
    return row


def run_rho_probe(radius: float, plane: int, force: bool = False) -> dict[str, Any]:
    out_p = EXTRA_RUNS / f"rho_R{radius:.1f}_p{plane}.json"
    if out_p.exists() and not force:
        prev = json.loads(out_p.read_text())
        if prev.get("unprecond", {}).get("status") == "ok":
            return prev

    res: dict[str, Any] = {}
    for lab, rp, pk in [("unprecond", 0, "none"), ("poly2", 1, "poly_near")]:
        folder = WORK_DIR / f"rho_{radius:.1f}_p{plane}_{lab}"
        dump_bin = WORK_DIR / f"rho_{radius:.1f}_p{plane}_{lab}.bin"
        shutil.rmtree(folder, ignore_errors=True)
        if dump_bin.exists():
            dump_bin.unlink()
        env = _clean_env(
            {
                "MSSPEC_GPU_GMRES": "1",
                "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                "MSSPEC_GPU_GMRES_PREC": "mp32_ref",
                "MSSPEC_GPU_GMRES_PRECOND": pk,
                "MSSPEC_GPU_GMRES_P3_ORDER": "2",
                "MSSPEC_GPU_GMRES_P3_RCUT_MULT": "1.15",
                "MSSPEC_GPU_RHO_PROBE": "80",
                "MSSPEC_GPU_RHO_PRECOND": str(rp),
                "MSSPEC_GPU_RHO_EXIT": "1",
                "MSSPEC_GPU_RHO_DUMP": str(dump_bin),
                "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
            }
        )
        cfg = {
            "src": str(SRC_GPU),
            "radius": float(radius),
            "plane": int(plane),
            "alg": "gmres",
            "damping": "debye_waller",
            "folder": str(folder),
            "out_npz": str(WORK_DIR / "unused_rho.npz"),
        }
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-c", WORKER_AG001, json.dumps(cfg)],
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = -9
        wall = time.perf_counter() - t0
        ok = rc == 0 and dump_bin.exists()
        rec: dict[str, Any] = {"status": "ok" if ok else "error", "wall_s": wall}
        if ok:
            raw = dump_bin.read_bytes()
            m_done = int(np.frombuffer(raw, dtype=np.int32, count=1, offset=0)[0])
            H = np.frombuffer(raw, dtype=np.complex128, count=m_done * m_done, offset=4).reshape(
                m_done, m_done
            )
            eigs = np.linalg.eigvals(H)
            rec["m_done"] = m_done
            rec["rho"] = float(np.max(np.abs(eigs)))
            dump_bin.unlink()
        shutil.rmtree(folder, ignore_errors=True)
        res[lab] = rec
        print(
            f"  [RHO R={radius:.1f} p={plane} {lab}] st={rec['status']} rho={rec.get('rho', float('nan')):.6f} wall={wall:.2f}s",
            flush=True,
        )
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    return res


def analyze_6layer_stack(run_paths: list[Path], label: str) -> dict[str, Any]:
    exp_d = np.load(OUT_DIR / "exp_ag001_processed.npz")
    th_exp = exp_d["theta"]
    ph_exp = exp_d["phi"]
    chi_exp = exp_d["chi_exp"]
    mask_fit = (th_exp >= 6.0) & (th_exp <= 68.0)

    tot_cs = None
    th_g = ph_g = None
    rows = []
    for rdir in run_paths:
        rows.append(json.loads((rdir / "row.json").read_text()))
        d = np.load(rdir / "result.npz")
        tg, pg, cs_2d = resample_osterwalder_to_grid(
            np.asarray(d["theta"], float), np.asarray(d["phi"], float), np.asarray(d["cs"], float)
        )
        th_g, ph_g = tg, pg
        tot_cs = cs_2d if tot_cs is None else (tot_cs + cs_2d)

    sm = smooth_polar_phi(tot_cs, float(th_g[1] - th_g[0]), float(ph_g[1] - ph_g[0]), 2.5)
    chi2d = eval_anisotropy_2d(th_g, ph_g, sm)
    phi0, ra, rc, chi_pts = fit_azimuth_offset(th_g, ph_g, chi2d, th_exp, ph_exp, chi_exp, mask_fit)
    return {
        "label": label,
        "phi0_deg": phi0,
        "R_a": ra,
        "pearson_r": rc,
        "na_min": min(r["na"] for r in rows),
        "na_max": max(r["na"] for r in rows),
        "nlmax": rows[1]["nlmax"],
        "wall_6layers_s": float(sum(r["wall_s"] for r in rows)),
        "spec_6layers_s": float(sum(r["spec_s"] for r in rows)),
        "rss_max_gib": max(r.get("rss_mib", r.get("peak_rss_mib", 0.0)) for r in rows) / 1024.0,
        "chi2d": chi2d,
        "chi_sim_pts": chi_pts,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_summary: dict[str, Any] = {}
    maps_extra: dict[str, Any] = {}

    print("=== 1A: Max Dense LU CPU Verification (R=5.8 A wall + R=5.5 A 20T LU) ===", flush=True)
    r58_probe = run_job(
        "probe_R5p8_p2_gpu", 5.8, 2, "gmres", SRC_GPU, "debye_waller", ENV_GPU_BEST,
        timeout=120, force=args.force
    )
    out_summary["next_shell_R5p8_p2_probe"] = r58_probe

    lu_env = {"OPENBLAS_NUM_THREADS": "20", "OMP_NUM_THREADS": "1"}
    r55_p0_lu = run_job(
        "R5p5_p0_cpu_lu_20t", 5.5, 0, "inversion", SRC_GPU, "debye_waller", lu_env,
        timeout=900, force=args.force
    )
    r55_p2_lu = run_job(
        "R5p5_p2_cpu_lu_20t", 5.5, 2, "inversion", SRC_GPU, "debye_waller", lu_env,
        timeout=2400, force=args.force
    )
    r55_p1_lu = json.loads((RUNS_DIR / "R5.5_p1_cpu_lu_20t" / "row.json").read_text())
    for p_idx, lrow in [(0, r55_p0_lu), (2, r55_p2_lu)]:
        grow = json.loads((RUNS_DIR / f"R5.5_p{p_idx}_gpu_best" / "row.json").read_text())
        lrow["n"] = grow["n"]
        lrow["dense_gib"] = grow["dense_gib"]
        (EXTRA_RUNS / lrow["tag"] / "row.json").write_text(json.dumps(lrow, indent=2) + "\n")

    lu_parity = {}
    for p_idx, lu_dir in [
        (0, EXTRA_RUNS / "R5p5_p0_cpu_lu_20t"),
        (1, RUNS_DIR / "R5.5_p1_cpu_lu_20t"),
        (2, EXTRA_RUNS / "R5p5_p2_cpu_lu_20t"),
    ]:
        if (lu_dir / "result.npz").exists():
            cs_lu = np.asarray(np.load(lu_dir / "result.npz")["cs"], float)
            cs_gp = np.asarray(np.load(RUNS_DIR / f"R5.5_p{p_idx}_gpu_best" / "result.npz")["cs"], float)
            eps2 = float(np.linalg.norm(cs_gp - cs_lu) / np.linalg.norm(cs_lu))
            omr = float(1.0 - np.corrcoef(cs_gp, cs_lu)[0, 1])
            lu_parity[f"p{p_idx}"] = {"eps2_pct": 100.0 * eps2, "one_minus_r": omr}
            print(f"  [LU parity R=5.5 p={p_idx}] eps2={100*eps2:.4f}%, 1-r={omr:.3e}", flush=True)
            assert eps2 < 0.005, f"LU vs GPU parity mismatch on p={p_idx}: eps2={100*eps2:.3f}%"

    lu_all6_direct = False
    if r55_p2_lu["status"] == "ok" and r55_p2_lu["wall_s"] < 360.0:
        for p_idx in (3, 4, 5):
            run_job(
                f"R5p5_p{p_idx}_cpu_lu_20t", 5.5, p_idx, "inversion", SRC_GPU, "debye_waller",
                lu_env, timeout=900, force=args.force
            )
        lu_all6_direct = all(
            (EXTRA_RUNS / f"R5p5_p{p}_cpu_lu_20t" / "result.npz").exists() for p in (0, 2, 3, 4, 5)
        )

    if lu_all6_direct:
        lu_paths = [
            EXTRA_RUNS / "R5p5_p0_cpu_lu_20t",
            RUNS_DIR / "R5.5_p1_cpu_lu_20t",
            EXTRA_RUNS / "R5p5_p2_cpu_lu_20t",
            EXTRA_RUNS / "R5p5_p3_cpu_lu_20t",
            EXTRA_RUNS / "R5p5_p4_cpu_lu_20t",
            EXTRA_RUNS / "R5p5_p5_cpu_lu_20t",
        ]
        lu_stack = analyze_6layer_stack(lu_paths, "max_dense_lu_R5p5_direct6")
    else:
        lu_paths = [RUNS_DIR / f"R5.5_p{p}_gpu_best" for p in range(6)]
        lu_stack = analyze_6layer_stack(lu_paths, "max_dense_lu_R5p5_verified_p012")
        lu_stack["lu_wall_6layers_est_s"] = (
            r55_p0_lu["wall_s"] + r55_p1_lu["wall_s"] + 4.0 * r55_p2_lu["wall_s"]
        )
    lu_stack["lu_all6_direct"] = lu_all6_direct
    lu_stack["lu_parity_p012"] = lu_parity
    lu_stack["lu_p0_row"] = r55_p0_lu
    lu_stack["lu_p1_row"] = r55_p1_lu
    lu_stack["lu_p2_row"] = r55_p2_lu
    maps_extra["chi2d_max_lu"] = lu_stack.pop("chi2d")
    maps_extra["chi_pts_max_lu"] = lu_stack.pop("chi_sim_pts")
    out_summary["max_dense_lu"] = lu_stack

    print("=== 1B: Spectral Radius Probes on Ag(001) 1,118.70 eV (300 K Debye-Waller) ===", flush=True)
    for r_rho, key_rho in [(5.5, "spectral_R5p5_p1"), (7.0, "spectral_R7p0_p1"), (8.0, "spectral_R8p0_p1"), (9.5, "spectral_R9p5_p1"), (10.5, "spectral_R10p5_p1")]:
        out_summary[key_rho] = run_rho_probe(r_rho, 1, force=args.force)

    print("=== 1C: Series Expansion Probes & Max 6-Layer Stereographic Scan ===", flush=True)
    r55_avgtl_gpu = run_job(
        "R5p5_p1_gpu_avgtl", 5.5, 1, "gmres", SRC_GPU, "averaged_tl", ENV_GPU_BEST,
        timeout=120, force=args.force
    )
    if r55_avgtl_gpu["status"] == "ok":
        cs_dw = np.asarray(np.load(RUNS_DIR / "R5.5_p1_gpu_best" / "result.npz")["cs"], float)
        cs_at = np.asarray(np.load(EXTRA_RUNS / "R5p5_p1_gpu_avgtl" / "result.npz")["cs"], float)
        out_summary["avgtl_vs_dw_R5p5_p1"] = {
            "eps2_pct": 100.0 * float(np.linalg.norm(cs_at - cs_dw) / np.linalg.norm(cs_dw)),
            "pearson_r": float(np.corrcoef(cs_at, cs_dw)[0, 1]),
        }

    se_probes = {}
    env_van = {
        "MSSPEC_EDGEDP": "0", "MSSPEC_EDGEDP_FACT": "0",
        "OMP_NUM_THREADS": "14", "MSSPEC_DEBYE_QD": "1.514536",
    }
    se_probes["vanilla_R5p5_p1_ra3_n3"] = run_job(
        "probe_van_R5p5_p1_ra3_n3", 5.5, 1, "expansion", SRC_SE_FAST, "debye_waller", env_van,
        ra_cutoff=3, scattering_order=3, timeout=60, force=args.force
    )
    se_probes["vanilla_R5p5_p1_ra3_n4"] = run_job(
        "probe_van_R5p5_p1_ra3_n4", 5.5, 1, "expansion", SRC_SE_FAST, "debye_waller", env_van,
        ra_cutoff=3, scattering_order=4, timeout=60, force=args.force
    )

    # Order / cutoff probes for Factorised Edge Recursion (averaged_tl, 300 K) at R=5.5, 8.0, 10.5 A
    env_fact = {
        "MSSPEC_EDGEDP": "1", "MSSPEC_EDGEDP_FACT": "1",
        "MSSPEC_EDGEDP_MAXGB": "12", "OMP_NUM_THREADS": "14",
        "MSSPEC_DEBYE_QD": "1.514536",
    }
    fact_sweep_specs = [
        (5.5, 3, 4), (5.5, 3, 6), (5.5, 3, 8),
        (8.0, 3, 3), (8.0, 3, 4), (8.0, 3, 6),
        (10.5, 3, 3), (10.5, 3, 4), (10.5, 3, 6),
    ]
    gpu_p1_cache = {
        rad_s: np.asarray(np.load(RUNS_DIR / f"R{rad_s:.1f}_p1_gpu_best" / "result.npz")["cs"], float)
        for rad_s in (5.5, 7.0, 8.0, 9.5, 10.5)
    }
    for rad_s, ra_c, n_ord in fact_sweep_specs:
        tag = f"probe_fact_R{rad_s:.1f}_p1_ra{ra_c}_n{n_ord}".replace(".", "p")
        r = run_job(
            tag, rad_s, 1, "expansion", SRC_SE_FAST, "averaged_tl", env_fact,
            ra_cutoff=ra_c, scattering_order=n_ord, timeout=180, force=args.force
        )
        if r["status"] == "ok":
            cs_se = np.asarray(np.load(EXTRA_RUNS / tag / "result.npz")["cs"], float)
            ref_gpu = gpu_p1_cache[rad_s]
            r["eps2_vs_gpu_sameR_dw_pct"] = 100.0 * float(
                np.linalg.norm(cs_se - ref_gpu) / np.linalg.norm(ref_gpu)
            )
            r["pearson_r_vs_gpu_sameR_dw"] = float(np.corrcoef(cs_se, ref_gpu)[0, 1])
            ref_max = gpu_p1_cache[10.5]
            r["eps2_vs_gpu_R10p5_dw_pct"] = 100.0 * float(
                np.linalg.norm(cs_se - ref_max) / np.linalg.norm(ref_max)
            )
            r["pearson_r_vs_gpu_R10p5_dw"] = float(np.corrcoef(cs_se, ref_max)[0, 1])
        se_probes[tag] = r

    # Triple-table Edge DP (debye_waller, 300 K, MSSPEC_DEBYE_QD=1.514536) order convergence on R=9.5 A p=1 + R=10.5 A p=1,5 probes
    env_trip = {
        "MSSPEC_EDGEDP": "1", "MSSPEC_EDGEDP_FACT": "0",
        "MSSPEC_EDGEDP_MAXGB": "16", "OMP_NUM_THREADS": "14",
        "MSSPEC_DEBYE_QD": "1.514536",
    }
    for rad_t, pl_t, ord_t, tout in [
        (5.5, 1, 4, 120), (5.5, 1, 6, 120),
        (7.0, 1, 4, 120), (7.0, 1, 6, 120),
        (8.0, 1, 4, 120), (8.0, 1, 8, 120),
        (9.5, 1, 3, 180), (9.5, 1, 4, 180), (9.5, 1, 6, 180), (9.5, 1, 8, 180), (9.5, 1, 10, 180),
        (10.5, 1, 4, 240), (10.5, 5, 6, 420),
    ]:
        tag = f"probe_trip_R{rad_t:.1f}_p{pl_t}_ra3_n{ord_t}".replace(".", "p")
        r = run_job(
            tag, rad_t, pl_t, "expansion", SRC_SE_FAST, "debye_waller", env_trip,
            ra_cutoff=3, scattering_order=ord_t, timeout=tout, force=args.force
        )
        if r["status"] == "ok":
            cs_se = np.asarray(np.load(EXTRA_RUNS / tag / "result.npz")["cs"], float)
            ref_gpu = np.asarray(np.load(RUNS_DIR / f"R{rad_t:.1f}_p{pl_t}_gpu_best" / "result.npz")["cs"], float)
            r["eps2_vs_gpu_sameR_dw_pct"] = 100.0 * float(
                np.linalg.norm(cs_se - ref_gpu) / np.linalg.norm(ref_gpu)
            )
            r["pearson_r_vs_gpu_sameR_dw"] = float(np.corrcoef(cs_se, ref_gpu)[0, 1])
            print(
                f"    -> [{tag}] fin={np.isfinite(cs_se).all()} vs GPU(DW): "
                f"eps2={r['eps2_vs_gpu_sameR_dw_pct']:.2f}% r={r['pearson_r_vs_gpu_sameR_dw']:.4f}",
                flush=True,
            )
        se_probes[tag] = r

    out_summary["se_probes"] = se_probes

    # Full 6-layer Factorised Edge Recursion at R=8.0 A, RA=3, n=3 (averaged_tl)
    print("=== Running full 6-layer Factorised Edge Recursion: R=8.0 A, RA=3, n=3 (averaged_tl) ===", flush=True)
    f8_paths = []
    ok_f8 = True
    for p_idx in range(6):
        ftag = f"se_fact_R8p0_p{p_idx}_ra3_n3"
        rf = run_job(
            ftag, 8.0, p_idx, "expansion", SRC_SE_FAST, "averaged_tl", env_fact,
            ra_cutoff=3, scattering_order=3, timeout=300, force=args.force
        )
        if rf["status"] != "ok" or not rf["edgedp_on_factorised"]:
            ok_f8 = False
            break
        f8_paths.append(EXTRA_RUNS / ftag)
    if ok_f8:
        se_f8 = analyze_6layer_stack(f8_paths, "se_fact_R8p0_ra3_n3")
        se_f8.update({"radius": 8.0, "ra_cutoff": 3, "scattering_order": 3, "damping": "averaged_tl", "mode": "factorised"})
        print(
            f"  [SE Fact 6-layer R=8.0 RA=3 n=3] R_a={se_f8['R_a']:.4f}, r={se_f8['pearson_r']:.4f}, wall_6L={se_f8['wall_6layers_s']:.1f}s",
            flush=True,
        )
        maps_extra["chi2d_se_fact"] = se_f8.pop("chi2d")
        maps_extra["chi_pts_se_fact"] = se_f8.pop("chi_sim_pts")
        out_summary["max_se_factorised"] = se_f8

    # Full 6-layer Triple-Table Edge DP under exact debye_waller at R=9.5 A, RA=3, n=6 (in-RAM)
    print("=== Running full 6-layer Triple-Table Edge DP: R=9.5 A, RA=3, n=6 (debye_waller) ===", flush=True)
    tr95_paths = []
    ok_tr95 = True
    for p_idx in range(6):
        ttag = f"se_trip_R9p5_p{p_idx}_ra3_n6"
        rt = run_job(
            ttag, 9.5, p_idx, "expansion", SRC_SE_FAST, "debye_waller", env_trip,
            ra_cutoff=3, scattering_order=6, timeout=300, force=args.force
        )
        if rt["status"] != "ok" or not rt["edgedp_on_triple"]:
            ok_tr95 = False
            break
        tr95_paths.append(EXTRA_RUNS / ttag)
    if ok_tr95:
        tr95_stack = analyze_6layer_stack(tr95_paths, "se_trip_R9p5_ra3_n6_dw")
        tr95_stack.update(
            {"radius": 9.5, "ra_cutoff": 3, "scattering_order": 6, "damping": "debye_waller", "mode": "triple_table"}
        )
        print(
            f"  [SE Triple 6-layer R=9.5 RA=3 n=6 DW] R_a={tr95_stack['R_a']:.4f}, "
            f"r={tr95_stack['pearson_r']:.4f}, wall_6L={tr95_stack['wall_6layers_s']:.1f}s, "
            f"rss_max={tr95_stack['rss_max_gib']:.2f}GiB",
            flush=True,
        )
        maps_extra["chi2d_se_trip_dw"] = tr95_stack.pop("chi2d")
        maps_extra["chi_pts_se_trip_dw"] = tr95_stack.pop("chi_sim_pts")
        out_summary["max_se_triple_dw"] = tr95_stack

    # If R=10.5 A p=5 triple-table (streaming) finished < 240s, also run full 6-layer R=10.5 A debye_waller!
    p105 = se_probes.get("probe_trip_R10p5_p5_ra3_n6", {})
    if p105.get("status") == "ok" and p105.get("wall_s", 999.0) < 240.0 and p105.get("edgedp_on_triple"):
        print("=== Running full 6-layer Triple-Table Edge DP (streaming): R=10.5 A, RA=3, n=6 (debye_waller) ===", flush=True)
        tr105_paths = []
        ok_tr105 = True
        for p_idx in range(6):
            ttag = f"se_trip_R10p5_p{p_idx}_ra3_n6"
            rt = run_job(
                ttag, 10.5, p_idx, "expansion", SRC_SE_FAST, "debye_waller", env_trip,
                ra_cutoff=3, scattering_order=6, timeout=480, force=args.force
            )
            if rt["status"] != "ok" or not rt["edgedp_on_triple"]:
                ok_tr105 = False
                break
            tr105_paths.append(EXTRA_RUNS / ttag)
        if ok_tr105:
            tr105_stack = analyze_6layer_stack(tr105_paths, "se_trip_R10p5_ra3_n6_dw")
            tr105_stack.update(
                {"radius": 10.5, "ra_cutoff": 3, "scattering_order": 6, "damping": "debye_waller", "mode": "triple_table_streaming"}
            )
            print(
                f"  [SE Triple 6-layer R=10.5 RA=3 n=6 DW] R_a={tr105_stack['R_a']:.4f}, "
                f"r={tr105_stack['pearson_r']:.4f}, wall_6L={tr105_stack['wall_6layers_s']:.1f}s, "
                f"rss_max={tr105_stack['rss_max_gib']:.2f}GiB",
                flush=True,
            )
            maps_extra["chi2d_se_trip105_dw"] = tr105_stack.pop("chi2d")
            maps_extra["chi_pts_se_trip105_dw"] = tr105_stack.pop("chi_sim_pts")
            out_summary["max_se_triple105_dw"] = tr105_stack

    np.savez(OUT_DIR / "exp_vs_sim_maps_extra.npz", **maps_extra)
    (OUT_DIR / "extra_baselines.json").write_text(json.dumps(out_summary, indent=2) + "\n")
    print(f"=== Saved {OUT_DIR / 'extra_baselines.json'} and exp_vs_sim_maps_extra.npz ===", flush=True)


if __name__ == "__main__":
    main()
