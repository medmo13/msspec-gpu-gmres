#!/usr/bin/env python3
"""Experimental XPD validation benchmark on CEA Saclay Ag(001) Ag 3d5/2 (1,118.70 eV).

Dataset provenance:
  Liang, X., Lubin, C., Mathieu, C., & Barrett, N. (2018),
  "Processing and analysis of X-ray photoelectron diffraction data using IGOR Pro",
  J. Appl. Cryst. 51(3), 935-942, DOI: 10.1107/S1600576718004314.
  Raw files archived in https://github.com/LiangXihui/XPD (Data_Sample_2_Core_Levels.csv).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "msspec_src"
BENCH = ROOT / "benchmarks"
OUT_DIR = ROOT / "results" / "exp_ag001"
RAW_DIR = OUT_DIR / "raw"
RUNS_DIR = OUT_DIR / "runs"
PH_CACHE = ROOT / ".work" / "exp_ag001_phagen_cache"
CALC_WORK = ROOT / ".work" / "exp_ag001_calc"
WORK_TMP = ROOT / ".work" / "tmp"
WORK_MPL = ROOT / ".work" / "mpl"

for d in (OUT_DIR, RAW_DIR, RUNS_DIR, PH_CACHE, CALC_WORK, WORK_TMP, WORK_MPL):
    d.mkdir(parents=True, exist_ok=True)

RAW_BASE_URL = "https://raw.githubusercontent.com/LiangXihui/XPD/master/"
RAW_FILES = ["Data_Sample_2_Core_Levels.csv", "Dispersion_Factors_Argus.txt"]

ENV_GPU_BEST = {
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

WORKER_CODE = r"""
import json, math, os, resource, sys, time
import numpy as np

soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))

from ase.build import bulk

cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg["src"])
sys.path.insert(0, cfg["bench"])
from msspec.calculator import MSSPEC
from phagen_cache import wrap_calc_phagen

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
    surface = levels[int(np.argmin(np.abs(levels)))]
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
if alg == "gmres":
    calc = MSSPEC(spectroscopy="PED", algorithm="gmres", folder=cfg["folder"], txt=None)
    calc.calculation_parameters.set_parameter("linear_solver_tolerance", float(cfg["tol"]))
    calc.calculation_parameters.set_parameter("linear_solver_max_iterations", int(cfg["cap"]))
    calc.calculation_parameters.set_parameter("linear_solver_restart", int(cfg["restart"]))
    if int(cfg.get("threads", 0)) > 0:
        calc.calculation_parameters.set_parameter("linear_solver_threads", int(cfg["threads"]))
else:
    calc = MSSPEC(spectroscopy="PED", algorithm="inversion", folder=cfg["folder"], txt=None)

calc.source_parameters.set_parameter("energy", 1486.6)
calc.calculation_parameters.set_parameter("vibrational_damping", "debye_waller")
calc.calculation_parameters.set_parameter("use_debye_model", True)
calc.calculation_parameters.set_parameter("temperature", 300.0)
calc.calculation_parameters.set_parameter("debye_temperature", 225.0)
calc.set_atoms(cl)

ph_calls, ph_hits = [], []
if cfg.get("phagen_cache", True):
    wrap_calc_phagen(calc, cfg["phagen_cache_dir"], phagen_calls_list=ph_calls, hit_flags_list=ph_hits)
else:
    orig_ph = calc.run_phagen
    def timed_ph():
        t0 = time.perf_counter()
        res = orig_ph()
        ph_calls.append(time.perf_counter() - t0)
        ph_hits.append(0)
        return res
    calc.run_phagen = timed_ph

spec_calls = []
orig_sp = calc.run_spec
def timed_sp(malloc={}):
    t0 = time.perf_counter()
    res = orig_sp(malloc=malloc)
    spec_calls.append((time.perf_counter() - t0, float(calc.resources.get("spec_time", 0.0))))
    return res
calc.run_spec = timed_sp

malloc = {"NPH_M": 400000, "NDIM_M": 1200000}
theta_grid = np.linspace(0.0, 72.0, 37)
phi_grid = np.linspace(0.0, 360.0, 181)

tw0 = time.perf_counter()
save_dict = {
    "natoms": len(cl),
    "radius": float(cfg["radius"]),
    "plane": int(cfg["plane"]),
    "emitter_depth_a": emitter_depth,
}
try:
    data = calc.get_theta_phi_scan(
        level="3d",
        theta=theta_grid,
        phi=phi_grid,
        kinetic_energy=1118.70,
        malloc=malloc,
    )
    wall_s = time.perf_counter() - tw0
    ds = data.get_last_dset()
    nlmax = int(calc.phagenio.nlmax)
    ph_s = float(sum(ph_calls))
    ph_hit = int(ph_hits[0]) if ph_hits else 0
    sp_s = float(sum(x[0] for x in spec_calls))
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    save_dict["theta"] = np.asarray(ds.theta, float)
    save_dict["phi"] = np.asarray(ds.phi, float)
    save_dict["cs"] = np.asarray(ds.cross_section, float)
    save_dict["nlmax"] = nlmax
    print(
        f"PY_DONE natoms={len(cl)} depth_a={emitter_depth:.4f} nlmax={nlmax} "
        f"wall_s={wall_s:.6f} phagen_s={ph_s:.6f} phagen_hit={ph_hit} "
        f"spec_s={sp_s:.6f} rss_mib={rss_mib:.3f}",
        flush=True,
    )
finally:
    np.savez(cfg["out_npz"], **save_dict)
    calc.shutdown()
"""


def shirley_net_area(y: np.ndarray, n_edge: int = 10, max_iter: int = 50, tol: float = 1e-5) -> tuple[float, bool]:
    """Subtract iterative Shirley background across 128 channels (high-BG left, low-BG right)."""
    n = len(y)
    y_l = float(np.mean(y[:n_edge]))
    y_r = float(np.mean(y[-n_edge:]))
    bg_lin = np.linspace(y_l, y_r, n)
    if y_l <= y_r:
        area_lin = float(np.sum(np.maximum(y - bg_lin, 0.0)))
        return area_lin, False

    bg = bg_lin.copy()
    converged = False
    for _ in range(max_iter):
        diff = np.maximum(y - bg, 0.0)
        tot = float(np.sum(diff))
        if tot <= 1e-12:
            break
        # Cumulative sum from channel i to n-1 gives step rising toward lower-KE left side
        right_cum = np.cumsum(diff[::-1])[::-1]
        bg_new = y_r + (y_l - y_r) * (right_cum / tot)
        if float(np.max(np.abs(bg_new - bg))) <= tol * max(1.0, abs(y_l - y_r)):
            bg = bg_new
            converged = True
            break
        bg = bg_new
    if not converged:
        area_lin = float(np.sum(np.maximum(y - bg_lin, 0.0)))
        return area_lin, False
    net = float(np.sum(np.maximum(y - bg, 0.0)))
    return net, True


def stage_extract() -> None:
    """Download CEA Saclay XPD CSV, verify SHA-256 hashes, and extract Shirley Ag 3d5/2 anisotropy."""
    manifest = {
        "citation": (
            "Liang, X., Lubin, C., Mathieu, C., & Barrett, N. (2018). "
            "Processing and analysis of X-ray photoelectron diffraction data using IGOR Pro. "
            "J. Appl. Cryst. 51(3), 935-942. DOI: 10.1107/S1600576718004314"
        ),
        "source_url": RAW_BASE_URL,
        "files": {},
    }
    for fn in RAW_FILES:
        dst = RAW_DIR / fn
        if not dst.exists():
            req = urllib.request.Request(RAW_BASE_URL + fn, headers={"User-Agent": "Mozilla/5.0"})
            dst.write_bytes(urllib.request.urlopen(req, timeout=20).read())
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        manifest["files"][fn] = {"bytes": dst.stat().st_size, "sha256": sha}
    (RAW_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))

    csv_path = RAW_DIR / "Data_Sample_2_Core_Levels.csv"
    rows = list(csv.reader(csv_path.open()))
    th_list, ph_list, area_list, area_lin_list, det_sum_list, conv_list = [], [], [], [], [], []
    seen = {}
    dups = []
    for r in rows[2:]:
        if len(r) < 134 or r[0].strip() != "Ag3d5/2":
            continue
        th = float(r[3])
        ph = float(r[4])
        det_sum = float(r[5])
        ch = np.array([float(x) for x in r[6:134]], dtype=float)
        area_sh, ok = shirley_net_area(ch)
        y_l = float(np.mean(ch[:10]))
        y_r = float(np.mean(ch[-10:]))
        area_lin = float(np.sum(np.maximum(ch - np.linspace(y_l, y_r, len(ch)), 0.0)))
        key = (round(th, 4), round(ph, 4))
        if key in seen:
            dups.append((key, seen[key], area_sh))
        else:
            seen[key] = area_sh
        th_list.append(th)
        ph_list.append(ph)
        area_list.append(area_sh)
        area_lin_list.append(area_lin)
        det_sum_list.append(det_sum)
        conv_list.append(int(ok))

    th_arr = np.asarray(th_list, float)
    ph_arr = np.asarray(ph_list, float)
    i_exp = np.asarray(area_list, float)
    i_lin = np.asarray(area_lin_list, float)
    conv_arr = np.asarray(conv_list, int)

    chi_exp = np.zeros_like(i_exp)
    chi_lin = np.zeros_like(i_lin)
    ring_stats = {}
    for th_val in sorted(set(th_arr)):
        mask = th_arr == th_val
        mu = float(np.mean(i_exp[mask]))
        mu_l = float(np.mean(i_lin[mask]))
        chi_exp[mask] = (i_exp[mask] - mu) / max(mu, 1e-12)
        chi_lin[mask] = (i_lin[mask] - mu_l) / max(mu_l, 1e-12)
        ring_stats[float(th_val)] = {"count": int(np.sum(mask)), "mean_i": mu}

    out_npz = OUT_DIR / "exp_ag001_processed.npz"
    np.savez(
        out_npz,
        theta=th_arr,
        phi=ph_arr,
        i_exp=i_exp,
        i_lin=i_lin,
        det_sum=np.asarray(det_sum_list, float),
        chi_exp=chi_exp,
        chi_lin=chi_lin,
        shirley_converged=conv_arr,
    )
    print(f"Extracted {len(th_arr)} Ag3d5/2 spectra (Shirley converged: {int(conv_arr.sum())}/{len(conv_arr)})")
    print(f"Duplicate (theta, phi) entries: {dups}")
    print(f"Anisotropy correlation Shirley vs Linear (theta in [6,68]): {np.corrcoef(chi_exp[(th_arr>=6)&(th_arr<=68)], chi_lin[(th_arr>=6)&(th_arr<=68)])[0,1]:.6f}")
    print(f"Saved {out_npz}")


def parse_kv(line: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in re.finditer(r"([A-Za-z0-9_]+)=([^\s]+)", line)}


def sample_gpu_mib() -> float:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return 0.0


def run_layer_job(
    radius: float,
    plane: int,
    method: str,
    alg: str,
    env_extra: dict[str, str],
    threads: int = 0,
    tol: float = 1e-3,
    cap: int = 60,
    restart: int = 6,
    phagen_cache: bool = True,
    timeout: int = 600,
    force: bool = False,
) -> dict:
    """Execute one Ag(001) plane run cleanly in an isolated subprocess and cache results."""
    tag = f"R{radius:.1f}_p{plane}_{method}"
    rdir = RUNS_DIR / tag
    rdir.mkdir(parents=True, exist_ok=True)
    row_path = rdir / "row.json"
    npz_path = rdir / "result.npz"
    log_path = rdir / "run.log"
    if row_path.exists() and npz_path.exists() and not force:
        old = json.loads(row_path.read_text())
        if old.get("status") == "ok":
            return old

    folder = CALC_WORK / tag
    shutil.rmtree(folder, ignore_errors=True)
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("MSSPEC_"):
            del env[k]
    env["TMPDIR"] = str(WORK_TMP)
    env["MPLCONFIGDIR"] = str(WORK_MPL)
    env.update(env_extra)

    cfg = {
        "src": str(SRC),
        "bench": str(BENCH),
        "radius": float(radius),
        "plane": int(plane),
        "alg": alg,
        "folder": str(folder),
        "out_npz": str(npz_path),
        "phagen_cache": bool(phagen_cache),
        "phagen_cache_dir": str(PH_CACHE),
        "tol": float(tol),
        "cap": int(cap),
        "restart": int(restart),
        "threads": int(threads),
    }

    gpu0 = sample_gpu_mib()
    t0 = time.perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(
            [sys.executable, "-c", WORKER_CODE, json.dumps(cfg)],
            env=env, capture_output=True, text=True, timeout=timeout,
        )
        rc = proc.returncode
        txt = proc.stdout + "\n" + proc.stderr
    except subprocess.TimeoutExpired as ex:
        timed_out = True
        rc = -9
        ob = ex.stdout.decode(errors="replace") if isinstance(ex.stdout, bytes) else (ex.stdout or "")
        eb = ex.stderr.decode(errors="replace") if isinstance(ex.stderr, bytes) else (ex.stderr or "")
        txt = ob + "\n" + eb
    wall_total = time.perf_counter() - t0
    gpu1 = sample_gpu_mib()
    shutil.rmtree(folder, ignore_errors=True)
    log_path.write_text(txt)

    py_done = {}
    for l in txt.splitlines():
        if l.startswith("PY_DONE "):
            py_done = {k: float(v) for k, v in parse_kv(l).items()}
    gm_lines = [parse_kv(l) for l in txt.splitlines() if "GPU_GMRES " in l]
    gp_lines = [parse_kv(l) for l in txt.splitlines() if "GPU_POST " in l]
    ms_timings = []
    for l in txt.splitlines():
        if "MSSPEC_TIMING" in l and "=" in l:
            parts = l.split("=", 1)[1].strip().split()
            if len(parts) >= 5:
                ms_timings.append({"tree_s": float(parts[1]), "ms_solve_s": float(parts[2]), "n": int(float(parts[3]))})
    rhs_iters = []
    for l in txt.splitlines():
        if "TREE_GMRES iterations,rhs=" in l and "=" in l:
            parts = l.split("=", 1)[1].strip().split()
            if len(parts) >= 2:
                rhs_iters.append(int(float(parts[0])))
    status_lines = [l for l in txt.splitlines() if "MSSPEC_SOLVER_STATUS" in l]
    status = "timeout" if timed_out else ("ok" if rc == 0 and npz_path.exists() and py_done else f"err_{rc}")
    if any("none_available" in s for s in status_lines):
        status = "none_available"

    na = int(py_done.get("natoms", 0))
    nlmax = int(py_done.get("nlmax", 0))
    q_max = (nlmax + 1) ** 2 if nlmax > 0 else 0
    n_dim = int(gm_lines[-1]["n"]) if gm_lines else (ms_timings[-1]["n"] if ms_timings else na * q_max)
    dense_gib = (16.0 * (n_dim ** 2)) / (1024.0 ** 3) if n_dim > 0 else 0.0

    row = {
        "radius": float(radius),
        "plane": int(plane),
        "method": method,
        "alg": alg,
        "threads": int(threads),
        "status": status,
        "na": na,
        "depth_a": float(py_done.get("depth_a", 0.0)),
        "nlmax": nlmax,
        "n": n_dim,
        "dense_gib": round(dense_gib, 3),
        "iters": int(gm_lines[-1].get("iters_max", gm_lines[-1].get("iters", 0))) if gm_lines else (
            max(rhs_iters) if rhs_iters else 0
        ),
        "gpu_setup_s": float(gm_lines[-1].get("setup_s", 0.0)) if gm_lines else 0.0,
        "gsolve_s": float(gm_lines[-1].get("solve_s", 0.0)) if gm_lines else (
            float(ms_timings[-1]["ms_solve_s"]) if ms_timings else float(py_done.get("spec_s", 0.0))
        ),
        "post_gpu_s": float(gp_lines[-1].get("post_gpu_s", gp_lines[-1].get("post_s", 0.0))) if gp_lines else 0.0,
        "spec_s": float(py_done.get("spec_s", 0.0)),
        "phagen_s": float(py_done.get("phagen_s", 0.0)),
        "phagen_hit": int(py_done.get("phagen_hit", 0)),
        "wall_s": float(py_done.get("wall_s", wall_total)),
        "vram_mb": float(gm_lines[-1].get("vram_mb", 0.0)) if gm_lines else round(max(0.0, gpu1 - gpu0), 1),
        "peak_rss_mib": float(py_done.get("rss_mib", 0.0)),
        "pairs_kept": int(gm_lines[-1].get("pairs_kept", 0)) if gm_lines else 0,
        "pairs_tot": int(gm_lines[-1].get("pairs_tot", 0)) if gm_lines else 0,
        "mean_leff": float(gm_lines[-1].get("mean_leff", 0.0)) if gm_lines else 0.0,
    }
    row_path.write_text(json.dumps(row, indent=2))
    print(
        f"[{tag:20s}] st={status} na={na:3d} nlmax={nlmax:2d} N={n_dim:7d} "
        f"dense={dense_gib:6.2f}GiB it={row['iters']:2d} solve={row['gsolve_s']:7.3f}s "
        f"post_g={row['post_gpu_s']:5.3f}s vram={row['vram_mb']:6.1f}MiB wall={row['wall_s']:6.2f}s",
        flush=True,
    )
    return row


def stage_smoke(force: bool = False) -> None:
    """Step 2 smoke test on R = 5.5 A, planes p = 0, 1, 2 to verify nlmax, VRAM, and depth decay."""
    means = []
    for p in (0, 1, 2):
        r = run_layer_job(5.5, p, "gpu_best", "gmres", ENV_GPU_BEST, force=force)
        if r["status"] != "ok":
            raise RuntimeError(f"Smoke run failed on R=5.5 p={p}: {r}")
        d = np.load(RUNS_DIR / f"R5.5_p{p}_gpu_best" / "result.npz")
        th = d["theta"]
        cs = d["cs"]
        if cs.ndim == 2:
            m20 = float(np.mean(cs[th <= 20.0, :]))
        else:
            m20 = float(np.mean(cs[th <= 20.0]))
        means.append((p, r["depth_a"], m20))
        print(f"  Smoke plane p={p} depth={r['depth_a']:.4f} A -> <sigma(theta<=20)> = {m20:.6e}", flush=True)
    if means[1][2] < means[0][2] and means[2][2] < means[1][2]:
        print("Attenuation check: MsSpec ALREADY attenuates subsurface emitters with depth (p=0 > p=1 > p=2).")
    else:
        print("Attenuation check: NOT monotonically attenuated by plane index — inspect ratios:", means)


def cpu_baseline_env(threads: int, alg: str) -> dict[str, str]:
    if alg == "inversion":
        return {"OPENBLAS_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "OMP_NUM_THREADS": "1"}
    return {
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": str(threads),
        "MSSPEC_TREE_ACTION_THREADS": str(threads),
        "MSSPEC_GPU_GMRES": "0",
        "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
    }


def stage_run(force: bool = False) -> None:
    """Step 3 full cluster ladder (R=5.5, 7.0, 8.0, and probed >=9.5 A across p=0..5) + CPU/LU baseline."""
    # R=5.5 A, p=0..5 + CPU/LU baselines on p=1 (with p=0 fallback if p=1 dense LU exceeds limits)
    for p in range(6):
        run_layer_job(5.5, p, "gpu_best", "gmres", ENV_GPU_BEST, force=force)
    lu_r = run_layer_job(
        5.5, 1, "cpu_lu_20t", "inversion", cpu_baseline_env(20, "inversion"),
        threads=20, phagen_cache=True, timeout=900, force=force,
    )
    if lu_r["status"] != "ok":
        run_layer_job(
            5.5, 0, "cpu_lu_20t", "inversion", cpu_baseline_env(20, "inversion"),
            threads=20, phagen_cache=True, timeout=900, force=force,
        )
    run_layer_job(
        5.5, 1, "cpu_gmres_8t", "gmres", cpu_baseline_env(8, "gmres"),
        threads=8, phagen_cache=True, timeout=900, force=force,
    )
    run_layer_job(
        5.5, 1, "cpu_gmres_14t", "gmres", cpu_baseline_env(14, "gmres"),
        threads=14, phagen_cache=True, timeout=900, force=force,
    )

    # R=7.0 A & R=8.0 A, p=0..5
    for rad in (7.0, 8.0):
        r_chk = run_layer_job(rad, 5, "gpu_best", "gmres", ENV_GPU_BEST, force=force)
        if r_chk["status"] != "ok" or r_chk["vram_mb"] >= 3400.0:
            print(f"Stopping ladder before completing R={rad} A (p=5 status={r_chk['status']}, vram={r_chk['vram_mb']})")
            return
        for p in range(5):
            run_layer_job(rad, p, "gpu_best", "gmres", ENV_GPU_BEST, force=force)

    # Probe deepest plane p=5 at R=9.5 A and R=10.5 A for < 3400 MiB VRAM safety
    for rad in (9.5, 10.5):
        r_p5 = run_layer_job(rad, 5, "gpu_best", "gmres", ENV_GPU_BEST, force=force)
        if r_p5["status"] != "ok" or r_p5["vram_mb"] >= 3400.0:
            print(f"Skipping remaining planes at R={rad} A (p=5 status={r_p5['status']}, vram={r_p5['vram_mb']} MiB)")
            break
        for p in range(5):
            r_cur = run_layer_job(rad, p, "gpu_best", "gmres", ENV_GPU_BEST, force=force)
            if r_cur["status"] != "ok":
                raise RuntimeError(f"Unexpected failure at R={rad} A p={p}: {r_cur}")


def smooth_polar_phi(cs_2d: np.ndarray, dtheta_deg: float, dphi_deg: float, sigma_deg: float) -> np.ndarray:
    """Apply angular Gaussian smoothing respecting azimuthal periodicity."""
    if sigma_deg <= 0.0:
        return cs_2d.copy()
    sig_th = sigma_deg / dtheta_deg
    sig_ph = sigma_deg / dphi_deg
    return gaussian_filter(cs_2d, sigma=(sig_th, sig_ph), mode=("reflect", "wrap"))


def eval_anisotropy_2d(th_grid: np.ndarray, ph_grid: np.ndarray, cs_2d: np.ndarray) -> np.ndarray:
    """Compute polar-ring anisotropy chi_sim(theta, phi) with proper 2pi trapezoid ring mean."""
    mean_ring = np.trapezoid(cs_2d[:, :-1], ph_grid[:-1], axis=1) / 360.0
    return (cs_2d - mean_ring[:, None]) / np.maximum(mean_ring[:, None], 1e-12)


def fit_azimuth_offset(
    th_grid: np.ndarray,
    ph_grid: np.ndarray,
    chi_2d: np.ndarray,
    th_exp: np.ndarray,
    ph_exp: np.ndarray,
    chi_exp: np.ndarray,
    mask_fit: np.ndarray,
) -> tuple[float, float, float, np.ndarray]:
    """Fit single rigid azimuthal offset phi_0 in [0, 90) deg minimizing R_a."""
    # Ensure exact periodicity phi=360 matches phi=0
    chi_p = chi_2d.copy()
    chi_p[:, -1] = chi_p[:, 0]
    interp = RegularGridInterpolator((th_grid, ph_grid), chi_p, method="cubic", bounds_error=False, fill_value=np.nan)
    th_m = th_exp[mask_fit]
    ph_m = ph_exp[mask_fit]
    ye = chi_exp[mask_fit]

    def score(phi0: float):
        pts = np.column_stack([th_m, (ph_m - phi0) % 360.0])
        ys = interp(pts)
        ra = float(np.sum((ys - ye) ** 2) / np.sum(ys ** 2 + ye ** 2))
        rc = float(np.corrcoef(ys, ye)[0, 1])
        return ra, rc

    coarse_phis = np.linspace(0.0, 90.0, 180, endpoint=False)
    best_phi0 = float(min(coarse_phis, key=lambda p0: score(p0)[0]))
    fine_phis = np.linspace(best_phi0 - 1.0, best_phi0 + 1.0, 41)
    best_phi0 = float(min(fine_phis, key=lambda p0: score(p0)[0])) % 90.0
    ra_best, rc_best = score(best_phi0)
    ys_all = interp(np.column_stack([th_exp, (ph_exp - best_phi0) % 360.0]))
    return best_phi0, ra_best, rc_best, ys_all


def resample_osterwalder_to_grid(
    th_pts: np.ndarray, ph_pts: np.ndarray, cs_pts: np.ndarray, n_phi: int = 361
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate MsSpec Osterwalder rings onto a regular (n_theta, n_phi) grid."""
    th_u = np.sort(np.unique(np.round(th_pts, 6)))
    ph_u = np.linspace(0.0, 360.0, n_phi)
    cs_2d = np.zeros((len(th_u), n_phi), dtype=float)
    for i, tv in enumerate(th_u):
        mask = np.abs(th_pts - tv) < 1e-4
        ph_r = ph_pts[mask]
        cs_r = cs_pts[mask]
        order = np.argsort(ph_r)
        ph_r = ph_r[order]
        cs_r = cs_r[order]
        if len(ph_r) == 1:
            cs_2d[i, :] = float(cs_r[0])
            continue
        # Ensure periodic [0, 360] closure for CubicSpline(bc_type='periodic')
        if ph_r[0] > 1e-6:
            ph_r = np.concatenate([[0.0], ph_r])
            cs_r = np.concatenate([[cs_r[-1]], cs_r])
        if abs(ph_r[-1] - 360.0) > 1e-6:
            ph_r = np.concatenate([ph_r, [360.0]])
            cs_r = np.concatenate([cs_r, [cs_r[0]]])
        else:
            cs_r[-1] = cs_r[0]
        # Deduplicate strictly monotonic knots
        keep_idx = np.concatenate([[True], np.diff(ph_r) > 1e-7])
        ph_r = ph_r[keep_idx]
        cs_r = cs_r[keep_idx]
        cs_r[-1] = cs_r[0]
        spl = CubicSpline(ph_r, cs_r, bc_type="periodic")
        cs_2d[i, :] = spl(ph_u)
        cs_2d[i, -1] = cs_2d[i, 0]
    return th_u, ph_u, cs_2d


def stack_to_fine_aa(run_dirs: list[Path], th_fine: np.ndarray, sigma_aa: float = 0.55) -> tuple[np.ndarray, np.ndarray]:
    """Sum 6-plane Osterwalder scans, CubicSpline-resample onto fine 1.0x1.0 deg grid, and apply sigma_aa anti-aliasing."""
    tot_cs = None
    th_g = ph_g = None
    for rdir in run_dirs:
        d = np.load(rdir / "result.npz")
        th_g, ph_g, cs_2d = resample_osterwalder_to_grid(
            np.asarray(d["theta"], float), np.asarray(d["phi"], float), np.asarray(d["cs"], float), n_phi=361
        )
        tot_cs = cs_2d if tot_cs is None else (tot_cs + cs_2d)
    cs_fine = CubicSpline(th_g, tot_cs, axis=0)(th_fine)
    cs_aa = smooth_polar_phi(cs_fine, 1.0, 1.0, sigma_aa)
    return ph_g, eval_anisotropy_2d(th_fine, ph_g, cs_aa)


def build_exp_c4_fine_aa(
    th_e: np.ndarray, ph_e: np.ndarray, chi_e: np.ndarray, phi0: float, th_fine: np.ndarray, sigma_aa: float = 0.55
) -> np.ndarray:
    """Fold CEA Saclay Ag(001) measured sector by C4 symmetry and CubicSpline-resample onto 1.0x1.0 deg grid."""
    th_u = np.sort(np.unique(th_e))
    ph_c = (ph_e - phi0) % 360.0
    th_all = np.concatenate([th_e] * 4)
    ang_all = np.concatenate([(ph_c + sh) % 360.0 for sh in (0.0, 90.0, 180.0, 270.0)])
    val_all = np.concatenate([chi_e] * 4)
    chi_u = np.zeros((len(th_u), 361), dtype=float)
    for i, tv in enumerate(th_u):
        m = np.abs(th_all - tv) < 0.1
        bins = np.round(ang_all[m]).astype(int) % 360
        sums = np.bincount(bins, weights=val_all[m], minlength=360)
        cnts = np.bincount(bins, minlength=360)
        v = cnts > 0
        vals = np.interp(np.arange(360), np.where(v)[0], sums[v] / cnts[v], period=360)
        chi_u[i, :360] = vals
        chi_u[i, 360] = vals[0]
    chi_fine = CubicSpline(th_u, chi_u, axis=0)(th_fine)
    return smooth_polar_phi(chi_fine, 1.0, 1.0, sigma_aa)


def stage_analyze() -> None:
    """Step 3 quantitative experimental R_a / r analysis across cluster ladder + baseline parity."""
    exp_d = np.load(OUT_DIR / "exp_ag001_processed.npz")
    th_exp = exp_d["theta"]
    ph_exp = exp_d["phi"]
    chi_exp = exp_d["chi_exp"]
    mask_fit = (th_exp >= 6.0) & (th_exp <= 68.0)

    # Identify all completed radii having all 6 planes p=0..5
    completed_radii = []
    for rad in sorted({float(p.name.split("_")[0][1:]) for p in RUNS_DIR.glob("R*_p*_gpu_best")}):
        ok_all = all(
            (RUNS_DIR / f"R{rad:.1f}_p{p}_gpu_best" / "row.json").exists()
            and json.loads((RUNS_DIR / f"R{rad:.1f}_p{p}_gpu_best" / "row.json").read_text()).get("status") == "ok"
            for p in range(6)
        )
        if ok_all:
            completed_radii.append(rad)
    assert completed_radii, "No complete 6-layer radii found; run --stage run first."
    print("Completed 6-layer radii:", completed_radii)

    # Load 2D cross sections summed across p=0..5 per radius
    grids = {}
    rows_per_r = {}
    for rad in completed_radii:
        r_list = []
        tot_cs = None
        for p in range(6):
            rdir = RUNS_DIR / f"R{rad:.1f}_p{p}_gpu_best"
            row = json.loads((rdir / "row.json").read_text())
            r_list.append(row)
            d = np.load(rdir / "result.npz")
            th_g, ph_g, cs_2d = resample_osterwalder_to_grid(
                np.asarray(d["theta"], float), np.asarray(d["phi"], float), np.asarray(d["cs"], float)
            )
            tot_cs = cs_2d if tot_cs is None else (tot_cs + cs_2d)
        grids[rad] = (th_g, ph_g, tot_cs)
        rows_per_r[rad] = r_list

    # Tune Gaussian angular smoothing uniformly on the largest cluster inside [1.0, 2.5] deg
    r_max = max(completed_radii)
    th_g, ph_g, cs_max = grids[r_max]
    dth = float(th_g[1] - th_g[0])
    dph = float(ph_g[1] - ph_g[0])
    best_sig, best_phi0_tmp, best_ra_tmp = 1.5, 0.0, 999.0
    for sig in (1.0, 1.5, 2.0, 2.5):
        sm = smooth_polar_phi(cs_max, dth, dph, sig)
        chi2d = eval_anisotropy_2d(th_g, ph_g, sm)
        phi0, ra, rc, _ = fit_azimuth_offset(th_g, ph_g, chi2d, th_exp, ph_exp, chi_exp, mask_fit)
        print(f"Largest-cluster (R={r_max} A) sigma_ang={sig:.1f} deg -> phi0={phi0:.2f} deg, R_a={ra:.4f}, r={rc:.4f}")
        if ra < best_ra_tmp:
            best_sig, best_phi0_tmp, best_ra_tmp = sig, phi0, ra
    print(f"Selected uniform sigma_ang = {best_sig:.1f} deg across all cluster sizes.")

    # Evaluate every radius under the identical smoothing and report summary
    th_fine = np.linspace(0.0, 72.0, 73)
    ph_fine = np.linspace(0.0, 360.0, 361)
    summary_rows = []
    maps_save = {
        "th_exp": th_exp, "ph_exp": ph_exp, "chi_exp": chi_exp, "mask_fit": mask_fit,
        "sigma_ang_deg": best_sig, "th_grid": th_g, "ph_grid": ph_g,
        "th_fine": th_fine, "ph_fine": ph_fine,
    }
    for rad in completed_radii:
        tg, pg, tot_cs = grids[rad]
        sm = smooth_polar_phi(tot_cs, float(tg[1] - tg[0]), float(pg[1] - pg[0]), best_sig)
        chi2d = eval_anisotropy_2d(tg, pg, sm)
        phi0, ra, rc, chi_sim_pts = fit_azimuth_offset(tg, pg, chi2d, th_exp, ph_exp, chi_exp, mask_fit)
        r_p1 = rows_per_r[rad][1]
        r_p0 = rows_per_r[rad][0]
        n_max = max(r["n"] for r in rows_per_r[rad])
        dense_max = max(r["dense_gib"] for r in rows_per_r[rad])
        vram_max = max(r["vram_mb"] for r in rows_per_r[rad]) / 1024.0
        solve_mean = float(np.mean([r["gsolve_s"] for r in rows_per_r[rad]]))
        wall_sum = float(np.sum([r["wall_s"] for r in rows_per_r[rad]]))
        srow = {
            "radius_a": rad,
            "na_p0": r_p0["na"],
            "na_p1": r_p1["na"],
            "nlmax": r_p1["nlmax"],
            "n_p1": r_p1["n"],
            "n_max": n_max,
            "dense_p1_gib": r_p1["dense_gib"],
            "dense_max_gib": dense_max,
            "vram_max_gib": round(vram_max, 3),
            "gpu_solve_p1_s": round(r_p1["gsolve_s"], 4),
            "gpu_solve_mean_s": round(solve_mean, 4),
            "gpu_wall_6layers_s": round(wall_sum, 3),
            "phi0_deg": round(phi0, 2),
            "sigma_ang_deg": best_sig,
            "R_a": round(ra, 4),
            "pearson_r": round(rc, 4),
        }
        summary_rows.append(srow)
        tag_r = f"R{rad:.1f}".replace(".", "p")
        maps_save[f"chi2d_{tag_r}"] = chi2d
        maps_save[f"chi_sim_pts_{tag_r}"] = chi_sim_pts
        maps_save[f"phi0_{tag_r}"] = phi0
        _, maps_save[f"chi2d_{tag_r}_fine_aa"] = stack_to_fine_aa(
            [RUNS_DIR / f"R{rad:.1f}_p{p}_gpu_best" for p in range(6)], th_fine, sigma_aa=0.55
        )

    phi0_ref = float(maps_save.get("phi0_R10p5", best_phi0_tmp))
    maps_save["chi2d_exp_fine_aa"] = build_exp_c4_fine_aa(th_exp, ph_exp, chi_exp, phi0_ref, th_fine, sigma_aa=0.55)
    lu55_dirs = [RUNS_DIR / f"R5.5_p{p}_gpu_best" for p in range(6)]
    if all((d / "result.npz").exists() for d in lu55_dirs):
        _, maps_save["chi2d_lu_R5p5_fine_aa"] = stack_to_fine_aa(lu55_dirs, th_fine, sigma_aa=0.55)
    extra_runs = OUT_DIR / "runs_extra"
    se95_dirs = [extra_runs / f"se_trip_R9p5_p{p}_ra3_n6" for p in range(6)]
    if all((d / "result.npz").exists() for d in se95_dirs):
        _, maps_save["chi2d_se_R9p5_fine_aa"] = stack_to_fine_aa(se95_dirs, th_fine, sigma_aa=0.55)

    # Baseline parity check on R=5.5 (prefer p=1, fallback to p=0 if dense LU omitted on p=1)
    base_cmp = {}
    p_lu = 1 if (
        (RUNS_DIR / "R5.5_p1_cpu_lu_20t" / "row.json").exists()
        and json.loads((RUNS_DIR / "R5.5_p1_cpu_lu_20t" / "row.json").read_text()).get("status") == "ok"
    ) else 0
    gpu_p1_npz = np.load(RUNS_DIR / "R5.5_p1_gpu_best" / "result.npz")
    gpu_lu_npz = np.load(RUNS_DIR / f"R5.5_p{p_lu}_gpu_best" / "result.npz")
    lu_row = json.loads((RUNS_DIR / f"R5.5_p{p_lu}_cpu_lu_20t" / "row.json").read_text())
    lu_npz = np.load(RUNS_DIR / f"R5.5_p{p_lu}_cpu_lu_20t" / "result.npz")
    c8_row = json.loads((RUNS_DIR / "R5.5_p1_cpu_gmres_8t" / "row.json").read_text())
    c14_row = json.loads((RUNS_DIR / "R5.5_p1_cpu_gmres_14t" / "row.json").read_text())
    gp_p1_row = json.loads((RUNS_DIR / "R5.5_p1_gpu_best" / "row.json").read_text())
    gp_lu_row = json.loads((RUNS_DIR / f"R5.5_p{p_lu}_gpu_best" / "row.json").read_text())
    cs_g = np.asarray(gpu_lu_npz["cs"], float)
    cs_l = np.asarray(lu_npz["cs"], float)
    eps2_lu = float(np.linalg.norm(cs_g - cs_l) / np.linalg.norm(cs_l))
    r_lu = float(np.corrcoef(cs_g, cs_l)[0, 1])
    cpu_times = [r["gsolve_s"] for r in (c8_row, c14_row) if r.get("status") == "ok" and r["gsolve_s"] > 0]
    cpu_best_s = min(cpu_times) if cpu_times else 0.0
    base_cmp = {
        "lu_plane": p_lu,
        "n_dim_lu_plane": gp_lu_row["n"],
        "dense_gib_lu_plane": gp_lu_row["dense_gib"],
        "gpu_solve_lu_plane_s": gp_lu_row["gsolve_s"],
        "cpu_lu_20t_solve_s": lu_row["gsolve_s"],
        "cpu_lu_20t_wall_s": lu_row["wall_s"],
        "speedup_vs_lu": round(lu_row["gsolve_s"] / gp_lu_row["gsolve_s"], 2) if lu_row["gsolve_s"] > 0 else 0.0,
        "eps2_gpu_vs_lu_pct": round(100.0 * eps2_lu, 4),
        "one_minus_r_gpu_vs_lu": float(1.0 - r_lu),
        "n_dim_p1": gp_p1_row["n"],
        "nlmax": gp_p1_row["nlmax"],
        "dense_gib_p1": gp_p1_row["dense_gib"],
        "gpu_vram_gib_p1": round(gp_p1_row["vram_mb"] / 1024.0, 3),
        "gpu_solve_p1_s": gp_p1_row["gsolve_s"],
        "gpu_wall_p1_s": gp_p1_row["wall_s"],
        "cpu_gmres_8t_solve_s": c8_row["gsolve_s"],
        "cpu_gmres_14t_solve_s": c14_row["gsolve_s"],
        "speedup_vs_best_cpu_gmres": round(cpu_best_s / gp_p1_row["gsolve_s"], 2) if cpu_best_s > 0 else 0.0,
    }

    with (OUT_DIR / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    summary_json = {"radii": summary_rows, "baseline_r5p5_p1": base_cmp}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary_json, indent=2))
    np.savez(OUT_DIR / "exp_vs_sim_maps.npz", **maps_save)

    print("\n=== Ag(001) Cluster Convergence Summary ===")
    for sr in summary_rows:
        print(sr)
    print("\n=== R=5.5 A (p=1) Parity & Baseline Speedup ===")
    print(base_cmp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "smoke", "run", "analyze", "all"], required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.stage in ("extract", "all"):
        stage_extract()
    if args.stage in ("smoke", "all"):
        stage_smoke(force=args.force)
    if args.stage in ("run", "all"):
        stage_run(force=args.force)
    if args.stage in ("analyze", "all"):
        stage_analyze()


if __name__ == "__main__":
    main()
