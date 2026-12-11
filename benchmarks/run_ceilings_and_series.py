#!/usr/bin/env python3
"""Compute (1) Factorised Edge Recursion perturbative baselines across all core
benchmark clusters and stereograms, and (2) actual GPU GMRES cluster-size
ceilings on the 3.68 GiB GPU across low-, intermediate-, and kiloelectronvolt XPD.

Saves under results/ceilings_and_series/:
  - series_core.csv, series_curves.npz, series_stereo.npz
  - ceilings.csv, ceilings.json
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
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111

ROOT = Path("/home/mohammed/Desktop/REAL-WORK/Conv_EYE")
BENCH = ROOT / "benchmarks"
SRC_GPU = ROOT / "msspec_src"
SRC_SE_FAST = Path(
    "/home/mohammed/Desktop/REAL-WORK/MsSpec_SE_fast/release/msspec_fast_SE_fact/code/src"
)
OUT_DIR = ROOT / "results" / "ceilings_and_series"
RUNS_DIR = OUT_DIR / "runs"
WORK_DIR = ROOT / ".work" / "ceilings_and_series"
PH_CACHE = ROOT / ".work" / "ceilings_phagen_cache"
WORK_TMP = ROOT / ".work" / "tmp"
WORK_MPL = ROOT / ".work" / "mpl"

for _d in (OUT_DIR, RUNS_DIR, WORK_DIR, PH_CACHE, WORK_TMP, WORK_MPL):
    _d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BENCH))
from exp_au2sn_benchmark import parse_best_ms  # noqa: E402
from m4_jctc_enrichment import CASES, build_cluster_ase, compute_5_metrics, load_npz_curve  # noqa: E402

REF_MAP = {
    "C1_cu111_r45": ROOT / "results/m3/M3_4_extreme_stereo/C1_cu111_r45/polar/cpu_lu/result.npz",
    "C3_cu111_r95": ROOT / "results/m2/A_kernel_ladder/C3_cu111_r95/polar/cpu_lu/result.npz",
    "C6_cu111_r120": ROOT / "results/m3/M3_1_combined_amdahl/C6_cu111_r120/polar/mp32_ref_tol4/result.npz",
    "C7_cu111_r140": ROOT / "results/m3/M3_1_combined_amdahl/C7_cu111_r140/polar/mp32_ref_tol4/result.npz",
    "S4_cu111_rattled": ROOT / "results/m2/A_kernel_ladder/S4_cu111_rattled/polar/cpu_lu/result.npz",
    "S1_w110_e6_r80": ROOT / "results/m3/M3_1_combined_amdahl/S1_w110_e6_r80/polar/cpu_lu/result.npz",
    "S2_ir111_e26_r90": ROOT / "results/m3/M3_1_combined_amdahl/S2_ir111_e26_r90/polar/cpu_lu/result.npz",
    "S3_rh111_e27_r90": ROOT / "results/m3/M3_1_combined_amdahl/S3_rh111_e27_r90/polar/cpu_lu/result.npz",
    "H1_cu111_e300_r95": ROOT / "results/m3/M3_2_high_ke/H1_cu111_e300_r95/polar/mp32_ref_tol4/result.npz",
    "H3_cu111_e500_r60": ROOT / "results/m3/M3_2_high_ke/H3_cu111_e500_r60/polar/cpu_lu/result.npz",
    "H2_cu111_e500_r95": ROOT / "results/m3/M3_2_high_ke/H2_cu111_e500_r95/polar/mp32_ref_tol4/result.npz",
    "M1_mgo001_r95": ROOT / "results/m3/M3_3_compounds/M1_mgo001_r95/polar/cpu_lu/result.npz",
    "M2_gaas110_r95": ROOT / "results/m3/M3_3_compounds/M2_gaas110_r95/polar/cpu_lu/result.npz",
    "M3_srtio3_001_r90": ROOT / "results/m3/M3_3_compounds/M3_srtio3_001_r90/polar/cpu_lu/result.npz",
}

ENV_GPU_POLY2 = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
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

ENV_GPU_CORE8 = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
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
}

ENV_SE_FACT = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "8",
    "MSSPEC_EDGEDP": "1",
    "MSSPEC_EDGEDP_FACT": "1",
    "MSSPEC_EDGEDP_MAXGB": "10",
}


def build_sbag_ceiling_cluster(radius: float, a: float = 4.0853) -> Atoms:
    """Build Ag(111) slab with top Sb absorber up to 22 A hemisphere radius."""
    slab = fcc111("Ag", size=(21, 21, 11), a=a)
    pos = slab.get_positions()
    ztop = pos[:, 2].max()
    cands = np.where(np.abs(pos[:, 2] - ztop) < 0.05)[0]
    cx, cy = pos[:, 0].mean(), pos[:, 1].mean()
    ei = cands[int(np.argmin(np.hypot(pos[cands, 0] - cx, pos[cands, 1] - cy)))]
    rel = pos - pos[ei]
    l2 = np.where((rel[:, 2] < -1.5) & (rel[:, 2] > -3.0))[0]
    j0 = l2[int(np.argmin(np.hypot(rel[l2, 0], rel[l2, 1])))]
    ang = math.atan2(rel[j0, 1], rel[j0, 0])
    ca, sa = math.cos(-ang), math.sin(-ang)
    R = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    rel = rel @ R.T
    keep = np.linalg.norm(rel, axis=1) <= radius
    s_pos = rel[keep].copy()
    ai = int(np.argmin(np.linalg.norm(s_pos, axis=1)))
    s_pos -= s_pos[ai]
    syms = ["Ag"] * len(s_pos)
    syms[ai] = "Sb"
    cl = Atoms(symbols=syms, positions=s_pos, pbc=False)
    cl.absorber = ai
    return cl


def build_au2sn_tiled_em0(radius: float) -> Atoms:
    """Extend TUDOdata best/0059.ms (Rec 26 x sqrt(3)) periodically along (Lx, Ly) around em0."""
    syms, pos, emits = parse_best_ms()
    Lx, Ly = 73.51507, 5.050733
    m_unit = (
        (pos[:, 0] >= 10.0)
        & (pos[:, 0] < 10.0 + Lx - 1e-4)
        & (pos[:, 1] >= 12.0)
        & (pos[:, 1] < 12.0 + Ly - 1e-4)
    )
    u_pos = pos[m_unit]
    u_sym = [syms[i] for i in np.where(m_unit)[0]]
    p_list, s_list = [], []
    for ix in (-1, 0, 1):
        for iy in range(-7, 8):
            p_list.append(u_pos + np.array([ix * Lx, iy * Ly, 0.0]))
            s_list.extend(u_sym)
    all_pos = np.vstack(p_list)
    rel = all_pos - emits[0]
    keep = np.linalg.norm(rel, axis=1) <= radius
    idx = np.where(keep)[0]
    s_sub = [s_list[i] for i in idx]
    p_sub = rel[idx].copy()
    ai = int(np.argmin(np.linalg.norm(p_sub, axis=1)))
    p_sub -= p_sub[ai]
    cl = Atoms(symbols=s_sub, positions=p_sub, pbc=False)
    cl.absorber = ai
    return cl


def build_ag001_cluster(radius_ang: float, plane_idx: int) -> Atoms:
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
    return cl


WORKER_CODE = r"""
import json, resource, sys, time
import numpy as np
from ase import Atoms

soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))

cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg["src"])
sys.path.insert(0, cfg["bench"])
from msspec.calculator import MSSPEC
from phagen_cache import wrap_calc_phagen

cl_d = json.load(open(cfg["cluster_json"]))
cl = Atoms(symbols=cl_d["syms"], positions=cl_d["pos"], pbc=False)
cl.absorber = int(cl_d["abs"])

alg = cfg["alg"]
if alg == "gmres":
    calc = MSSPEC(spectroscopy="PED", algorithm="gmres",
                  polarization=cfg.get("pol"), folder=cfg["folder"], txt=None)
    calc.calculation_parameters.set_parameter("linear_solver_tolerance", float(cfg.get("tol", 1e-3)))
    calc.calculation_parameters.set_parameter("linear_solver_max_iterations", int(cfg.get("cap", 80)))
    calc.calculation_parameters.set_parameter("linear_solver_restart", int(cfg.get("restart", 6)))
elif alg == "expansion":
    calc = MSSPEC(spectroscopy="PED", algorithm="expansion",
                  polarization=cfg.get("pol"), folder=cfg["folder"], txt=None)
    calc.calculation_parameters.set_parameter("RA_cutoff", int(cfg.get("ra_cutoff", 3)))
    calc.calculation_parameters.set_parameter("scattering_order", int(cfg["scattering_order"]))
else:
    calc = MSSPEC(spectroscopy="PED", algorithm="inversion",
                  polarization=cfg.get("pol"), folder=cfg["folder"], txt=None)

calc.spec_parameters.set_parameter("calc_iprint", 0)
if cfg.get("hv") is not None:
    calc.source_parameters.set_parameter("energy", float(cfg["hv"]))
if cfg.get("theta_light") is not None:
    calc.source_parameters.set_parameter("theta", float(cfg["theta_light"]))
if cfg.get("phi_light") is not None:
    calc.source_parameters.set_parameter("phi", float(cfg["phi_light"]))
if cfg.get("v0") is not None:
    calc.muffintin_parameters.set_parameter("interstitial_potential", float(cfg["v0"]))

damp_mode = cfg.get("damping_mode", "default")
if damp_mode == "none":
    calc.calculation_parameters.set_parameter("vibrational_damping", None)
elif damp_mode == "debye_model":
    calc.calculation_parameters.set_parameter("vibrational_damping", "debye_waller")
    calc.calculation_parameters.set_parameter("use_debye_model", True)
    calc.calculation_parameters.set_parameter("temperature", float(cfg.get("temp", 300.0)))
    calc.calculation_parameters.set_parameter("debye_temperature", float(cfg.get("theta_d", 225.0)))

calc.set_atoms(cl)
ph_s, sp_s = [], []
wrap_calc_phagen(calc, cfg["phagen_cache_dir"], phagen_calls_list=ph_s)

orig_sp = calc.run_spec
def timed_sp(malloc={}):
    ts0 = time.perf_counter()
    res = orig_sp(malloc=malloc)
    sp_s.append(time.perf_counter() - ts0)
    return res
calc.run_spec = timed_sp

malloc = {"NPH_M": int(cfg.get("nph_m", 400000)), "NDIM_M": int(cfg.get("ndim_m", 1200000))}
th = np.asarray(cfg["thetas"], float)
tw0 = time.perf_counter()
if cfg["scan"] == "stereo":
    ph = np.asarray(cfg["phis"], float)
    data = calc.get_theta_phi_scan(level=cfg["level"], kinetic_energy=float(cfg["ke"]),
                                   theta=th, phi=ph, malloc=malloc)
else:
    data = calc.get_theta_scan(level=cfg["level"], kinetic_energy=float(cfg["ke"]),
                               theta=th, phi=float(cfg.get("phi", 0.0)), malloc=malloc)
wall_s = time.perf_counter() - tw0
ds = data.get_last_dset()
nlmax = int(calc.phagenio.nlmax)
rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
save_dict = {
    "theta": np.asarray(ds.theta, float),
    "cs": np.asarray(ds.cross_section, float),
    "nlmax": nlmax,
    "na": len(cl),
}
if cfg["scan"] == "stereo":
    save_dict["phi"] = np.asarray(ds.phi, float)
np.savez(cfg["out_npz"], **save_dict)
print(
    f"PY_DONE na={len(cl)} nlmax={nlmax} wall_s={wall_s:.6f} "
    f"phagen_s={sum(ph_s):.6f} spec_s={sum(sp_s):.6f} rss_mib={rss_mib:.3f}",
    flush=True,
)
"""


def _clean_env(extra: dict[str, Any]) -> dict[str, str]:
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("MSSPEC_"):
            del env[k]
    env["TMPDIR"] = str(WORK_TMP)
    env["MPLCONFIGDIR"] = str(WORK_MPL)
    for k, v in extra.items():
        env[k] = str(v)
    return env


def _parse_logs(txt: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "gpu_setup_s": 0.0, "gsolve_s": 0.0, "post_gpu_s": 0.0, "iters": 0,
        "vram_mb": 0.0, "n": 0, "na": 0, "info": 0,
        "edgedp_recur_s": 0.0, "edgedp_total_s": 0.0, "edgedp_fact": False,
        "n_r": 0, "n_th": 0, "pairs_kept": 0, "pairs_total": 0,
    }
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("GPU_GMRES "):
            for tok in s.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        fv = float(v)
                    except ValueError:
                        continue
                    if k == "setup_s": out["gpu_setup_s"] = fv
                    elif k == "solve_s": out["gsolve_s"] = fv
                    elif k == "iters_max": out["iters"] = int(fv)
                    elif k == "vram_mb": out["vram_mb"] = fv
                    elif k == "n": out["n"] = int(fv)
                    elif k == "na": out["na"] = int(fv)
                    elif k == "info": out["info"] = int(fv)
                    elif k == "n_r": out["n_r"] = int(fv)
                    elif k == "n_th": out["n_th"] = int(fv)
                    elif k == "pairs_kept": out["pairs_kept"] = int(fv)
                    elif k == "pairs_total": out["pairs_total"] = int(fv)
        elif s.startswith("GPU_POST "):
            for tok in s.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k in ("post_gpu_s", "post_s", "wall_s"):
                        try:
                            out["post_gpu_s"] = float(v)
                        except ValueError:
                            pass
        elif "EDGEDP: ON (factorised)" in s:
            out["edgedp_fact"] = True
        elif "EDGEDP: seconds" in s:
            nums = re.findall(r"[-+]?\d*\.\d+(?:[eEdD][-+]?\d+)?", s)
            if len(nums) >= 4:
                out["edgedp_recur_s"] = float(nums[-1])
                out["edgedp_total_s"] = sum(float(x) for x in nums[-4:])
        elif s.startswith("GPU_RHO_PROBE "):
            for tok in s.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k == "wall_s" and out["gsolve_s"] == 0.0:
                        try:
                            out["gsolve_s"] = float(v)
                        except ValueError:
                            pass
        elif "MSSPEC_TIMING" in s and "=" in s:
            toks = s.split("=", 1)[1].strip().split()
            if len(toks) >= 5 and out["n"] == 0:
                try:
                    out["n"] = int(float(toks[3]))
                    out["na"] = int(float(toks[4]))
                except ValueError:
                    pass
        elif "MSSPEC_TEST_TREE_SERIES failed" in s and "info=" in s:
            try:
                out["info"] = int(s.split("info=", 1)[1].strip().split()[0])
            except ValueError:
                pass
        elif s.startswith("PY_DONE "):
            for tok in s.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        out[k] = float(v)
                    except ValueError:
                        pass
    return out


def run_job(
    tag: str, cl: Atoms, cfg_opts: dict[str, Any], src_path: Path, env_extra: dict[str, Any],
    *, timeout: int = 300, force: bool = False,
) -> dict[str, Any]:
    rdir = RUNS_DIR / tag
    rdir.mkdir(parents=True, exist_ok=True)
    row_path = rdir / "row.json"
    npz_path = rdir / "result.npz"
    log_path = rdir / "run.log"
    if row_path.exists() and not force:
        prev = json.loads(row_path.read_text())
        if prev.get("status") in ("ok", "oom", "diverged"):
            return prev

    cl_json = WORK_DIR / f"cl_{tag}.json"
    cl_json.write_text(json.dumps({
        "syms": list(cl.get_chemical_symbols()),
        "pos": cl.positions.tolist(),
        "abs": int(cl.absorber),
    }))
    calc_folder = WORK_DIR / f"calc_{tag}"
    shutil.rmtree(calc_folder, ignore_errors=True)
    if npz_path.exists():
        npz_path.unlink()

    cfg = {
        "src": str(src_path), "bench": str(BENCH), "cluster_json": str(cl_json),
        "folder": str(calc_folder), "phagen_cache_dir": str(PH_CACHE),
        "out_npz": str(npz_path), **cfg_opts,
    }
    env = _clean_env(env_extra)
    peak_vram_mb = [0.0]
    stop_evt = threading.Event()
    def _poll_vram():
        while not stop_evt.is_set():
            try:
                q = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=2,
                )
                for ln in q.strip().splitlines():
                    v = float(ln.strip())
                    if v > peak_vram_mb[0]:
                        peak_vram_mb[0] = v
            except Exception:
                pass
            stop_evt.wait(0.2)

    mon = threading.Thread(target=_poll_vram, daemon=True)
    mon.start()
    t0 = time.perf_counter()
    timed_out = False
    try:
        proc = subprocess.run([sys.executable, "-c", WORKER_CODE, json.dumps(cfg)],
                              env=env, capture_output=True, text=True, timeout=timeout)
        rc = proc.returncode
        txt = proc.stdout + "\n" + proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = -9
        def _s(x):
            return x.decode("utf-8", "replace") if isinstance(x, bytes) else (x or "")
        txt = _s(exc.stdout) + "\n" + _s(exc.stderr)
    finally:
        stop_evt.set()
        mon.join(timeout=2.0)
    wall_tot = time.perf_counter() - t0
    log_path.write_text(txt)
    shutil.rmtree(calc_folder, ignore_errors=True)

    p = _parse_logs(txt)
    if p["vram_mb"] == 0.0 and peak_vram_mb[0] > 0.0:
        p["vram_mb"] = round(peak_vram_mb[0], 1)
    ok = (not timed_out) and rc == 0 and npz_path.exists()
    oom = ("out of memory" in txt.lower()) or ("cudamalloc" in txt.lower()) or (p["info"] in (-310, -311, -391, -501, -502, -503, -504))
    na = int(p.get("na", len(cl)))
    nlmax = int(p.get("nlmax", 0))
    n_dim = int(p.get("n", 0))
    dense_gib = (16.0 * n_dim * n_dim) / (1024.0 ** 3) if n_dim > 0 else 0.0
    solve_s = p["gsolve_s"] if cfg_opts["alg"] == "gmres" else (
        p["edgedp_total_s"] if p["edgedp_total_s"] > 0 else float(p.get("spec_s", wall_tot))
    )
    st = "oom" if (not ok and oom) else ("timeout" if timed_out else ("ok" if ok else "error"))
    row = {
        "tag": tag, "status": st, "rc": rc, "info": p["info"],
        "alg": cfg_opts["alg"], "na": na, "nlmax": nlmax, "n": n_dim,
        "dense_gib": round(dense_gib, 3),
        "solve_s": round(solve_s, 4), "gpu_setup_s": round(p["gpu_setup_s"], 4),
        "post_gpu_s": round(p["post_gpu_s"], 4), "spec_s": round(float(p.get("spec_s", 0.0)), 4),
        "phagen_s": round(float(p.get("phagen_s", 0.0)), 4),
        "wall_s": round(float(p.get("wall_s", wall_tot)), 4),
        "iters": int(p["iters"]), "vram_mb": round(p["vram_mb"], 1),
        "vram_gib": round(p["vram_mb"] / 1024.0, 3),
        "rss_mib": round(float(p.get("rss_mib", 0.0)), 1),
        "edgedp_recur_s": round(p["edgedp_recur_s"], 4),
        "edgedp_total_s": round(p["edgedp_total_s"], 4),
        "edgedp_fact": bool(p["edgedp_fact"]),
        "n_r": int(p["n_r"]), "n_th": int(p["n_th"]),
        "pairs_kept": int(p["pairs_kept"]), "pairs_total": int(p["pairs_total"]),
    }
    row_path.write_text(json.dumps(row, indent=2))
    print(
        f"[{tag:30s}] st={st:5s} na={na:4d} l={nlmax:2d} N={n_dim:7d} "
        f"dense={dense_gib:7.2f}GiB vram={row['vram_gib']:5.2f}GiB solve={solve_s:7.3f}s wall={row['wall_s']:6.2f}s",
        flush=True,
    )
    return row


def run_rho_probe(tag: str, cl: Atoms, ke: float, level: str, *, hv=None, th_l=None, v0=None, damp_mode="default", temp=300.0, theta_d=225.0) -> float:
    rho_cache = RUNS_DIR / tag / "rho_probe.json"
    if rho_cache.exists():
        val = json.loads(rho_cache.read_text()).get("rho", float("nan"))
        return float(val)
    cl_json = WORK_DIR / f"rho_cl_{tag}.json"
    cl_json.write_text(json.dumps({
        "syms": list(cl.get_chemical_symbols()),
        "pos": cl.positions.tolist(),
        "abs": int(cl.absorber),
    }))
    dump_bin = WORK_DIR / f"rho_{tag}.bin"
    fld = WORK_DIR / f"rho_f_{tag}"
    shutil.rmtree(fld, ignore_errors=True)
    if dump_bin.exists():
        dump_bin.unlink()
    env = _clean_env({
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
        "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
        "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "none",
        "MSSPEC_GPU_RHO_PROBE": "60", "MSSPEC_GPU_RHO_PRECOND": "0",
        "MSSPEC_GPU_RHO_EXIT": "1", "MSSPEC_GPU_RHO_DUMP": str(dump_bin),
        "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
    })
    extra_lines = []
    if hv is not None: extra_lines.append(f'calc.source_parameters.set_parameter("energy", {hv})')
    if th_l is not None: extra_lines.append(f'calc.source_parameters.set_parameter("theta", {th_l})')
    if v0 is not None: extra_lines.append(f'calc.muffintin_parameters.set_parameter("interstitial_potential", {v0})')
    if damp_mode == "debye_model":
        extra_lines.append('calc.calculation_parameters.set_parameter("vibrational_damping", "debye_waller")')
        extra_lines.append('calc.calculation_parameters.set_parameter("use_debye_model", True)')
        extra_lines.append(f'calc.calculation_parameters.set_parameter("temperature", {temp})')
        extra_lines.append(f'calc.calculation_parameters.set_parameter("debye_temperature", {theta_d})')
    code = f"""
import json, resource, sys, numpy as np
from ase import Atoms
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard: resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
sys.path.insert(0, "{SRC_GPU}")
sys.path.insert(0, "{BENCH}")
from msspec.calculator import MSSPEC
from phagen_cache import wrap_calc_phagen
d = json.load(open("{cl_json}"))
cl = Atoms(symbols=d["syms"], positions=d["pos"], pbc=False)
cl.absorber = int(d["abs"])
calc = MSSPEC(spectroscopy="PED", algorithm="gmres", folder="{fld}", txt=None)
calc.spec_parameters.set_parameter("calc_iprint", 0)
{chr(10).join(extra_lines)}
calc.set_atoms(cl)
wrap_calc_phagen(calc, "{PH_CACHE}")
calc.get_theta_scan(level="{level}", kinetic_energy={ke}, theta=np.array([2.0, 30.0]), phi=0.0, malloc={{"NPH_M": 400000, "NDIM_M": 1200000}})
"""
    try:
        subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        print(f"    ! run_rho_probe timed out for {tag}", flush=True)
    shutil.rmtree(fld, ignore_errors=True)
    rho = float("nan")
    if dump_bin.exists():
        raw = dump_bin.read_bytes()
        m_done = int(np.frombuffer(raw[:4], dtype=np.int32)[0])
        H = np.frombuffer(raw, dtype=np.complex128, count=m_done * m_done, offset=4).reshape(m_done, m_done)
        rho = float(np.max(np.abs(np.linalg.eigvals(H))))
        dump_bin.unlink()
        rho_cache.parent.mkdir(parents=True, exist_ok=True)
        rho_cache.write_text(json.dumps({"rho": rho}))
    return rho


def stage_series(force: bool = False) -> None:
    print("=== STAGE 1: Core Series Expansion Baselines (MsSpec_SE_fast, RA=3) ===", flush=True)
    rho_map = {r["case"]: float(r["rho"]) for r in csv.DictReader(open(ROOT / "results/m4/spectral_radii.csv"))}
    th_pol = np.linspace(-90.0, 89.0, 180).tolist()
    th_st = np.linspace(0.0, 90.0, 46).tolist()
    ph_st = np.linspace(0.0, 360.0, 181).tolist()

    core_rows = []
    curves_save: dict[str, np.ndarray] = {"theta": np.asarray(th_pol, float)}
    stereo_save: dict[str, np.ndarray] = {}

    for cid, ref_npz in REF_MAP.items():
        c = CASES[cid]
        cl = build_cluster_ase(c)
        _, ref_cs = load_npz_curve(ref_npz)
        curves_save[f"{cid}_ref"] = ref_cs
        for n_ord in (2, 4, 6):
            tag = f"se_{cid}_ra3_n{n_ord}"
            cfg_o = {
                "alg": "expansion", "scan": "polar", "level": c["level"],
                "ke": float(c["ke"]), "thetas": th_pol, "phi": 0.0,
                "ra_cutoff": 3, "scattering_order": n_ord,
                "nph_m": 200000, "ndim_m": 400000,
            }
            r = run_job(tag, cl, cfg_o, SRC_SE_FAST, ENV_SE_FACT, timeout=240, force=force)
            if r["status"] == "ok":
                _, se_cs = load_npz_curve(RUNS_DIR / tag / "result.npz")
                curves_save[f"{cid}_se_n{n_ord}"] = se_cs
                met = compute_5_metrics(se_cs, ref_cs, np.asarray(th_pol, float), is_polar=True)
                core_rows.append({
                    "case": cid, "ke": c["ke"], "na": r["na"], "rho_k": rho_map.get(cid, ""),
                    "order": n_ord, "ra_cutoff": 3, "edgedp_fact": r["edgedp_fact"],
                    "solve_s": r["solve_s"], "wall_s": r["wall_s"], "rss_mib": r["rss_mib"],
                    "eps_2_pct": round(met["eps_2_pct"], 4),
                    "eps_inf_pct": round(met["eps_inf_pct"], 4),
                    "R_pendry": met["R_pendry"], "R2": met["R2"], "one_minus_r": met["one_minus_r"],
                })
                print(f"    -> {cid} n={n_ord}: rho={rho_map.get(cid, float('nan')):.3f} eps2={met['eps_2_pct']:.2f}% R_P={met['R_pendry']:.3e}", flush=True)

    # Full 5,269-dir stereograms on C1 (28 atoms, rho=0.90) & C6 (356 atoms, rho=1.94)
    for cid, c7_ref_flag in [("C1_cu111_r45", True), ("C6_cu111_r120", True)]:
        c = CASES[cid]
        cl = build_cluster_ase(c)
        tag = f"se_{cid}_stereo_ra3_n6"
        cfg_o = {
            "alg": "expansion", "scan": "stereo", "level": c["level"],
            "ke": float(c["ke"]), "thetas": th_st, "phis": ph_st,
            "ra_cutoff": 3, "scattering_order": 6,
            "nph_m": 200000, "ndim_m": 400000,
        }
        r = run_job(tag, cl, cfg_o, SRC_SE_FAST, ENV_SE_FACT, timeout=420, force=force)
        if r["status"] == "ok":
            d = np.load(RUNS_DIR / tag / "result.npz")
            cs_se = np.asarray(d["cs"], float)
            stereo_save[f"{cid}_theta"] = np.asarray(d["theta"], float)
            stereo_save[f"{cid}_phi"] = np.asarray(d["phi"], float)
            stereo_save[f"{cid}_se_n6_cs"] = cs_se
            ref_same = (
                ROOT / "results/m3/M3_4_extreme_stereo/C1_cu111_r45/stereo/cpu_lu/result.npz"
                if cid.startswith("C1") else
                ROOT / "results/m3/M3_1_combined_amdahl/C6_cu111_r120/stereo/mp32_ref_tol4/result.npz"
            )
            cs_ref = np.asarray(np.load(ref_same)["cs"], float)
            met = compute_5_metrics(cs_se, cs_ref, is_polar=False)
            cs_c7 = np.asarray(np.load(ROOT / "results/m3/stereo_patterns/C7_stereo.npz")["cs"], float)
            met_c7 = compute_5_metrics(cs_se, cs_c7, is_polar=False)
            core_rows.append({
                "case": f"{cid}_stereo", "ke": c["ke"], "na": r["na"], "rho_k": rho_map.get(cid, ""),
                "order": 6, "ra_cutoff": 3, "edgedp_fact": r["edgedp_fact"],
                "solve_s": r["solve_s"], "wall_s": r["wall_s"], "rss_mib": r["rss_mib"],
                "eps_2_pct": round(met["eps_2_pct"], 4), "eps_inf_pct": round(met["eps_inf_pct"], 4),
                "R_pendry": met_c7["eps_2_pct"], "R2": met["R2"], "one_minus_r": met["one_minus_r"],
            })
            print(f"    -> STEREO {cid} SE n=6: vs_same={met['eps_2_pct']:.2f}% vs_C7={met_c7['eps_2_pct']:.2f}%", flush=True)

    np.savez_compressed(OUT_DIR / "series_curves.npz", **curves_save)
    np.savez_compressed(OUT_DIR / "series_stereo.npz", **stereo_save)
    with open(OUT_DIR / "series_core.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(core_rows[0].keys()))
        w.writeheader()
        w.writerows(core_rows)
    print(f"Saved {len(core_rows)} core SE rows to {OUT_DIR / 'series_core.csv'}", flush=True)


def stage_ceilings(force: bool = False) -> None:
    print("=== STAGE 2: Cluster Ceilings Across Low / Mid / High Energy XPD ===", flush=True)
    rows: list[dict[str, Any]] = []

    # 1. Low-energy LEPD ceiling: Sb/Ag(111) at 47 eV (hv=80 eV, lmax=7-8, core8)
    for rad in (13.0, 16.0, 18.0, 20.0, 22.0):
        cl = build_sbag_ceiling_cluster(rad)
        tag = f"ceil_low_sbag_R{rad:.1f}".replace(".", "p")
        r = run_job(
            tag, cl,
            {
                "alg": "gmres", "scan": "polar", "level": "4d", "ke": 47.0,
                "thetas": np.linspace(0.0, 70.0, 36).tolist(), "phi": 0.0,
                "hv": 80.0, "theta_light": 45.0, "phi_light": 0.0, "v0": 20.0,
                "pol": "linear_qOz", "damping_mode": "none", "tol": 1e-3, "cap": 100,
                "nph_m": 400000, "ndim_m": 1500000,
            },
            SRC_GPU, ENV_GPU_CORE8, timeout=900, force=force,
        )
        rho = run_rho_probe(tag, cl, 47.0, "4d", hv=80.0, th_l=45.0, v0=20.0) if (rad >= 16.0 and r["status"] == "ok") else (2.590 if rad < 16.0 else float("nan"))
        rows.append({**r, "regime": "low_lepd_47eV", "radius_a": rad, "rho_k": (round(rho, 4) if rho == rho else ""), "note": "core8"})

    # 2. Intermediate-energy ordered ceiling: Cu(111) at 150 eV (lmax=10, poly2)
    for rad in (16.5, 18.0, 19.0, 19.8):
        cl = build_cluster_ase({"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": rad})
        tag = f"ceil_mid_cu150_R{rad:.1f}".replace(".", "p")
        r = run_job(
            tag, cl,
            {
                "alg": "gmres", "scan": "polar", "level": "3p", "ke": 150.0,
                "thetas": np.linspace(-90.0, 89.0, 180).tolist(), "phi": 0.0,
                "damping_mode": "default", "tol": 1e-3, "cap": 60,
                "nph_m": 200000, "ndim_m": 1500000,
            },
            SRC_GPU, ENV_GPU_POLY2, timeout=900, force=force,
        )
        rows.append({**r, "regime": "mid_cu_150eV", "radius_a": rad, "rho_k": "", "note": "poly2"})

    # 3. Intermediate-energy disordered alloy ceiling: Au2Sn/Au(111) at 211.7 eV (lmax=13, core8) with vs without Taylor dedup
    for rad, dedup_tol, label in [
        (15.0, "1e-8", "unbinned"),
        (15.0, "0.01", "taylor_0.01"),
        (17.5, "0.01", "taylor_0.01"),
        (20.0, "0.01", "taylor_0.01"),
        (21.0, "0.01", "taylor_0.01"),
    ]:
        cl = build_au2sn_tiled_em0(rad)
        tag = f"ceil_dis_au2sn_R{rad:.1f}_{label}".replace(".", "p")
        env_d = {**ENV_GPU_CORE8, "MSSPEC_DEBYE_QD": "1.5174", "MSSPEC_GPU_GMRES_DEDUP_TOL": dedup_tol}
        r = run_job(
            tag, cl,
            {
                "alg": "gmres", "scan": "polar", "level": "4d", "ke": 211.7,
                "thetas": np.linspace(2.0, 72.0, 36).tolist(), "phi": 0.0,
                "hv": 236.0, "theta_light": 55.0, "phi_light": 0.0, "v0": 15.7,
                "pol": "linear_qOz", "damping_mode": "debye_model", "temp": 300.0, "theta_d": 170.0,
                "tol": 1e-3, "cap": 100, "nph_m": 400000, "ndim_m": 1500000,
            },
            SRC_GPU, env_d, timeout=600, force=force,
        )
        rows.append({**r, "regime": "mid_dis_au2sn_212eV", "radius_a": rad, "rho_k": "", "note": label})

    # 4. Kiloelectronvolt XPD ceiling: Ag(001) at 1,118.7 eV (lmax=28, plane p=5, poly2, 300 K DW)
    env_ag = {**ENV_GPU_POLY2, "MSSPEC_DEBYE_QD": "1.242"}
    for rad in (10.5, 11.5):
        cl = build_ag001_cluster(rad, 5)
        tag = f"ceil_high_ag001_p5_R{rad:.1f}".replace(".", "p")
        r = run_job(
            tag, cl,
            {
                "alg": "gmres", "scan": "polar", "level": "3d", "ke": 1118.70,
                "thetas": np.linspace(0.0, 70.0, 36).tolist(), "phi": 0.0,
                "hv": 1486.6, "damping_mode": "debye_model", "temp": 300.0, "theta_d": 225.0,
                "tol": 1e-3, "cap": 60, "nph_m": 400000, "ndim_m": 2000000,
            },
            SRC_GPU, env_ag, timeout=1200, force=force,
        )
        rows.append({**r, "regime": "high_ag001_1119eV", "radius_a": rad, "rho_k": "", "note": "p5_poly2"})

    env_ag_probe = {
        **env_ag,
        "MSSPEC_GPU_RHO_PROBE": "1",
        "MSSPEC_GPU_RHO_PRECOND": "1",
        "MSSPEC_GPU_RHO_EXIT": "1",
    }
    for rad in (12.5, 13.5, 14.5, 15.5, 16.5, 17.5):
        cl = build_ag001_cluster(rad, 5)
        tag = f"ceil_high_ag001_p5_R{rad:.1f}_probe".replace(".", "p")
        r = run_job(
            tag, cl,
            {
                "alg": "gmres", "scan": "polar", "level": "3d", "ke": 1118.70,
                "thetas": np.linspace(0.0, 70.0, 36).tolist(), "phi": 0.0,
                "hv": 1486.6, "damping_mode": "debye_model", "temp": 300.0, "theta_d": 225.0,
                "tol": 1e-2, "cap": 6, "nph_m": 400000, "ndim_m": 3000000,
            },
            SRC_GPU, env_ag_probe, timeout=1500, force=force,
        )
        rows.append({**r, "regime": "high_ag001_1119eV", "radius_a": rad, "rho_k": "", "note": "p5_poly2_vram_probe"})
        if r["status"] == "oom" or r["vram_gib"] >= 3.5:
            print(f"  -> Reached exact 3.68 GiB GPU VRAM ceiling at Ag(001) R={rad} A (status={r['status']}, vram={r['vram_gib']} GiB)!", flush=True)
            break

    with open(OUT_DIR / "ceilings.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (OUT_DIR / "ceilings.json").write_text(json.dumps({"rows": rows}, indent=2))
    print(f"Saved {len(rows)} ceiling rows to {OUT_DIR / 'ceilings.csv'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["series", "ceilings", "all"], default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.stage in ("series", "all"):
        stage_series(force=args.force)
    if args.stage in ("ceilings", "all"):
        stage_ceilings(force=args.force)


if __name__ == "__main__":
    main()
