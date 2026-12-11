#!/usr/bin/env python3
"""Milestone 3 paper-grade benchmark suite for GPU matrix-free restarted GMRES in MsSpec.

Suites:
  1 (M3_1_combined_amdahl)  : Combined best solver (K5_combo+P3_ord2+GPU_POST, K5_combo+P2_core8)
                              + Amdahl's Law end-to-end breakdown (uncached vs cached PHAGEN, CPU vs GPU post)
                              on C3, C6, C7 (polar & stereo) and strong low-KE scatterers S1..S3.
  2 (M3_2_high_ke)          : High kinetic energy XPD (300-500 eV): H3 (500 eV + exact cpu_lu),
                              H1 (300 eV, lmax=14), H2 (500 eV, lmax=17, qmax>256).
  3 (M3_3_compounds)        : Multi-element compound crystals: M1 MgO(001), M2 GaAs(110), M3 SrTiO3(001),
                              all verified against exact cpu_lu.
  4 (M3_4_extreme_stereo)   : Extreme scale C8 (852 atoms, n=103,092) + C1 (19/28 at) + 4-panel stereo
                              convergence patterns (C1 -> C3 -> C6 -> C7, 5,269 Osterwalder directions).
  5 (M3_5_stats_roofline)   : 5 timed repeats on headline configs (-> stats_summary.csv) +
                              RTX A500 empirical & theoretical Roofline K0..K5 on C3 & C6 (-> roofline.csv).

Usage:
  python benchmarks/m3_paper_bench.py [--force] [--suite 1|2|3|4|5|all]
"""
import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "msspec_src"
BENCH = ROOT / "benchmarks"
OUT_ROOT = ROOT / "results" / "m3"
STEREO_DIR = OUT_ROOT / "stereo_patterns"
WORK_TMP = ROOT / ".work" / "tmp"
WORK_MPL = ROOT / ".work" / "mpl"
PH_CACHE = ROOT / ".work" / "m3_phagen_cache"

for d in (OUT_ROOT, STEREO_DIR, WORK_TMP, WORK_MPL, PH_CACHE):
    d.mkdir(parents=True, exist_ok=True)

# RTX A500 Laptop GPU empirical hardware ceilings from results/device_probe.txt
HW_PEAK_FP32_GFLOPS = 3485.1
HW_PEAK_FP64_GFLOPS = 96.4
HW_PEAK_BW_GBS = 103.17

CASES = {
    # Shared Milestone 2 scaling & strong-scatterer benchmarks (exact same geometries)
    "C1_cu111_r45":      {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 4.5,  "ke": 150.0, "level": "3p"},
    "C3_cu111_r95":      {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 9.5,  "ke": 150.0, "level": "3p"},
    "C6_cu111_r120":     {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 12.0, "ke": 150.0, "level": "3p"},
    "C7_cu111_r140":     {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 14.0, "ke": 150.0, "level": "3p"},
    "C8_cu111_r165":     {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 16.5, "ke": 150.0, "level": "3p"},
    "S1_w110_e6_r80":    {"formula": "W",  "structure": "bcc", "a": 3.165, "emitter": "W",  "hkl": [1, 1, 0], "radius": 8.0,  "ke": 6.0,   "level": "4f"},
    "S2_ir111_e26_r90":  {"formula": "Ir", "structure": "fcc", "a": 3.839, "emitter": "Ir", "hkl": [1, 1, 1], "radius": 9.0,  "ke": 26.0,  "level": "4f"},
    "S3_rh111_e27_r90":  {"formula": "Rh", "structure": "fcc", "a": 3.803, "emitter": "Rh", "hkl": [1, 1, 1], "radius": 9.0,  "ke": 27.0,  "level": "3d"},
    # High kinetic energy XPD (300-500 eV)
    "H3_cu111_e500_r60": {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 6.0,  "ke": 500.0, "level": "3p"},
    "H1_cu111_e300_r95": {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 9.5,  "ke": 300.0, "level": "3p"},
    "H2_cu111_e500_r95": {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 9.5,  "ke": 500.0, "level": "3p"},
    # Multi-element compound crystal surfaces
    "M1_mgo001_r95":     {"formula": "MgO", "structure": "rocksalt",   "a": 4.212, "emitter": "Mg", "hkl": [0, 0, 1], "radius": 9.5, "ke": 150.0, "level": "2p"},
    "M2_gaas110_r95":    {"formula": "GaAs","structure": "zincblende", "a": 5.653, "emitter": "Ga", "hkl": [1, 1, 0], "radius": 9.5, "ke": 150.0, "level": "3d"},
    "M3_srtio3_001_r90": {"custom": "perovskite_srtio3",               "a": 3.905, "emitter": "Ti", "hkl": [0, 0, 1], "radius": 9.0, "ke": 150.0, "level": "2p"},
}

FIELDS = [
    "suite", "case", "config", "scan", "ke", "na", "lmax", "n", "nrhs",
    "status", "info", "iters", "restarts",
    "eps_2", "eps_inf", "max_abs_diff", "one_minus_r", "ref_type",
    "tree_s", "gpu_setup_s", "gsolve_s", "gpu_matvec_s", "gpu_precond_s", "gpu_ortho_s",
    "n_matvec", "post_gpu_s", "post_wall_s", "spec_s", "phagen_s", "phagen_hit", "wall_s",
    "peak_rss_mib", "vram_mb", "vram_delta_mb",
    "pairs_kept", "pairs_total", "mean_leff", "n_r", "n_th",
    "kernel", "precond", "gpu_post", "phagen_cache", "tol", "cap", "restart", "load1m",
]

WORKER = r"""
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

def make_unit_cell(c):
    if c.get('custom') == 'perovskite_srtio3':
        a = float(c['a'])
        return Atoms(
            symbols=['Sr', 'Ti', 'O', 'O', 'O'],
            scaled_positions=[
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.0],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ],
            cell=[a, a, a],
            pbc=True,
        )
    return bulk(c['formula'], crystalstructure=c['structure'], a=c['a'], cubic=True)

def build_cluster(c):
    cell = make_unit_cell(c)
    cell.set_tags([0 if s == c['emitter'] else 1 for s in cell.get_chemical_symbols()])
    normal = np.asarray(c['hkl'], float) @ cell.cell.reciprocal()
    normal /= np.linalg.norm(normal)
    heights = [abs(np.dot(cell.cell[i], np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3])))
               / np.linalg.norm(np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3])) for i in range(3)]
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
    cluster = block[keep]
    cluster.absorber = int(np.where(np.linalg.norm(cluster.positions, axis=1) < 1e-6)[0][0])
    cluster.set_pbc(False)
    return cluster

c = cfg['case_spec']
cluster = build_cluster(c)
natoms = len(cluster)

if cfg['alg'] == 'gmres':
    calc = MSSPEC(spectroscopy='PED', algorithm='gmres', folder=cfg['folder'], txt=None)
    calc.calculation_parameters.set_parameter('linear_solver_tolerance', float(cfg['tol']))
    calc.calculation_parameters.set_parameter('linear_solver_max_iterations', int(cfg['cap']))
    calc.calculation_parameters.set_parameter('linear_solver_restart', int(cfg['restart']))
else:
    calc = MSSPEC(spectroscopy='PED', algorithm='inversion', folder=cfg['folder'], txt=None)

calc.set_atoms(cluster)

phagen_calls = []
phagen_hits = []
if cfg.get('phagen_cache'):
    wrap_calc_phagen(calc, cfg['phagen_cache_dir'], phagen_calls_list=phagen_calls, hit_flags_list=phagen_hits)
else:
    orig_ph = calc.run_phagen
    def timed_ph():
        tp0 = time.perf_counter()
        res = orig_ph()
        phagen_calls.append(time.perf_counter() - tp0)
        phagen_hits.append(0)
        return res
    calc.run_phagen = timed_ph

spec_calls = []
orig_sp = calc.run_spec
def timed_sp(malloc={}):
    ts0 = time.perf_counter()
    res = orig_sp(malloc=malloc)
    spec_calls.append((time.perf_counter() - ts0, float(calc.resources.get('spec_time', 0.0))))
    return res
calc.run_spec = timed_sp

malloc = {'NPH_M': 200000, 'NDIM_M': 400000}
save_dict = {"natoms": natoms}
ke = float(c['ke'])

tw0 = time.perf_counter()
try:
    if cfg['scan'] == 'stereo':
        data = calc.get_theta_phi_scan(
            level=c['level'],
            theta=np.linspace(0, 90, 46),
            phi=np.linspace(0, 360, 181),
            kinetic_energy=ke,
            malloc=malloc,
        )
        ds = data.get_last_dset()
        save_dict["theta"] = np.asarray(ds.theta)
        save_dict["phi"] = np.asarray(ds.phi)
    else:
        data = calc.get_theta_scan(
            level=c['level'],
            theta=np.linspace(-90, 89, 180),
            phi=0.0,
            kinetic_energy=ke,
            malloc=malloc,
        )
        ds = data.get_last_dset()
        save_dict["theta"] = np.asarray(ds.theta)
    wall = time.perf_counter() - tw0
    ph_s = float(sum(phagen_calls))
    ph_hit = int(phagen_hits[0]) if phagen_hits else 0
    sp_s = float(sum(x[0] for x in spec_calls))
    nlmax = int(calc.phagenio.nlmax)
    save_dict["cs"] = np.asarray(ds.cross_section)
    save_dict["nlmax"] = nlmax
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"PY_DONE natoms={natoms} nlmax={nlmax} wall_s={wall:.6f} phagen_s={ph_s:.6f} "
          f"phagen_hit={ph_hit} spec_s={sp_s:.6f} rss_mib={rss_mib:.3f}", flush=True)
finally:
    np.savez(cfg['out'], **save_dict)
    calc.shutdown()
"""


def sample_gpu_used_mib():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return 0.0


def parse_kv(line):
    return {m.group(1): m.group(2) for m in re.finditer(r"([A-Za-z0-9_]+)=([^\s]+)", line)}


def parse_logs(txt):
    gm_lines = [l for l in txt.splitlines() if "GPU_GMRES " in l]
    gp_lines = [l for l in txt.splitlines() if "GPU_POST " in l]
    ms_timings = []
    for l in txt.splitlines():
        if "MSSPEC_TIMING" in l and "=" in l:
            parts = l.split("=", 1)[1].strip().split()
            if len(parts) >= 5:
                ms_timings.append({
                    "je": int(float(parts[0])),
                    "tree_s": float(parts[1]),
                    "ms_solve_s": float(parts[2]),
                    "n": int(float(parts[3])),
                    "na": int(float(parts[4])),
                })
    rhs_iters = []
    for l in txt.splitlines():
        if "TREE_GMRES iterations,rhs=" in l and "=" in l:
            parts = l.split("=", 1)[1].strip().split()
            if len(parts) >= 2:
                rhs_iters.append(int(float(parts[0])))
    status_lines = [l for l in txt.splitlines() if "MSSPEC_SOLVER_STATUS" in l]
    py_done = {}
    for l in txt.splitlines():
        if l.startswith("PY_DONE "):
            py_done = {k: float(v) for k, v in parse_kv(l).items()}
    info_code = 0
    for l in txt.splitlines():
        m = re.search(r"info=\s*(-?\d+)", l)
        if m:
            info_code = int(m.group(1))
    return {
        "gm": [parse_kv(l) for l in gm_lines],
        "gp": [parse_kv(l) for l in gp_lines],
        "ms": ms_timings,
        "rhs_iters": rhs_iters,
        "status_lines": status_lines,
        "py_done": py_done,
        "info_code": info_code,
    }


def make_empty_row(suite, case_id, config, scan, tol, cap, restart, load1m):
    c = CASES[case_id]
    r = {k: "" for k in FIELDS}
    r.update({
        "suite": suite, "case": case_id, "config": config, "scan": scan,
        "ke": float(c["ke"]), "na": 0, "lmax": 0, "n": 0, "nrhs": 0,
        "status": "pending", "info": 0, "iters": 0, "restarts": 0,
        "eps_2": "", "eps_inf": "", "max_abs_diff": "", "one_minus_r": "", "ref_type": "",
        "tree_s": 0.0, "gpu_setup_s": 0.0, "gsolve_s": 0.0,
        "gpu_matvec_s": 0.0, "gpu_precond_s": 0.0, "gpu_ortho_s": 0.0,
        "n_matvec": 0, "post_gpu_s": 0.0, "post_wall_s": 0.0,
        "spec_s": 0.0, "phagen_s": 0.0, "phagen_hit": 0, "wall_s": 0.0,
        "peak_rss_mib": 0.0, "vram_mb": 0.0, "vram_delta_mb": 0.0,
        "pairs_kept": 0, "pairs_total": 0, "mean_leff": 0.0, "n_r": 0, "n_th": 0,
        "kernel": "", "precond": "", "gpu_post": 0, "phagen_cache": 0,
        "tol": tol, "cap": cap, "restart": restart, "load1m": round(load1m, 3),
    })
    return r


def run_job(suite, case_id, scan, config, alg, env_extra=None, tol=1e-3, cap=60, restart=6,
            phagen_cache=False, timeout=450, force=False, subtag=None):
    run_dir = OUT_ROOT / suite / case_id / scan / (f"{config}_{subtag}" if subtag else config)
    row_path = run_dir / "row.json"
    res_path = run_dir / "result.npz"

    if row_path.exists() and not force:
        return json.loads(row_path.read_text())

    run_dir.mkdir(parents=True, exist_ok=True)
    case_spec = CASES[case_id]

    load1m = os.getloadavg()[0]
    waited = 0
    while load1m > 2.0 and waited < 20:
        time.sleep(2.0)
        waited += 2
        load1m = os.getloadavg()[0]

    folder = ROOT / ".work" / "m3_calc" / suite / case_id / scan / (f"{config}_{subtag}" if subtag else config)
    folder.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(folder, ignore_errors=True)

    cfg = {
        "src": str(SRC),
        "bench": str(BENCH),
        "case_spec": case_spec,
        "alg": alg,
        "folder": str(folder),
        "out": str(res_path),
        "tol": tol,
        "cap": cap,
        "restart": restart,
        "scan": "stereo" if scan == "stereo" else "polar",
        "phagen_cache": bool(phagen_cache),
        "phagen_cache_dir": str(PH_CACHE),
    }

    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("MSSPEC_"):
            del env[k]
    env["TMPDIR"] = str(WORK_TMP)
    env["MPLCONFIGDIR"] = str(WORK_MPL)
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})

    base_vram = sample_gpu_used_mib()
    peak_vram = [base_vram]
    stop_flag = [False]

    def vram_poller():
        while not stop_flag[0]:
            cur = sample_gpu_used_mib()
            if cur > peak_vram[0]:
                peak_vram[0] = cur
            time.sleep(0.05)

    th = threading.Thread(target=vram_poller, daemon=True)
    th.start()
    t0 = time.perf_counter()
    timed_out = False
    try:
        p = subprocess.run(
            [sys.executable, "-c", WORKER, json.dumps(cfg)],
            env=env, capture_output=True, text=True, timeout=timeout,
        )
        rc = p.returncode
        txt = p.stdout + "\n" + p.stderr
    except subprocess.TimeoutExpired as ex:
        timed_out = True
        rc = -9
        ob = ex.stdout.decode(errors="replace") if isinstance(ex.stdout, bytes) else (ex.stdout or "")
        eb = ex.stderr.decode(errors="replace") if isinstance(ex.stderr, bytes) else (ex.stderr or "")
        txt = ob + "\n" + eb
    wall_total = time.perf_counter() - t0
    stop_flag[0] = True
    th.join(timeout=1.0)
    vram_delta = max(0.0, peak_vram[0] - base_vram)

    (run_dir / "worker.log").write_text(txt)
    parsed = parse_logs(txt)
    none_avail = any("none_available" in l for l in parsed["status_lines"])
    status = "timeout" if timed_out else ("not_converged" if (none_avail or rc != 0) else "ok")

    r = make_empty_row(suite, case_id, config, scan, tol, cap, restart, load1m)
    pd = parsed["py_done"]
    ms = parsed["ms"][0] if parsed["ms"] else {}
    gm = parsed["gm"][0] if parsed["gm"] else {}
    gp = parsed["gp"][0] if parsed["gp"] else {}

    r["na"] = int(pd.get("natoms", ms.get("na", gm.get("na", 0))))
    r["lmax"] = int(pd.get("nlmax", 0))
    r["n"] = int(ms.get("n", gm.get("n", 0)))
    lvl = case_spec["level"]
    def_nrhs = 6 if lvl.endswith("p") else (14 if lvl.endswith("f") else (10 if lvl.endswith("d") else 2))
    r["nrhs"] = int(gm.get("nrhs", def_nrhs))
    r["phagen_s"] = round(float(pd.get("phagen_s", 0.0)), 6)
    r["phagen_hit"] = int(pd.get("phagen_hit", 0))
    r["spec_s"] = round(float(pd.get("spec_s", 0.0)), 6)
    r["tree_s"] = round(float(ms.get("tree_s", 0.0)), 6)
    ms_solve = float(ms.get("ms_solve_s", 0.0))

    r["gpu_post"] = int(env.get("MSSPEC_GPU_POST", "0"))
    r["phagen_cache"] = 1 if phagen_cache else 0
    r["post_gpu_s"] = round(float(gp.get("post_gpu_s", 0.0)), 6)

    if gm:
        r["kernel"] = gm.get("kernel", "")
        r["precond"] = gm.get("precond", "")
        r["gpu_setup_s"] = round(float(gm.get("setup_s", 0.0)), 6)
        r["gsolve_s"] = round(float(gm.get("solve_s", 0.0)), 6)
        r["gpu_matvec_s"] = round(float(gm.get("matvec_s", 0.0)), 6)
        r["gpu_precond_s"] = round(float(gm.get("precond_s", 0.0)), 6)
        r["gpu_ortho_s"] = round(float(gm.get("ortho_s", 0.0)), 6)
        r["iters"] = int(gm.get("iters_max", 0))
        r["restarts"] = max(0, (r["iters"] - 1) // max(1, restart)) if r["iters"] > 0 else 0
        r["n_matvec"] = int(gm.get("n_matvec", 0))
        r["vram_mb"] = float(gm.get("vram_mb", 0.0))
        r["pairs_kept"] = int(gm.get("pairs_kept", 0))
        r["pairs_total"] = int(gm.get("pairs_tot", 0))
        r["mean_leff"] = float(gm.get("mean_leff", 0.0))
        r["n_r"] = int(gm.get("n_r", 0))
        r["n_th"] = int(gm.get("n_th", 0))
    elif parsed["rhs_iters"]:
        r["kernel"] = "cpu_axial"
        r["precond"] = "tree_cpu"
        r["iters"] = max(parsed["rhs_iters"])
        r["restarts"] = max(0, (r["iters"] - 1) // max(1, restart))
        r["n_matvec"] = sum(parsed["rhs_iters"])
        r["gsolve_s"] = round(ms_solve, 6)
    elif alg == "inversion":
        r["kernel"] = "dense_lu"
        r["precond"] = "none"
        r["gsolve_s"] = round(r["spec_s"], 6)

    if alg == "gmres":
        post_wall = max(0.0, r["spec_s"] - r["tree_s"] - max(ms_solve, r["gpu_setup_s"] + r["gsolve_s"]))
    else:
        post_wall = max(0.0, wall_total - r["phagen_s"] - r["spec_s"])
    r["post_wall_s"] = round(post_wall, 6)
    r["wall_s"] = round(float(pd.get("wall_s", wall_total)), 6)
    r["peak_rss_mib"] = round(float(pd.get("rss_mib", 0.0)), 3)
    r["vram_delta_mb"] = round(vram_delta, 1)
    r["info"] = parsed["info_code"] if status != "ok" else 0
    r["status"] = status

    row_path.write_text(json.dumps(r, indent=2))
    print(f"[{suite:20s}] {case_id:17s} {scan:6s} {config:26s} st={status:13s} "
          f"n={r['n']:6d} it={r['iters']:2d} solve={r['gsolve_s']:7.4f}s "
          f"post_g={r['post_gpu_s']:6.4f}s ph={r['phagen_s']:6.3f}s(h={r['phagen_hit']}) "
          f"wall={r['wall_s']:7.3f}s vram={r['vram_mb']:6.1f}", flush=True)
    return r


def prime_phagen_cache(case_id):
    """Ensure PHAGEN cache entry exists for case_id before timing cache hits."""
    pdir = OUT_ROOT / "_cache_prime" / case_id
    marker = pdir / ".primed"
    if marker.exists():
        return
    pdir.mkdir(parents=True, exist_ok=True)
    run_job("_cache_prime", case_id, "polar", "prime", "gmres",
            env_extra={"MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
                       "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
                       "MSSPEC_GPU_GMRES_PRECOND": "poly_near", "MSSPEC_GPU_GMRES_P3_ORDER": 2,
                       "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0},
            tol=1e-3, cap=60, restart=6, phagen_cache=True, timeout=300)
    marker.write_text("ok\n")


# Common env dicts
ENV_MP32_REF_P3 = {
    "MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
    "MSSPEC_GPU_GMRES_PREC": "mp32_ref", "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
    "MSSPEC_GPU_GMRES_P3_ORDER": 2, "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0,
}
ENV_K3_P1_CPUPOST = {
    "MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
    "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
    "MSSPEC_GPU_POST": 0, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0,
}
ENV_K3_P1 = {**ENV_K3_P1_CPUPOST, "MSSPEC_GPU_POST": 1}
ENV_K3_P3 = {
    "MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
    "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
    "MSSPEC_GPU_GMRES_P3_ORDER": 2, "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0,
}
ENV_K5_P1 = {
    "MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
    "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
    "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
    "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0,
}
ENV_K5_DROP_P3 = {
    "MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
    "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "0",
    "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
    "MSSPEC_GPU_GMRES_P3_ORDER": 2, "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0,
}
ENV_K5_DROP1E2_P3 = {
    "MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
    "MSSPEC_GPU_GMRES_PRUNE_TAU": "1e-2", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "0",
    "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
    "MSSPEC_GPU_GMRES_P3_ORDER": 2, "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0,
}
ENV_BEST_P3 = {
    "MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
    "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
    "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
    "MSSPEC_GPU_GMRES_P3_ORDER": 2, "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0,
}
ENV_K3_P2_CORE8 = {
    "MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
    "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "block_3d",
    "MSSPEC_GPU_GMRES_P2_K": 4, "MSSPEC_GPU_GMRES_P2_CORE": 8,
    "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0,
}
ENV_BEST_P2_CORE8 = {
    "MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
    "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
    "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "block_3d",
    "MSSPEC_GPU_GMRES_P2_K": 4, "MSSPEC_GPU_GMRES_P2_CORE": 8,
    "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0,
}


def run_suite_1(force=False):
    suite = "M3_1_combined_amdahl"
    for cid in ["C3_cu111_r95", "C6_cu111_r120", "C7_cu111_r140"]:
        prime_phagen_cache(cid)
        for sc in ["polar", "stereo"]:
            if cid == "C3_cu111_r95":
                run_job(suite, cid, sc, "cpu_lu", "inversion", timeout=450, force=force)
            else:
                run_job(suite, cid, sc, "mp32_ref_tol4", "gmres", env_extra=ENV_MP32_REF_P3,
                        tol=1e-4, cap=60, restart=6, timeout=300, force=force)
            run_job(suite, cid, sc, "K3_P1_cpuPost", "gmres", env_extra=ENV_K3_P1_CPUPOST,
                    tol=1e-3, cap=60, restart=6, phagen_cache=False, force=force)
            run_job(suite, cid, sc, "K3_P1_gpuPost", "gmres", env_extra=ENV_K3_P1,
                    tol=1e-3, cap=60, restart=6, phagen_cache=False, force=force)
            run_job(suite, cid, sc, "BEST_P3_gpuPost", "gmres", env_extra=ENV_BEST_P3,
                    tol=1e-3, cap=60, restart=6, phagen_cache=False, force=force)
            run_job(suite, cid, sc, "BEST_P3_gpuPost_cachedPH", "gmres", env_extra=ENV_BEST_P3,
                    tol=1e-3, cap=60, restart=6, phagen_cache=True, force=force)

    for cid in ["S1_w110_e6_r80", "S2_ir111_e26_r90", "S3_rh111_e27_r90"]:
        run_job(suite, cid, "polar", "cpu_lu", "inversion", timeout=300, force=force)
        run_job(suite, cid, "polar", "K3_P1", "gmres", env_extra=ENV_K3_P1, tol=1e-3, cap=120, restart=6, force=force)
        run_job(suite, cid, "polar", "K3_P2_core8", "gmres", env_extra=ENV_K3_P2_CORE8, tol=1e-3, cap=120, restart=6, force=force)
        run_job(suite, cid, "polar", "BEST_P2_core8", "gmres", env_extra=ENV_BEST_P2_CORE8, tol=1e-3, cap=120, restart=6, force=force)
        if cid == "S1_w110_e6_r80":
            run_job(suite, cid, "polar", "BEST_P2_core8_tol2e4", "gmres", env_extra=ENV_BEST_P2_CORE8,
                    tol=2e-4, cap=120, restart=6, force=force)


def run_suite_2(force=False):
    suite = "M3_2_high_ke"
    run_job(suite, "H3_cu111_e500_r60", "polar", "cpu_lu", "inversion", timeout=450, force=force)
    run_job(suite, "H3_cu111_e500_r60", "polar", "cpu_gmres", "gmres",
            env_extra={"MSSPEC_GPU_GMRES": 0, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0}, tol=1e-3, cap=60, timeout=450, force=force)
    for cname, envx in [
        ("K3_P1", ENV_K3_P1),
        ("K3_P3_ord2", ENV_K3_P3),
        ("K5_combo_P1", ENV_K5_P1),
        ("K5_combo_P3_ord2", ENV_BEST_P3),
    ]:
        run_job(suite, "H3_cu111_e500_r60", "polar", cname, "gmres", env_extra=envx, tol=1e-3, cap=60, force=force)

    for cid, cg_to in [("H1_cu111_e300_r95", 450), ("H2_cu111_e500_r95", 600)]:
        run_job(suite, cid, "polar", "mp32_ref_tol4", "gmres", env_extra=ENV_MP32_REF_P3,
                tol=1e-4, cap=60, timeout=300, force=force)
        run_job(suite, cid, "polar", "cpu_gmres", "gmres",
                env_extra={"MSSPEC_GPU_GMRES": 0, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0},
                tol=1e-3, cap=60, timeout=cg_to, force=force)
        for cname, envx in [
            ("K3_P1", ENV_K3_P1),
            ("K3_P3_ord2", ENV_K3_P3),
            ("K5_combo_P1", ENV_K5_P1),
            ("K5_combo_P3_ord2", ENV_BEST_P3),
            ("K5_drop_1e2_P3_ord2", ENV_K5_DROP1E2_P3),
        ]:
            run_job(suite, cid, "polar", cname, "gmres", env_extra=envx, tol=1e-3, cap=60, force=force)


def run_suite_3(force=False):
    suite = "M3_3_compounds"
    for cid in ["M1_mgo001_r95", "M2_gaas110_r95", "M3_srtio3_001_r90"]:
        run_job(suite, cid, "polar", "cpu_lu", "inversion", timeout=450, force=force)
        run_job(suite, cid, "polar", "cpu_gmres", "gmres",
                env_extra={"MSSPEC_GPU_GMRES": 0, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0},
                tol=1e-3, cap=60, timeout=450, force=force)
        for cname, envx in [
            ("K3_P1", ENV_K3_P1),
            ("K5_drop_P3_ord2", ENV_K5_DROP_P3),
            ("K5_combo_P2_core8", ENV_BEST_P2_CORE8),
            ("K5_combo_P3_ord2", ENV_BEST_P3),
        ]:
            run_job(suite, cid, "polar", cname, "gmres", env_extra=envx, tol=1e-3, cap=60, force=force)


def run_suite_4(force=False):
    suite = "M3_4_extreme_stereo"
    # C1 polar & stereo quick anchors for full cluster-size scaling curve C1 -> C3 -> C6 -> C7 -> C8
    prime_phagen_cache("C1_cu111_r45")
    run_job(suite, "C1_cu111_r45", "polar",  "cpu_lu",          "inversion", timeout=120, force=force)
    run_job(suite, "C1_cu111_r45", "polar",  "BEST_P3_gpuPost_cachedPH", "gmres", env_extra=ENV_BEST_P3,
            tol=1e-3, cap=60, phagen_cache=True, timeout=120, force=force)
    run_job(suite, "C1_cu111_r45", "stereo", "cpu_lu",          "inversion", timeout=120, force=force)

    # C8 (852 atoms, n=103,092)
    prime_phagen_cache("C8_cu111_r165")
    run_job(suite, "C8_cu111_r165", "polar", "mp32_ref_tol4", "gmres", env_extra=ENV_MP32_REF_P3,
            tol=1e-4, cap=60, phagen_cache=True, timeout=300, force=force)
    run_job(suite, "C8_cu111_r165", "polar", "K3_P3_ord2", "gmres", env_extra=ENV_K3_P3,
            tol=1e-3, cap=60, phagen_cache=True, timeout=300, force=force)
    run_job(suite, "C8_cu111_r165", "polar", "K5_combo_P3_ord2", "gmres", env_extra=ENV_BEST_P3,
            tol=1e-3, cap=60, phagen_cache=False, timeout=300, force=force)
    run_job(suite, "C8_cu111_r165", "polar", "K5_drop_1e2_P3_ord2", "gmres", env_extra=ENV_K5_DROP1E2_P3,
            tol=1e-3, cap=60, phagen_cache=True, timeout=300, force=force)
    run_job(suite, "C8_cu111_r165", "polar", "K5_combo_P3_ord2_cachedPH", "gmres", env_extra=ENV_BEST_P3,
            tol=1e-3, cap=60, phagen_cache=True, timeout=300, force=force)

    # 4-panel stereographic convergence series: C1, C3, C6, C7 (5,269 Osterwalder directions)
    stereo_rows = {}
    for short, cid in [("C1", "C1_cu111_r45"), ("C3", "C3_cu111_r95"),
                       ("C6", "C6_cu111_r120"), ("C7", "C7_cu111_r140")]:
        r = run_job(suite, cid, "stereo", "BEST_P3_gpuPost", "gmres", env_extra=ENV_BEST_P3,
                    tol=1e-3, cap=60, phagen_cache=False, timeout=300, force=force)
        npz = np.load(OUT_ROOT / suite / cid / "stereo" / "BEST_P3_gpuPost" / "result.npz")
        stereo_rows[short] = (r, npz)

    cs_c7 = np.asarray(stereo_rows["C7"][1]["cs"], dtype=np.float64)
    conv_summary = {}
    for short in ["C1", "C3", "C6", "C7"]:
        r, npz = stereo_rows[short]
        cs = np.asarray(npz["cs"], dtype=np.float64)
        eps2_raw = float(np.linalg.norm(cs - cs_c7) / np.linalg.norm(cs_c7))
        cc = float(np.corrcoef(cs, cs_c7)[0, 1])
        omr = float(1.0 - cc)
        cs_n = cs / np.mean(cs)
        c7_n = cs_c7 / np.mean(cs_c7)
        eps2_norm = float(np.linalg.norm(cs_n - c7_n) / np.linalg.norm(c7_n))
        out_p = STEREO_DIR / f"{short}_stereo.npz"
        np.savez(
            out_p,
            theta=npz["theta"], phi=npz["phi"], cs=cs,
            na=int(r["na"]), n=int(r["n"]),
            wall_s=float(r["wall_s"]), gsolve_s=float(r["gsolve_s"]),
            post_gpu_s=float(r["post_gpu_s"]), post_wall_s=float(r["post_wall_s"]),
            phagen_s=float(r["phagen_s"]), vram_mb=float(r["vram_mb"]),
            eps2_vs_c7=eps2_raw, eps2_norm_vs_c7=eps2_norm, one_minus_r_vs_c7=omr,
        )
        conv_summary[short] = {
            "na": int(r["na"]), "n": int(r["n"]),
            "gsolve_s": float(r["gsolve_s"]), "post_gpu_s": float(r["post_gpu_s"]),
            "wall_s": float(r["wall_s"]), "vram_mb": float(r["vram_mb"]),
            "eps2_vs_c7": eps2_raw, "eps2_norm_vs_c7": eps2_norm, "one_minus_r_vs_c7": omr,
        }
        print(f"[STEREO_CONV] {short}: na={r['na']:3d} n={r['n']:5d} gsolve={r['gsolve_s']:.4f}s "
              f"post_gpu={r['post_gpu_s']:.4f}s eps2_vs_C7={eps2_raw:.4f} eps2_norm={eps2_norm:.4f} 1-r={omr:.4e}", flush=True)
    (STEREO_DIR / "convergence_metrics.json").write_text(json.dumps(conv_summary, indent=2))


def analytical_matvec_flops_bytes(kernel, na, lmax, mean_leff, nrhs, pairs_kept, n_r, n_th):
    """Exact algorithmic FLOPs and DRAM streaming/L2 bytes per multi-RHS matvec call."""
    L = int(round(mean_leff)) if mean_leff > 0 else lmax
    L_full = lmax
    q = (L + 1) ** 2
    q_full = (L_full + 1) ** 2
    d_cnt = (L + 1) * (2 * L + 1) * (2 * L + 3) // 3
    g_cnt = (L + 1) ** 2 + 2 * sum((L - m + 1) ** 2 for m in range(1, L + 1))

    if kernel == "k1_tiled_gaunt":
        flops_per_pair = (8.0 * q_full * q_full * nrhs) + (5.0 * q_full * q_full * (L_full + 1))
        bytes_per_pair = 16.0 * q_full * q_full + 8.0 * q_full * nrhs + 4.0 * q_full * q_full * 2.0
        flops_mv = pairs_kept * flops_per_pair
        bytes_stream = pairs_kept * bytes_per_pair
        bytes_l2 = bytes_stream
        peak_compute = HW_PEAK_FP32_GFLOPS
    elif kernel == "k0_fp64_axial":
        flops_per_pair = nrhs * (8.0 * d_cnt + 8.0 * g_cnt + 14.0 * q)
        bytes_per_pair = 32.0 + 16.0 * q * nrhs + 8.0 * d_cnt + 16.0 * g_cnt
        flops_mv = pairs_kept * flops_per_pair
        bytes_stream = pairs_kept * bytes_per_pair
        bytes_l2 = (2.0 * na * q * nrhs * 16.0) + (pairs_kept * 32.0) + (n_th * d_cnt * 8.0) + (n_r * g_cnt * 16.0)
        peak_compute = HW_PEAK_FP64_GFLOPS
    elif kernel == "k2_axial_onthefly":
        flops_per_pair = nrhs * (8.0 * d_cnt + 8.0 * g_cnt + 14.0 * q) + (12.0 * d_cnt + 8.0 * g_cnt)
        bytes_per_pair = 20.0 + 8.0 * q * nrhs
        flops_mv = pairs_kept * flops_per_pair
        bytes_stream = pairs_kept * bytes_per_pair
        bytes_l2 = (2.0 * na * q * nrhs * 8.0) + (pairs_kept * 20.0)
        peak_compute = HW_PEAK_FP32_GFLOPS
    else:
        flops_per_pair = nrhs * (8.0 * d_cnt + 8.0 * g_cnt + 14.0 * q)
        bytes_per_pair = 20.0 + 8.0 * q * nrhs + 4.0 * d_cnt + 8.0 * g_cnt
        flops_mv = pairs_kept * flops_per_pair
        bytes_stream = pairs_kept * bytes_per_pair
        bytes_l2 = (2.0 * na * q * nrhs * 8.0) + (pairs_kept * 20.0) + (n_th * d_cnt * 4.0) + (n_r * g_cnt * 8.0)
        peak_compute = HW_PEAK_FP32_GFLOPS

    return flops_mv, bytes_stream, bytes_l2, peak_compute


def run_suite_5(force=False):
    suite = "M3_5_stats_roofline"

    headline_jobs = [
        ("C3_cu111_r95",     "stereo", "BEST_P3_gpuPost_cachedPH", ENV_BEST_P3,       1e-3, 60),
        ("C6_cu111_r120",    "stereo", "BEST_P3_gpuPost_cachedPH", ENV_BEST_P3,       1e-3, 60),
        ("C7_cu111_r140",    "stereo", "BEST_P3_gpuPost_cachedPH", ENV_BEST_P3,       1e-3, 60),
        ("C8_cu111_r165",    "polar",  "BEST_P3_gpuPost_cachedPH", ENV_BEST_P3,       1e-3, 60),
        ("H2_cu111_e500_r95","polar",  "K5_combo_P3_ord2",         ENV_BEST_P3,       1e-3, 60),
        ("M3_srtio3_001_r90","polar",  "K5_combo_P3_ord2",         ENV_BEST_P3,       1e-3, 60),
        ("S2_ir111_e26_r90", "polar",  "BEST_P2_core8",            ENV_BEST_P2_CORE8, 1e-3, 120),
    ]
    stats_rows = []
    for cid, sc, cfg_name, envx, tol, cap in headline_jobs:
        prime_phagen_cache(cid)
        run_job("_warmup", cid, sc, cfg_name, "gmres", env_extra=envx,
                tol=tol, cap=cap, phagen_cache=True, force=force)
        rep_rows = []
        for rep in range(1, 6):
            rr = run_job(suite, cid, sc, cfg_name, "gmres", env_extra=envx,
                         tol=tol, cap=cap, phagen_cache=True, force=force, subtag=f"rep{rep}")
            rep_rows.append(rr)
        gs = np.array([float(x["gsolve_s"]) for x in rep_rows])
        ws = np.array([float(x["wall_s"]) for x in rep_rows])
        pg = np.array([float(x["post_gpu_s"]) for x in rep_rows])
        sp = np.array([float(x["spec_s"]) for x in rep_rows])
        vr = np.array([float(x["vram_mb"]) for x in rep_rows])
        stats_rows.append({
            "case": cid,
            "scan": sc,
            "config": cfg_name,
            "na": int(rep_rows[0]["na"]),
            "n": int(rep_rows[0]["n"]),
            "n_reps": len(rep_rows),
            "median_gsolve_s": round(float(np.median(gs)), 5),
            "iqr_gsolve_s": round(float(np.percentile(gs, 75) - np.percentile(gs, 25)), 5),
            "min_gsolve_s": round(float(np.min(gs)), 5),
            "max_gsolve_s": round(float(np.max(gs)), 5),
            "median_wall_s": round(float(np.median(ws)), 5),
            "iqr_wall_s": round(float(np.percentile(ws, 75) - np.percentile(ws, 25)), 5),
            "min_wall_s": round(float(np.min(ws)), 5),
            "max_wall_s": round(float(np.max(ws)), 5),
            "median_post_gpu_s": round(float(np.median(pg)), 5),
            "median_spec_s": round(float(np.median(sp)), 5),
            "eps_2": "",
            "vram_mb": round(float(np.median(vr)), 1),
        })

    roof_specs = [
        ("K0_fp64_axial",   {"MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k0_fp64_axial",     "MSSPEC_GPU_GMRES_PREC": "fp64", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0}),
        ("K1_tiled_gaunt",  {"MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k1_tiled_gaunt",    "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0}),
        ("K2_axial_otf",    {"MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k2_axial_onthefly", "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0}),
        ("K3_axial_cached", {"MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",   "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0}),
        ("K5_combo",        {"MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",     "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2", "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_POST": 1, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0}),
    ]
    roof_rows = []
    for cid in ["C3_cu111_r95", "C6_cu111_r120"]:
        prime_phagen_cache(cid)
        for klabel, envx in roof_specs:
            rr = run_job(suite, cid, "polar", f"roof_{klabel}", "gmres", env_extra=envx,
                         tol=1e-3, cap=60, phagen_cache=True, timeout=240, force=force)
            if rr["status"] != "ok" or int(rr["n_matvec"]) <= 0 or float(rr["gpu_matvec_s"]) <= 0:
                continue
            na = int(rr["na"])
            lmax = int(rr["lmax"]) or 10
            q = (lmax + 1) ** 2
            n = int(rr["n"])
            nrhs = int(rr["nrhs"])
            nmv = int(rr["n_matvec"])
            mv_s = float(rr["gpu_matvec_s"])
            ms_mv = 1000.0 * mv_s / nmv
            pk = int(rr["pairs_kept"]) or (na * (na - 1))
            pt = int(rr["pairs_total"]) or (na * (na - 1))
            leff = float(rr["mean_leff"]) or float(lmax)
            n_r = int(rr["n_r"])
            n_th = int(rr["n_th"])
            flops_mv, bytes_stream, bytes_l2, peak_c = analytical_matvec_flops_bytes(
                rr["kernel"], na, lmax, leff, nrhs, pk, n_r, n_th
            )
            flops_full, _, _, _ = analytical_matvec_flops_bytes(
                "k3_axial_cached", na, lmax, float(lmax), nrhs, pt, n_r, n_th
            )
            sec_per_mv = mv_s / nmv
            ai_stream = flops_mv / bytes_stream
            ai_l2 = flops_mv / bytes_l2
            ach_gflops = (flops_mv / sec_per_mv) / 1e9
            eff_gflops = (flops_full / sec_per_mv) / 1e9
            ach_bw_stream = (bytes_stream / sec_per_mv) / 1e9
            ach_bw_l2 = (bytes_l2 / sec_per_mv) / 1e9
            ceil_stream = min(peak_c, HW_PEAK_BW_GBS * ai_stream)
            ceil_l2 = min(peak_c, HW_PEAK_BW_GBS * ai_l2)
            ridge = peak_c / HW_PEAK_BW_GBS
            regime = "compute_bound_fp64" if rr["kernel"] == "k0_fp64_axial" else (
                "latency_otf_bound" if rr["kernel"] == "k2_axial_onthefly" else (
                    "dram_bw_bound" if ai_stream < ridge else "compute_bound_fp32"
                )
            )
            roof_rows.append({
                "case": cid,
                "kernel_label": klabel,
                "kernel": rr["kernel"],
                "na": na, "lmax": lmax, "q": q, "n": n, "nrhs": nrhs,
                "pairs_kept": pk, "pairs_total": pt, "mean_leff": leff,
                "total_matvecs": nmv, "mv_time_s": round(mv_s, 6), "ms_per_mv": round(ms_mv, 4),
                "flops_per_mv": round(flops_mv, 1),
                "bytes_stream_per_mv": round(bytes_stream, 1),
                "bytes_l2_per_mv": round(bytes_l2, 1),
                "ai_stream_flop_per_byte": round(ai_stream, 3),
                "ai_l2_flop_per_byte": round(ai_l2, 3),
                "achieved_gflops": round(ach_gflops, 2),
                "effective_full_gflops": round(eff_gflops, 2),
                "achieved_bw_stream_gbs": round(ach_bw_stream, 2),
                "achieved_bw_l2_gbs": round(ach_bw_l2, 2),
                "peak_fp32_gflops": HW_PEAK_FP32_GFLOPS,
                "peak_fp64_gflops": HW_PEAK_FP64_GFLOPS,
                "peak_bw_gbs": HW_PEAK_BW_GBS,
                "roofline_ceiling_stream_gflops": round(ceil_stream, 2),
                "roofline_ceiling_l2_gflops": round(ceil_l2, 2),
                "pct_of_l2_ceiling": round(100.0 * ach_gflops / max(ceil_l2, 1e-6), 2),
                "bound_regime": regime,
            })

    (OUT_ROOT / "stats_summary_raw.json").write_text(json.dumps(stats_rows, indent=2))
    if roof_rows:
        rfields = list(roof_rows[0].keys())
        with open(OUT_ROOT / "roofline.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rfields)
            w.writeheader()
            w.writerows(roof_rows)
        print(f"\nSaved {len(roof_rows)} roofline rows to {OUT_ROOT / 'roofline.csv'}", flush=True)


def load_cs(npz_path):
    d = np.load(npz_path)
    return np.asarray(d["cs"], dtype=np.float64) if "cs" in d else None


def compute_all_accuracy():
    rows = []
    row_paths = {}
    for rp in sorted(OUT_ROOT.glob("M3_*/*/*/*/row.json")):
        r = json.loads(rp.read_text())
        rows.append(r)
        row_paths[id(r)] = rp

    refs = {}
    for r in rows:
        if r["status"] != "ok":
            continue
        if r["config"] == "cpu_lu":
            refs[(r["case"], r["scan"])] = (r, row_paths[id(r)].parent / "result.npz")
    for r in rows:
        if r["status"] != "ok":
            continue
        if r["config"] == "mp32_ref_tol4" and (r["case"], r["scan"]) not in refs:
            refs[(r["case"], r["scan"])] = (r, row_paths[id(r)].parent / "result.npz")

    for r in rows:
        if r["status"] != "ok":
            continue
        ref_entry = refs.get((r["case"], r["scan"]))
        if not ref_entry:
            continue
        ref_r, ref_npz = ref_entry
        r["ref_type"] = ref_r["config"]
        cur_npz = row_paths[id(r)].parent / "result.npz"
        if cur_npz == ref_npz:
            r["eps_2"] = 0.0
            r["eps_inf"] = 0.0
            r["max_abs_diff"] = 0.0
            r["one_minus_r"] = 0.0
        elif cur_npz.exists() and ref_npz.exists():
            c_cs, rc_cs = load_cs(cur_npz), load_cs(ref_npz)
            if c_cs is not None and rc_cs is not None and c_cs.shape == rc_cs.shape:
                diff = np.abs(c_cs - rc_cs)
                r["eps_2"] = float(np.linalg.norm(c_cs - rc_cs) / np.linalg.norm(rc_cs))
                r["eps_inf"] = float(np.max(diff) / np.max(np.abs(rc_cs)))
                r["max_abs_diff"] = float(np.max(diff))
                r["one_minus_r"] = float(1.0 - np.corrcoef(c_cs, rc_cs)[0, 1])
        row_paths[id(r)].write_text(json.dumps(r, indent=2))

    main_rows = [r for r in rows if not re.search(r"_rep\d+$", row_paths[id(r)].parent.name)]
    main_rows.sort(key=lambda x: (x["suite"], x["case"], x["scan"], x["config"]))
    with open(OUT_ROOT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(main_rows)
    (OUT_ROOT / "summary.json").write_text(json.dumps(main_rows, indent=2))
    print(f"\nSaved {len(main_rows)} rows to {OUT_ROOT / 'summary.csv'} and summary.json", flush=True)

    raw_stats_p = OUT_ROOT / "stats_summary_raw.json"
    if raw_stats_p.exists():
        srows = json.loads(raw_stats_p.read_text())
        for sr in srows:
            rep1_p = OUT_ROOT / "M3_5_stats_roofline" / sr["case"] / sr["scan"] / f"{sr['config']}_rep1" / "row.json"
            if rep1_p.exists():
                rr = json.loads(rep1_p.read_text())
                sr["eps_2"] = rr.get("eps_2", "")
        sfields = list(srows[0].keys())
        with open(OUT_ROOT / "stats_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sfields)
            w.writeheader()
            w.writerows(srows)
        print(f"Saved {len(srows)} headline repeat rows to {OUT_ROOT / 'stats_summary.csv'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--suite", choices=["1", "2", "3", "4", "5", "all"], default="all")
    args = ap.parse_args()
    if args.suite in ("1", "all"):
        run_suite_1(force=args.force)
    if args.suite in ("2", "all"):
        run_suite_2(force=args.force)
    if args.suite in ("3", "all"):
        run_suite_3(force=args.force)
    if args.suite in ("4", "all"):
        run_suite_4(force=args.force)
    if args.suite in ("5", "all"):
        run_suite_5(force=args.force)
    compute_all_accuracy()


if __name__ == "__main__":
    main()
