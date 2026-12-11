#!/usr/bin/env python3
"""Milestone 2 sequential ablation benchmark suite for GPU matrix-free GMRES.

Suites:
  A_kernel_ladder      : K0..K5 + CPU LU / CPU GMRES across C1, C3, C6, C7, S4 (polar + C3/C6 stereo)
  B_precond_showdown   : P0..P3 + CPU GMRES across strong scatterers S1..S3 and C3, C6
  C_subspace_graph_ws  : Block GMRES, CUDA Graphs, and 5-energy Warm-Start sweeps

Usage:
  python benchmarks/m2_ablation.py [--force] [--suite A|B|C]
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
OUT_ROOT = ROOT / "results" / "m2"
WORK_TMP = ROOT / ".work" / "tmp"
WORK_MPL = ROOT / ".work" / "mpl"
WORK_TMP.mkdir(parents=True, exist_ok=True)
WORK_MPL.mkdir(parents=True, exist_ok=True)

CASES = {
    "C1_cu111_r45":     {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 4.5,  "ke": 150.0, "level": "3p", "rattle": 0.0},
    "C2_cu111_r75":     {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 7.5,  "ke": 150.0, "level": "3p", "rattle": 0.0},
    "C3_cu111_r95":     {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 9.5,  "ke": 150.0, "level": "3p", "rattle": 0.0},
    "C5_w110_r65":      {"formula": "W",  "structure": "bcc", "a": 3.165, "emitter": "W",  "hkl": [1, 1, 0], "radius": 6.5,  "ke": 100.0, "level": "4f", "rattle": 0.0},
    "C6_cu111_r120":    {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 12.0, "ke": 150.0, "level": "3p", "rattle": 0.0},
    "C7_cu111_r140":    {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 14.0, "ke": 150.0, "level": "3p", "rattle": 0.0},
    "S1_w110_e6_r80":   {"formula": "W",  "structure": "bcc", "a": 3.165, "emitter": "W",  "hkl": [1, 1, 0], "radius": 8.0,  "ke": 6.0,   "level": "4f", "rattle": 0.0},
    "S2_ir111_e26_r90": {"formula": "Ir", "structure": "fcc", "a": 3.839, "emitter": "Ir", "hkl": [1, 1, 1], "radius": 9.0,  "ke": 26.0,  "level": "4f", "rattle": 0.0},
    "S3_rh111_e27_r90": {"formula": "Rh", "structure": "fcc", "a": 3.803, "emitter": "Rh", "hkl": [1, 1, 1], "radius": 9.0,  "ke": 27.0,  "level": "3d", "rattle": 0.0},
    "S4_cu111_rattled": {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 9.5,  "ke": 150.0, "level": "3p", "rattle": 0.08},
}

FIELDS = [
    "suite", "case", "scan", "method", "natoms", "n", "nrhs",
    "phagen_s", "tree_setup_s", "gpu_setup_s", "gpu_solve_s",
    "gpu_matvec_s", "gpu_precond_s", "gpu_ortho_s", "post_s", "wall_s",
    "peak_rss_mib", "gpu_vram_delta_mib", "gpu_vram_info_mib",
    "iters_max", "n_matvec", "pairs_kept", "pairs_tot", "mean_leff",
    "k4_grps", "k4_cov", "block", "graph", "ws_used",
    "tol", "cap", "restart",
    "ref_method", "eps_2", "max_d", "one_minus_r",
    "status", "load1m",
]

WORKER = r"""
import json, math, os, resource, sys, time
import numpy as np

soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))

from ase.build import bulk
cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg['src'])
from msspec.calculator import MSSPEC

def build_cluster(c):
    cell = bulk(c['formula'], crystalstructure=c['structure'], a=c['a'], cubic=True)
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
    if float(c.get('rattle', 0.0)) > 0.0:
        rng = np.random.default_rng(42)
        pos = cluster.positions.copy()
        disp = rng.normal(0.0, float(c['rattle']), size=pos.shape)
        disp[cluster.absorber] = 0.0
        cluster.positions = pos + disp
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
orig_run_phagen = calc.run_phagen
def timed_phagen():
    tp0 = time.perf_counter()
    res = orig_run_phagen()
    phagen_calls.append(time.perf_counter() - tp0)
    return res
calc.run_phagen = timed_phagen

spec_calls = []
orig_run_spec = calc.run_spec
def timed_spec(malloc={}):
    ts0 = time.perf_counter()
    res = orig_run_spec(malloc=malloc)
    spec_calls.append((time.perf_counter() - ts0, float(calc.resources.get('spec_time', 0.0))))
    return res
calc.run_spec = timed_spec

energies = cfg['energies']
malloc = {'NPH_M': 200000, 'NDIM_M': 400000}
save_dict = {"natoms": natoms}
per_energy_timings = []

try:
    for idx, ke in enumerate(energies):
        ph0 = len(phagen_calls)
        sp0 = len(spec_calls)
        tw0 = time.perf_counter()
        if cfg['scan'] == 'stereo':
            data = calc.get_theta_phi_scan(
                level=c['level'],
                theta=np.linspace(0, 90, 46),
                phi=np.linspace(0, 360, 181),
                kinetic_energy=float(ke),
                malloc=malloc,
            )
            ds = data.get_last_dset()
            save_dict[f"theta_{idx}"] = np.asarray(ds.theta)
            save_dict[f"phi_{idx}"] = np.asarray(ds.phi)
        else:
            data = calc.get_theta_scan(
                level=c['level'],
                theta=np.linspace(-90, 89, 180),
                phi=0.0,
                kinetic_energy=float(ke),
                malloc=malloc,
            )
            ds = data.get_last_dset()
            save_dict[f"theta_{idx}"] = np.asarray(ds.theta)
        e_wall = time.perf_counter() - tw0
        e_ph = float(sum(phagen_calls[ph0:]))
        e_sp = float(sum(x[0] for x in spec_calls[sp0:]))
        save_dict[f"cs_{idx}"] = np.asarray(ds.cross_section)
        per_energy_timings.append({
            "idx": idx, "ke": float(ke), "wall_s": e_wall,
            "phagen_s": e_ph, "spec_s": e_sp,
        })
        print(f"PY_ENERGY_TIMING idx={idx} ke={float(ke):.1f} wall_s={e_wall:.6f} phagen_s={e_ph:.6f} spec_s={e_sp:.6f}", flush=True)
finally:
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"PY_WORKER_DONE natoms={natoms} rss_mib={rss_mib:.3f}", flush=True)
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


def parse_kv_line(line):
    out = {}
    for m in re.finditer(r"([A-Za-z0-9_]+)=([^\s]+)", line):
        out[m.group(1)] = m.group(2)
    return out


def parse_fortran_and_gpu_logs(txt, expected_energies=1):
    gm_lines = [l for l in txt.splitlines() if "GPU_GMRES " in l]
    ms_timings = []
    for l in txt.splitlines():
        if "MSSPEC_TIMING" in l and "=" in l:
            rhs_part = l.split("=", 1)[1].strip().split()
            if len(rhs_part) >= 5:
                ms_timings.append({
                    "je": int(float(rhs_part[0])),
                    "tree_setup_s": float(rhs_part[1]),
                    "ms_solve_s": float(rhs_part[2]),
                    "n": int(float(rhs_part[3])),
                    "na": int(float(rhs_part[4])),
                })
    cpu_iters = []
    for l in txt.splitlines():
        if "TREE_GMRES iterations,rhs=" in l and "=" in l:
            parts = l.split("=", 1)[1].strip().split()
            if len(parts) >= 2:
                cpu_iters.append(int(float(parts[0])))
    status_lines = [l for l in txt.splitlines() if "MSSPEC_SOLVER_STATUS" in l]
    py_energy = []
    for l in txt.splitlines():
        if l.startswith("PY_ENERGY_TIMING "):
            kv = parse_kv_line(l)
            py_energy.append({k: float(v) for k, v in kv.items()})
    py_done = {}
    for l in txt.splitlines():
        if l.startswith("PY_WORKER_DONE "):
            kv = parse_kv_line(l)
            py_done = {k: float(v) for k, v in kv.items()}
    return {
        "gm": [parse_kv_line(l) for l in gm_lines],
        "ms": ms_timings,
        "cpu_iters": cpu_iters,
        "status_lines": status_lines,
        "py_energy": py_energy,
        "py_done": py_done,
    }


def make_empty_row(suite, case_id, scan, method, tol, cap, restart, load1m):
    r = {k: "" for k in FIELDS}
    r.update({
        "suite": suite, "case": case_id, "scan": scan, "method": method,
        "natoms": 0, "n": 0, "nrhs": 0,
        "phagen_s": 0.0, "tree_setup_s": 0.0, "gpu_setup_s": 0.0, "gpu_solve_s": 0.0,
        "gpu_matvec_s": 0.0, "gpu_precond_s": 0.0, "gpu_ortho_s": 0.0, "post_s": 0.0, "wall_s": 0.0,
        "peak_rss_mib": 0.0, "gpu_vram_delta_mib": 0.0, "gpu_vram_info_mib": 0.0,
        "iters_max": 0, "n_matvec": 0, "pairs_kept": 0, "pairs_tot": 0, "mean_leff": 0.0,
        "k4_grps": 0, "k4_cov": 0.0, "block": 0, "graph": 0, "ws_used": 0,
        "tol": tol, "cap": cap, "restart": restart,
        "ref_method": "", "eps_2": "", "max_d": "", "one_minus_r": "",
        "status": "pending", "load1m": round(load1m, 3),
    })
    return r


def run_job(suite, case_id, scan, method, alg, env_extra=None, tol=1e-3, cap=60, restart=6,
            energies=None, timeout=300, force=False):
    run_dir = OUT_ROOT / suite / case_id / scan / method
    row_path = run_dir / "row.json"
    res_path = run_dir / "result.npz"

    if not energies and row_path.exists() and not force:
        return json.loads(row_path.read_text())

    if energies:
        e_rows_exist = all(
            (OUT_ROOT / suite / case_id / f"polar_e{int(round(e))}" / method / "row.json").exists()
            for e in energies
        )
        if row_path.exists() and e_rows_exist and not force:
            rows = [json.loads((OUT_ROOT / suite / case_id / f"polar_e{int(round(e))}" / method / "row.json").read_text())
                    for e in energies]
            rows.append(json.loads(row_path.read_text()))
            return rows

    run_dir.mkdir(parents=True, exist_ok=True)
    case_spec = CASES[case_id]
    e_list = list(energies) if energies else [float(case_spec["ke"])]

    # Wait briefly if system load is elevated before timing
    load1m = os.getloadavg()[0]
    waited = 0
    while load1m > 2.2 and waited < 20:
        time.sleep(2.0)
        waited += 2
        load1m = os.getloadavg()[0]

    cfg = {
        "src": str(SRC),
        "case_spec": case_spec,
        "alg": alg,
        "folder": str(ROOT / ".work" / "m2_calc" / suite / case_id / scan / method),
        "out": str(res_path),
        "tol": tol,
        "cap": cap,
        "restart": restart,
        "scan": "stereo" if scan == "stereo" else "polar",
        "energies": e_list,
    }
    Path(cfg["folder"]).parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(cfg["folder"], ignore_errors=True)

    env = os.environ.copy()
    env["TMPDIR"] = str(WORK_TMP)
    env["MPLCONFIGDIR"] = str(WORK_MPL)
    # Remove any leaked MSSPEC_* env vars so each run starts clean
    for k in list(env.keys()):
        if k.startswith("MSSPEC_"):
            del env[k]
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
        out_b = ex.stdout.decode(errors="replace") if isinstance(ex.stdout, bytes) else (ex.stdout or "")
        err_b = ex.stderr.decode(errors="replace") if isinstance(ex.stderr, bytes) else (ex.stderr or "")
        txt = out_b + "\n" + err_b
    wall_total = time.perf_counter() - t0
    stop_flag[0] = True
    th.join(timeout=1.0)
    vram_delta = max(0.0, peak_vram[0] - base_vram)

    (run_dir / "worker.log").write_text(txt)
    parsed = parse_fortran_and_gpu_logs(txt, len(e_list))

    rss = float(parsed["py_done"].get("rss_mib", 0.0))
    natoms = int(parsed["py_done"].get("natoms", 0))
    none_avail = any("none_available" in l for l in parsed["status_lines"])
    status = "timeout" if timed_out else ("not_converged" if (none_avail or rc != 0) else "ok")

    if len(e_list) == 1:
        r = make_empty_row(suite, case_id, scan, method, tol, cap, restart, load1m)
        pe = parsed["py_energy"][0] if parsed["py_energy"] else {}
        ms = parsed["ms"][0] if parsed["ms"] else {}
        gm = parsed["gm"][0] if parsed["gm"] else {}

        r["natoms"] = natoms or int(ms.get("na", gm.get("na", 0)))
        r["n"] = int(ms.get("n", gm.get("n", 0)))
        r["nrhs"] = int(gm.get("nrhs", 0)) if gm else (6 if case_spec["level"].endswith("p") else (14 if case_spec["level"].endswith("f") else (10 if case_spec["level"].endswith("d") else 2)))
        r["phagen_s"] = round(float(pe.get("phagen_s", 0.0)), 6)
        r["tree_setup_s"] = round(float(ms.get("tree_setup_s", 0.0)), 6)
        ms_solve = float(ms.get("ms_solve_s", 0.0))
        if gm:
            r["gpu_setup_s"] = round(float(gm.get("setup_s", 0.0)), 6)
            r["gpu_solve_s"] = round(float(gm.get("solve_s", 0.0)), 6)
            r["gpu_matvec_s"] = round(float(gm.get("matvec_s", 0.0)), 6)
            r["gpu_precond_s"] = round(float(gm.get("precond_s", 0.0)), 6)
            r["gpu_ortho_s"] = round(float(gm.get("ortho_s", 0.0)), 6)
            r["iters_max"] = int(gm.get("iters_max", 0))
            r["n_matvec"] = int(gm.get("n_matvec", 0))
            r["gpu_vram_info_mib"] = float(gm.get("vram_mb", 0.0))
            r["pairs_kept"] = int(gm.get("pairs_kept", 0))
            r["pairs_tot"] = int(gm.get("pairs_tot", 0))
            r["mean_leff"] = float(gm.get("mean_leff", 0.0))
            r["k4_grps"] = int(gm.get("k4_grps", 0))
            r["k4_cov"] = float(gm.get("k4_cov", 0.0))
            r["block"] = int(gm.get("block", 0))
            r["graph"] = int(gm.get("graph", 0))
            r["ws_used"] = int(gm.get("ws_used", 0))
        elif parsed["cpu_iters"]:
            r["iters_max"] = max(parsed["cpu_iters"])
            r["n_matvec"] = sum(parsed["cpu_iters"])
            r["gpu_solve_s"] = round(ms_solve, 6)
        elif alg == "inversion":
            r["gpu_solve_s"] = round(float(pe.get("spec_s", 0.0)), 6)

        if alg == "gmres":
            post_s = max(0.0, wall_total - r["phagen_s"] - r["tree_setup_s"] - max(ms_solve, r["gpu_setup_s"] + r["gpu_solve_s"]))
        else:
            post_s = max(0.0, wall_total - r["phagen_s"] - float(pe.get("spec_s", 0.0)))

        r["post_s"] = round(post_s, 6)
        r["wall_s"] = round(wall_total, 6)
        r["peak_rss_mib"] = round(rss, 3)
        r["gpu_vram_delta_mib"] = round(vram_delta, 1)
        r["status"] = status
        row_path.write_text(json.dumps(r, indent=2))
        print(f"[{suite:19s}] {case_id:16s} {scan:6s} {method:21s} status={status:13s} n={r['n']:5d} it={r['iters_max']:3d} nmv={r['n_matvec']:3d} solve={r['gpu_solve_s']:7.4f}s wall={r['wall_s']:7.3f}s", flush=True)
        return r
    else:
        # Multi-energy single-process sweep
        npz = np.load(res_path) if res_path.exists() else None
        rows = []
        for idx, ke in enumerate(e_list):
            escan = f"polar_e{int(round(ke))}"
            edir = OUT_ROOT / suite / case_id / escan / method
            edir.mkdir(parents=True, exist_ok=True)
            erow = make_empty_row(suite, case_id, escan, method, tol, cap, restart, load1m)
            pe = parsed["py_energy"][idx] if idx < len(parsed["py_energy"]) else {}
            ms = parsed["ms"][idx] if idx < len(parsed["ms"]) else {}
            gm = parsed["gm"][idx] if idx < len(parsed["gm"]) else {}

            erow["natoms"] = natoms or int(ms.get("na", gm.get("na", 0)))
            erow["n"] = int(ms.get("n", gm.get("n", 0)))
            erow["nrhs"] = int(gm.get("nrhs", 6)) if gm else 6
            erow["phagen_s"] = round(float(pe.get("phagen_s", 0.0)), 6)
            erow["tree_setup_s"] = round(float(ms.get("tree_setup_s", 0.0)), 6)
            ms_solve = float(ms.get("ms_solve_s", 0.0))
            ewall = float(pe.get("wall_s", 0.0))
            if gm:
                erow["gpu_setup_s"] = round(float(gm.get("setup_s", 0.0)), 6)
                erow["gpu_solve_s"] = round(float(gm.get("solve_s", 0.0)), 6)
                erow["gpu_matvec_s"] = round(float(gm.get("matvec_s", 0.0)), 6)
                erow["gpu_precond_s"] = round(float(gm.get("precond_s", 0.0)), 6)
                erow["gpu_ortho_s"] = round(float(gm.get("ortho_s", 0.0)), 6)
                erow["iters_max"] = int(gm.get("iters_max", 0))
                erow["n_matvec"] = int(gm.get("n_matvec", 0))
                erow["gpu_vram_info_mib"] = float(gm.get("vram_mb", 0.0))
                erow["pairs_kept"] = int(gm.get("pairs_kept", 0))
                erow["pairs_tot"] = int(gm.get("pairs_tot", 0))
                erow["mean_leff"] = float(gm.get("mean_leff", 0.0))
                erow["ws_used"] = int(gm.get("ws_used", 0))
                erow["post_s"] = round(max(0.0, ewall - erow["phagen_s"] - erow["tree_setup_s"] - max(ms_solve, erow["gpu_setup_s"] + erow["gpu_solve_s"])), 6)
            else:
                erow["gpu_solve_s"] = round(float(pe.get("spec_s", 0.0)), 6)
                erow["post_s"] = round(max(0.0, ewall - erow["phagen_s"] - float(pe.get("spec_s", 0.0))), 6)
            erow["wall_s"] = round(ewall, 6)
            erow["peak_rss_mib"] = round(rss, 3)
            erow["gpu_vram_delta_mib"] = round(vram_delta, 1)
            erow["status"] = status
            if npz is not None and f"cs_{idx}" in npz:
                np.savez(edir / "result.npz", cs=npz[f"cs_{idx}"], theta=npz[f"theta_{idx}"])
            (edir / "row.json").write_text(json.dumps(erow, indent=2))
            rows.append(erow)

        # Aggregate sweep row
        agg = make_empty_row(suite, case_id, scan, method, tol, cap, restart, load1m)
        agg["natoms"] = rows[0]["natoms"] if rows else natoms
        agg["n"] = max((x["n"] for x in rows), default=0)
        agg["nrhs"] = rows[0]["nrhs"] if rows else 6
        for k in ["phagen_s", "tree_setup_s", "gpu_setup_s", "gpu_solve_s", "gpu_matvec_s", "gpu_precond_s", "gpu_ortho_s", "post_s"]:
            agg[k] = round(sum(float(x[k]) for x in rows), 6)
        agg["wall_s"] = round(wall_total, 6)
        agg["peak_rss_mib"] = round(rss, 3)
        agg["gpu_vram_delta_mib"] = round(vram_delta, 1)
        agg["gpu_vram_info_mib"] = max((float(x["gpu_vram_info_mib"]) for x in rows), default=0.0)
        agg["iters_max"] = sum(int(x["iters_max"]) for x in rows)
        agg["n_matvec"] = sum(int(x["n_matvec"]) for x in rows)
        agg["ws_used"] = sum(int(x["ws_used"]) for x in rows)
        agg["status"] = status
        row_path.write_text(json.dumps(agg, indent=2))
        it_list = [x["iters_max"] for x in rows]
        ws_list = [x["ws_used"] for x in rows]
        print(f"[{suite:19s}] {case_id:16s} {scan:6s} {method:21s} status={status:13s} iters={it_list} ws={ws_list} solve_sum={agg['gpu_solve_s']:.4f}s wall={agg['wall_s']:.3f}s", flush=True)
        rows.append(agg)
        return rows


def run_suite_a(force=False):
    rows = []
    # References
    for c in ["C1_cu111_r45", "C3_cu111_r95", "S4_cu111_rattled"]:
        rows.append(run_job("A_kernel_ladder", c, "polar", "cpu_lu", "inversion", force=force))
    rows.append(run_job("A_kernel_ladder", "C3_cu111_r95", "stereo", "cpu_lu", "inversion", force=force))

    for c in ["C6_cu111_r120", "C7_cu111_r140"]:
        rows.append(run_job("A_kernel_ladder", c, "polar", "gpu_k3_mp32_ref_tol4", "gmres",
                            env_extra={"MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                                       "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_PREC": "mp32_ref"},
                            tol=1e-4, cap=60, restart=6, force=force))
    rows.append(run_job("A_kernel_ladder", "C6_cu111_r120", "stereo", "gpu_k3_mp32_ref_tol4", "gmres",
                        env_extra={"MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                                   "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_PREC": "mp32_ref"},
                        tol=1e-4, cap=60, restart=6, force=force))

    for c in ["C1_cu111_r45", "C3_cu111_r95", "C6_cu111_r120", "S4_cu111_rattled"]:
        rows.append(run_job("A_kernel_ladder", c, "polar", "cpu_gmres", "gmres",
                            env_extra={"MSSPEC_GPU_GMRES": 0},
                            tol=1e-3, cap=60, restart=6, timeout=300, force=force))

    base_env = {"MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu"}
    specs = [
        ("K0",            ["C1_cu111_r45", "C3_cu111_r95", "S4_cu111_rattled"], ["polar"],
         {**base_env, "MSSPEC_GPU_GMRES_KERNEL": "k0_fp64_axial", "MSSPEC_GPU_GMRES_PREC": "fp64"}),
        ("K1",            ["C1_cu111_r45", "C3_cu111_r95"], ["polar"],
         {**base_env, "MSSPEC_GPU_GMRES_KERNEL": "k1_tiled_gaunt", "MSSPEC_GPU_GMRES_PREC": "mp32"}),
        ("K2",            ["C1_cu111_r45", "C3_cu111_r95", "C6_cu111_r120", "S4_cu111_rattled"], ["polar"],
         {**base_env, "MSSPEC_GPU_GMRES_KERNEL": "k2_axial_onthefly", "MSSPEC_GPU_GMRES_PREC": "mp32"}),
        ("K3_v3",         ["C1_cu111_r45", "C3_cu111_r95", "C6_cu111_r120", "C7_cu111_r140", "S4_cu111_rattled"], ["polar"],
         {**base_env, "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached", "MSSPEC_GPU_GMRES_PREC": "mp32"}),
        ("K3_v3",         ["C3_cu111_r95", "C6_cu111_r120"], ["stereo"],
         {**base_env, "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached", "MSSPEC_GPU_GMRES_PREC": "mp32"}),
        ("K4_fp32",       ["C1_cu111_r45", "C3_cu111_r95", "C6_cu111_r120", "C7_cu111_r140", "S4_cu111_rattled"], ["polar"],
         {**base_env, "MSSPEC_GPU_GMRES_KERNEL": "k4_disp_fp32", "MSSPEC_GPU_GMRES_PREC": "mp32"}),
        ("K4_tf32",       ["C1_cu111_r45", "C3_cu111_r95", "C6_cu111_r120", "C7_cu111_r140", "S4_cu111_rattled"], ["polar"],
         {**base_env, "MSSPEC_GPU_GMRES_KERNEL": "k4_disp_tf32", "MSSPEC_GPU_GMRES_PREC": "mp32"}),
        ("K4_fp16",       ["C1_cu111_r45", "C3_cu111_r95", "C6_cu111_r120", "C7_cu111_r140", "S4_cu111_rattled"], ["polar"],
         {**base_env, "MSSPEC_GPU_GMRES_KERNEL": "k4_disp_fp16", "MSSPEC_GPU_GMRES_PREC": "mp32"}),
        ("K5_drop_5e3",   ["C1_cu111_r45", "C3_cu111_r95", "C6_cu111_r120", "C7_cu111_r140", "S4_cu111_rattled"], ["polar"],
         {**base_env, "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned", "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "0"}),
        ("K5_drop_1e2",   ["C1_cu111_r45", "C3_cu111_r95", "C6_cu111_r120", "C7_cu111_r140", "S4_cu111_rattled"], ["polar"],
         {**base_env, "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned", "MSSPEC_GPU_GMRES_PRUNE_TAU": "1e-2", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "0"}),
        ("K5_ltrunc_1e2", ["C1_cu111_r45", "C3_cu111_r95", "C6_cu111_r120", "C7_cu111_r140", "S4_cu111_rattled"], ["polar"],
         {**base_env, "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned", "MSSPEC_GPU_GMRES_PRUNE_TAU": "0", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2"}),
        ("K5_combo",      ["C1_cu111_r45", "C3_cu111_r95", "C6_cu111_r120", "C7_cu111_r140", "S4_cu111_rattled"], ["polar"],
         {**base_env, "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned", "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2"}),
        ("K5_combo",      ["C3_cu111_r95", "C6_cu111_r120"], ["stereo"],
         {**base_env, "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned", "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2"}),
    ]
    for mname, cases, scans, envx in specs:
        for c in cases:
            for sc in scans:
                rows.append(run_job("A_kernel_ladder", c, sc, mname, "gmres", env_extra=envx, tol=1e-3, cap=60, restart=6, force=force))
    return rows


def run_suite_b(force=False):
    rows = []
    cases = ["S1_w110_e6_r80", "S2_ir111_e26_r90", "S3_rh111_e27_r90", "C3_cu111_r95", "C6_cu111_r120"]
    for c in ["S1_w110_e6_r80", "S2_ir111_e26_r90", "S3_rh111_e27_r90", "C3_cu111_r95"]:
        rows.append(run_job("B_precond_showdown", c, "polar", "cpu_lu", "inversion", force=force))
    rows.append(run_job("B_precond_showdown", "C6_cu111_r120", "polar", "gpu_k3_mp32_ref_tol4", "gmres",
                        env_extra={"MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                                   "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_PREC": "mp32_ref"},
                        tol=1e-4, cap=120, restart=6, force=force))
    for c in cases:
        rows.append(run_job("B_precond_showdown", c, "polar", "cpu_gmres", "gmres",
                            env_extra={"MSSPEC_GPU_GMRES": 0, "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0},
                            tol=1e-3, cap=120, restart=6, timeout=300, force=force))
    base_gpu = {"MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_FALLBACK_DENSE_MAX_MIB": 0}
    for c in cases:
        r_p0 = run_job("B_precond_showdown", c, "polar", "P0_none", "gmres",
                       env_extra={**base_gpu, "MSSPEC_GPU_GMRES_PRECOND": "none"},
                       tol=1e-3, cap=120, restart=6, force=force)
        rows.append(r_p0)
        if c.startswith("S") or r_p0["status"] != "ok" or int(r_p0["iters_max"]) > 25:
            rows.append(run_job("B_precond_showdown", c, "polar", "P0_r12", "gmres",
                                env_extra={**base_gpu, "MSSPEC_GPU_GMRES_PRECOND": "none"},
                                tol=1e-3, cap=120, restart=12, force=force))
        for pm, px in [
            ("P1_tree_gpu", {"MSSPEC_GPU_GMRES_PRECOND": "tree_gpu"}),
            ("P2_k2",       {"MSSPEC_GPU_GMRES_PRECOND": "block_3d", "MSSPEC_GPU_GMRES_P2_K": 2, "MSSPEC_GPU_GMRES_P2_CORE": 0}),
            ("P2_k4",       {"MSSPEC_GPU_GMRES_PRECOND": "block_3d", "MSSPEC_GPU_GMRES_P2_K": 4, "MSSPEC_GPU_GMRES_P2_CORE": 0}),
            ("P2_core8",    {"MSSPEC_GPU_GMRES_PRECOND": "block_3d", "MSSPEC_GPU_GMRES_P2_K": 4, "MSSPEC_GPU_GMRES_P2_CORE": 8}),
            ("P3_ord1",     {"MSSPEC_GPU_GMRES_PRECOND": "poly_near", "MSSPEC_GPU_GMRES_P3_ORDER": 1}),
            ("P3_ord2",     {"MSSPEC_GPU_GMRES_PRECOND": "poly_near", "MSSPEC_GPU_GMRES_P3_ORDER": 2}),
        ]:
            rows.append(run_job("B_precond_showdown", c, "polar", pm, "gmres",
                                env_extra={**base_gpu, **px}, tol=1e-3, cap=120, restart=6, force=force))
    return rows


def run_suite_c(force=False):
    rows = []
    # Refs for C2 and C5 (C1, C3, S2 also get cpu_lu for self-containment)
    for c in ["C1_cu111_r45", "C2_cu111_r75", "C3_cu111_r95", "C5_w110_r65", "S2_ir111_e26_r90"]:
        rows.append(run_job("C_subspace_graph_ws", c, "polar", "cpu_lu", "inversion", force=force))

    base = {"MSSPEC_GPU_GMRES": 1, "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached", "MSSPEC_GPU_GMRES_PREC": "mp32"}
    # Block GMRES
    for c in ["C1_cu111_r45", "C3_cu111_r95", "C5_w110_r65", "S2_ir111_e26_r90"]:
        rows.append(run_job("C_subspace_graph_ws", c, "polar", "block_off", "gmres",
                            env_extra={**base, "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_BLOCK": 0},
                            tol=1e-3, cap=120, restart=6, force=force))
        rows.append(run_job("C_subspace_graph_ws", c, "polar", "block_on", "gmres",
                            env_extra={**base, "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_BLOCK": 1},
                            tol=1e-3, cap=120, restart=6, force=force))

    # CUDA Graphs
    for c in ["C1_cu111_r45", "C2_cu111_r75", "C5_w110_r65"]:
        rows.append(run_job("C_subspace_graph_ws", c, "polar", "graph_tree_off", "gmres",
                            env_extra={**base, "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_GRAPH": 0},
                            tol=1e-3, cap=60, restart=6, force=force))
        rows.append(run_job("C_subspace_graph_ws", c, "polar", "graph_tree_on", "gmres",
                            env_extra={**base, "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_GRAPH": 1},
                            tol=1e-3, cap=60, restart=6, force=force))
    rows.append(run_job("C_subspace_graph_ws", "C2_cu111_r75", "polar", "graph_blk4_off", "gmres",
                        env_extra={**base, "MSSPEC_GPU_GMRES_PRECOND": "block_3d", "MSSPEC_GPU_GMRES_P2_K": 4, "MSSPEC_GPU_GMRES_GRAPH": 0},
                        tol=1e-3, cap=60, restart=6, force=force))
    rows.append(run_job("C_subspace_graph_ws", "C2_cu111_r75", "polar", "graph_blk4_on", "gmres",
                        env_extra={**base, "MSSPEC_GPU_GMRES_PRECOND": "block_3d", "MSSPEC_GPU_GMRES_P2_K": 4, "MSSPEC_GPU_GMRES_GRAPH": 1},
                        tol=1e-3, cap=60, restart=6, force=force))

    # 5-energy Warm-Start sweep
    energies = [150.0, 152.0, 154.0, 156.0, 158.0]
    rows.extend(run_job("C_subspace_graph_ws", "C2_cu111_r75", "polar_e150_158", "cpu_lu", "inversion",
                        energies=energies, force=force))
    rows.extend(run_job("C_subspace_graph_ws", "C2_cu111_r75", "polar_e150_158", "ws_off", "gmres",
                        env_extra={**base, "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_WARMSTART": 0},
                        tol=1e-3, cap=60, restart=6, energies=energies, force=force))
    rows.extend(run_job("C_subspace_graph_ws", "C2_cu111_r75", "polar_e150_158", "ws_on", "gmres",
                        env_extra={**base, "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_WARMSTART": 1},
                        tol=1e-3, cap=60, restart=6, energies=energies, force=force))
    return rows


def load_cs(npz_path):
    d = np.load(npz_path)
    if "cs" in d:
        return np.asarray(d["cs"], dtype=np.float64)
    if "cs_0" in d:
        return np.asarray(d["cs_0"], dtype=np.float64)
    return None


def compute_all_accuracy():
    rows = []
    for rp in sorted(OUT_ROOT.glob("*/*/*/*/row.json")):
        rows.append(json.loads(rp.read_text()))

    # Index candidate references by (suite, case, scan, method) and fallback across suites for same (case, scan)
    by_exact = {(r["suite"], r["case"], r["scan"], r["method"]): r for r in rows}
    by_cs_ref = {}
    for r in rows:
        if r["method"] in ("cpu_lu", "gpu_k3_mp32_ref_tol4") and r["status"] == "ok":
            by_cs_ref[(r["case"], r["scan"], r["method"])] = r

    for r in rows:
        if r["status"] != "ok":
            continue
        pref_ref = "gpu_k3_mp32_ref_tol4" if r["case"] in ("C6_cu111_r120", "C7_cu111_r140") else "cpu_lu"
        ref_r = by_exact.get((r["suite"], r["case"], r["scan"], pref_ref)) or by_cs_ref.get((r["case"], r["scan"], pref_ref))
        if not ref_r:
            continue
        r["ref_method"] = pref_ref
        if r["method"] == pref_ref:
            r["eps_2"] = 0.0
            r["max_d"] = 0.0
            r["one_minus_r"] = 0.0
        elif r["scan"] == "polar_e150_158":
            # Aggregate metric: max eps_2 / max_d / one_minus_r across the 5 energies
            es = [150, 152, 154, 156, 158]
            e2s, mds, omrs = [], [], []
            for e in es:
                cur_p = OUT_ROOT / r["suite"] / r["case"] / f"polar_e{e}" / r["method"] / "result.npz"
                ref_p = OUT_ROOT / ref_r["suite"] / ref_r["case"] / f"polar_e{e}" / ref_r["method"] / "result.npz"
                if cur_p.exists() and ref_p.exists():
                    c_cs, rc_cs = load_cs(cur_p), load_cs(ref_p)
                    if c_cs is not None and rc_cs is not None and c_cs.shape == rc_cs.shape:
                        e2s.append(float(np.linalg.norm(c_cs - rc_cs) / np.linalg.norm(rc_cs)))
                        mds.append(float(np.max(np.abs(c_cs - rc_cs)) / np.max(np.abs(rc_cs))))
                        cc = float(np.corrcoef(c_cs, rc_cs)[0, 1])
                        omrs.append(float(1.0 - cc))
            if e2s:
                r["eps_2"] = max(e2s)
                r["max_d"] = max(mds)
                r["one_minus_r"] = max(omrs)
        else:
            cur_p = OUT_ROOT / r["suite"] / r["case"] / r["scan"] / r["method"] / "result.npz"
            ref_p = OUT_ROOT / ref_r["suite"] / ref_r["case"] / ref_r["scan"] / ref_r["method"] / "result.npz"
            if cur_p.exists() and ref_p.exists():
                c_cs, rc_cs = load_cs(cur_p), load_cs(ref_p)
                if c_cs is not None and rc_cs is not None and c_cs.shape == rc_cs.shape:
                    r["eps_2"] = float(np.linalg.norm(c_cs - rc_cs) / np.linalg.norm(rc_cs))
                    r["max_d"] = float(np.max(np.abs(c_cs - rc_cs)) / np.max(np.abs(rc_cs)))
                    cc = float(np.corrcoef(c_cs, rc_cs)[0, 1])
                    r["one_minus_r"] = float(1.0 - cc)
        # Update row.json with computed accuracy
        rp = OUT_ROOT / r["suite"] / r["case"] / r["scan"] / r["method"] / "row.json"
        rp.write_text(json.dumps(r, indent=2))

    # Sort deterministically
    rows.sort(key=lambda x: (x["suite"], x["case"], x["scan"], x["method"]))
    with open(OUT_ROOT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (OUT_ROOT / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\nSaved {len(rows)} rows to {OUT_ROOT / 'summary.csv'} and summary.json", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--suite", choices=["A", "B", "C", "all"], default="all")
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.suite in ("A", "all"):
        run_suite_a(force=args.force)
    if args.suite in ("B", "all"):
        run_suite_b(force=args.force)
    if args.suite in ("C", "all"):
        run_suite_c(force=args.force)
    compute_all_accuracy()


if __name__ == "__main__":
    main()
