"""Milestone 1 Pilot Benchmark for GPU Matrix-Free Restarted GMRES in MsSpec.

Compares CPU LU, CPU Tree-GMRES (8 OpenMP threads), and GPU GMRES variants:
  - gpu_k0_fp64_tree    (K0 FP64 axial + P1 tree_gpu)
  - gpu_k1_gaunt_tree   (K1 FP32 tiled direct Gaunt + P1 tree_gpu)
  - gpu_k3_axial_notree (K3 FP32 cached axial + P0 none)
  - gpu_k3_axial_tree   (K3 FP32 cached axial + P1 tree_gpu)
  - gpu_k3_axial_tree_tol4 (self-consistency reference for C6 beyond GPU LU)

Saves each run's result.npz, row.json, log.txt under results/pilot/<case>/<scan>/<method>/
and writes results/pilot/summary.csv and summary.json.
"""
import argparse
import csv
import json
import math
import os
import re
import resource
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from ase.build import bulk

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "msspec_src"
OUT_ROOT = ROOT / "results" / "pilot"
WORK_TMP = ROOT / ".work" / "tmp"
WORK_MPL = ROOT / ".work" / "mpl"
PYTHON_EXE = sys.executable

MATERIALS = {
    "copper": {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu"},
    "silicon": {"formula": "Si", "structure": "diamond", "a": 5.431, "emitter": "Si"},
    "tungsten": {"formula": "W", "structure": "bcc", "a": 3.165, "emitter": "W"},
}

CASES = [
    {"id": "C1_cu111_r45", "material": "copper", "hkl": [1, 1, 1], "radius_A": 4.5,
     "energy_eV": 150.0, "level": "3p", "scans": ["polar", "stereo"]},
    {"id": "C2_cu111_r75", "material": "copper", "hkl": [1, 1, 1], "radius_A": 7.5,
     "energy_eV": 150.0, "level": "3p", "scans": ["polar"]},
    {"id": "C3_cu111_r95", "material": "copper", "hkl": [1, 1, 1], "radius_A": 9.5,
     "energy_eV": 150.0, "level": "3p", "scans": ["polar", "stereo"]},
    {"id": "C4_si001_r95", "material": "silicon", "hkl": [0, 0, 1], "radius_A": 9.5,
     "energy_eV": 150.0, "level": "2p", "scans": ["polar"]},
    {"id": "C5_w110_r65", "material": "tungsten", "hkl": [1, 1, 0], "radius_A": 6.5,
     "energy_eV": 100.0, "level": "4f", "scans": ["polar"]},
    {"id": "C6_cu111_r120", "material": "copper", "hkl": [1, 1, 1], "radius_A": 12.0,
     "energy_eV": 150.0, "level": "3p", "scans": ["polar", "stereo"]},
]

METHODS = {
    "cpu_lu": {"alg": "inversion", "env": {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "8"}},
    "cpu_gmres": {"alg": "gmres", "env": {"OMP_NUM_THREADS": "8", "MSSPEC_TREE_ACTION_THREADS": "8",
                                          "OPENBLAS_NUM_THREADS": "1"}},
    "gpu_k0_fp64_tree": {"alg": "gmres", "env": {
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k0_fp64_axial",
        "MSSPEC_GPU_GMRES_PREC": "fp64", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
        "MSSPEC_GPU_GMRES_ORTHO": "reorth_classical"}},
    "gpu_k1_gaunt_tree": {"alg": "gmres", "env": {
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k1_tiled_gaunt",
        "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
        "MSSPEC_GPU_GMRES_ORTHO": "reorth_classical"}},
    "gpu_k3_axial_notree": {"alg": "gmres", "env": {
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
        "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "none",
        "MSSPEC_GPU_GMRES_ORTHO": "reorth_classical"}},
    "gpu_k3_axial_tree": {"alg": "gmres", "env": {
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
        "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
        "MSSPEC_GPU_GMRES_ORTHO": "reorth_classical"}},
    "gpu_k3_axial_tree_tol4": {"alg": "gmres", "tol": 1e-4, "env": {
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
        "MSSPEC_GPU_GMRES_PREC": "mp32_ref", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
        "MSSPEC_GPU_GMRES_ORTHO": "reorth_classical"}},
}

CASE_METHODS = {
    "C1_cu111_r45": {
        "polar": ["cpu_lu", "cpu_gmres", "gpu_k0_fp64_tree", "gpu_k1_gaunt_tree", "gpu_k3_axial_notree", "gpu_k3_axial_tree"],
        "stereo": ["cpu_lu", "cpu_gmres", "gpu_k3_axial_notree", "gpu_k3_axial_tree"],
    },
    "C2_cu111_r75": {
        "polar": ["cpu_lu", "cpu_gmres", "gpu_k0_fp64_tree", "gpu_k1_gaunt_tree", "gpu_k3_axial_notree", "gpu_k3_axial_tree"],
    },
    "C3_cu111_r95": {
        "polar": ["cpu_lu", "cpu_gmres", "gpu_k1_gaunt_tree", "gpu_k3_axial_notree", "gpu_k3_axial_tree"],
        "stereo": ["cpu_lu", "cpu_gmres", "gpu_k3_axial_notree", "gpu_k3_axial_tree"],
    },
    "C4_si001_r95": {
        "polar": ["cpu_lu", "cpu_gmres", "gpu_k3_axial_notree", "gpu_k3_axial_tree"],
    },
    "C5_w110_r65": {
        "polar": ["cpu_lu", "cpu_gmres", "gpu_k0_fp64_tree", "gpu_k1_gaunt_tree", "gpu_k3_axial_notree", "gpu_k3_axial_tree"],
    },
    "C6_cu111_r120": {
        "polar": ["cpu_gmres", "gpu_k3_axial_notree", "gpu_k3_axial_tree", "gpu_k3_axial_tree_tol4"],
        "stereo": ["cpu_gmres", "gpu_k3_axial_notree", "gpu_k3_axial_tree", "gpu_k3_axial_tree_tol4"],
    },
}


def build_cluster(case):
    m = MATERIALS[case["material"]]
    radius = float(case["radius_A"])
    cell = bulk(m["formula"], crystalstructure=m["structure"], a=m["a"], cubic=True)
    cell.set_tags([0 if s == m["emitter"] else 1 for s in cell.get_chemical_symbols()])
    normal = np.asarray(case["hkl"], float) @ cell.cell.reciprocal()
    normal /= np.linalg.norm(normal)
    heights = [abs(np.dot(cell.cell[i], np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3])))
               / np.linalg.norm(np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3])) for i in range(3)]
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
    emitter = cands[int(np.argmin(np.hypot(block.positions[cands, 0], block.positions[cands, 1])))]
    block.positions -= block.positions[emitter]
    r = np.linalg.norm(block.positions, axis=1)
    keep = (r <= radius) & (block.positions[:, 2] <= (surface - emitter_level) + 0.02)
    cluster = block[keep]
    cluster.absorber = int(np.where(np.linalg.norm(cluster.positions, axis=1) < 1e-6)[0][0])
    cluster.set_pbc(False)
    return cluster


WORKER = r"""
import json, resource, sys, time
import numpy as np
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg['src'])
sys.path.insert(0, cfg['bench'])
from msspec.calculator import MSSPEC
from pilot_bench import build_cluster

case = cfg['case']
cluster = build_cluster(case)
t0 = time.perf_counter()
if cfg['alg'] == 'gmres':
    calc = MSSPEC(spectroscopy='PED', algorithm='gmres', folder=cfg['folder'], txt=None)
    calc.calculation_parameters.set_parameter('linear_solver_tolerance', cfg['tol'])
    calc.calculation_parameters.set_parameter('linear_solver_max_iterations', cfg['cap'])
    calc.calculation_parameters.set_parameter('linear_solver_restart', cfg['restart'])
else:
    calc = MSSPEC(spectroscopy='PED', algorithm='inversion', folder=cfg['folder'], txt=None)
calc.set_atoms(cluster)
try:
    if cfg['scan'] == 'polar':
        data = calc.get_theta_scan(level=case['level'], theta=np.linspace(-90, 89, 180),
                                   phi=0.0, kinetic_energy=float(case['energy_eV']))
        ds = data.get_last_dset()
        np.savez(cfg['out'], theta=np.asarray(ds.theta), cross_section=np.asarray(ds.cross_section))
    else:
        data = calc.get_theta_phi_scan(level=case['level'], theta=np.linspace(0, 90, 46),
                                       phi=np.linspace(0, 360, 181), kinetic_energy=float(case['energy_eV']),
                                       malloc={'NPH_M': 200000, 'NDIM_M': 400000})
        ds = data.get_last_dset()
        np.savez(cfg['out'], theta=np.asarray(ds.theta), phi=np.asarray(ds.phi),
                 cross_section=np.asarray(ds.cross_section))
    n_order = int(sum(len(calc.phagenio.tl[int(a.get('proto_index')) - 1][0]) ** 2 for a in calc.atoms))
    print(f"PILOT_META natoms={len(cluster)} n_order={n_order} calc_s={time.perf_counter()-t0:.4f}")
finally:
    calc.shutdown()
"""


def sample_gpu_mem_mib():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5
    )
    return float(r.stdout.strip().splitlines()[0])


def run_job(case, scan, method_name, run_dir, tol=1e-3, cap=60, restart=6):
    mdef = METHODS[method_name]
    run_dir.mkdir(parents=True, exist_ok=True)
    row_path = run_dir / "row.json"
    res_path = run_dir / "result.npz"
    if row_path.exists():
        return json.loads(row_path.read_text())

    cfg = {
        "src": str(SRC),
        "bench": str(Path(__file__).resolve().parent),
        "case": case,
        "scan": scan,
        "alg": mdef["alg"],
        "folder": str(run_dir / "calc"),
        "out": str(res_path),
        "tol": mdef.get("tol", tol),
        "cap": cap,
        "restart": restart,
    }
    env = dict(os.environ)
    for k in list(env.keys()):
        if k.startswith("MSSPEC_GPU_GMRES") or k.startswith("MSSPEC_TREE_"):
            env.pop(k)
    env["TMPDIR"] = str(WORK_TMP)
    env["MPLCONFIGDIR"] = str(WORK_MPL)
    env.update(mdef["env"])

    is_gpu = "MSSPEC_GPU_GMRES" in mdef["env"]
    idle_vram = sample_gpu_mem_mib() if is_gpu else 0.0
    peak_vram = idle_vram
    stop_poll = threading.Event()

    def poller():
        nonlocal peak_vram
        while not stop_poll.is_set():
            try:
                cur = sample_gpu_mem_mib()
                if cur > peak_vram:
                    peak_vram = cur
            except Exception:
                pass
            time.sleep(0.05)

    th = threading.Thread(target=poller, daemon=True)
    if is_gpu:
        th.start()

    t0 = time.perf_counter()
    log_path = run_dir / "log.txt"
    with open(log_path, "w") as logf:
        proc = subprocess.Popen([PYTHON_EXE, "-W", "ignore", "-c", WORKER, json.dumps(cfg)],
                                env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        while True:
            pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
            if pid:
                break
            time.sleep(0.03)
    wall_s = time.perf_counter() - t0
    if is_gpu:
        stop_poll.set()
        th.join(timeout=1.0)
    rc = os.waitstatus_to_exitcode(status)
    peak_rss_mib = ru.ru_maxrss / 1024.0
    text = log_path.read_text(errors="replace")

    row = {
        "case": case["id"],
        "material": case["material"],
        "radius_A": case["radius_A"],
        "energy_eV": case["energy_eV"],
        "level": case["level"],
        "scan": scan,
        "method": method_name,
        "rc": rc,
        "wall_s": round(wall_s, 4),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "gpu_vram_delta_mib": round(max(0.0, peak_vram - idle_vram), 1) if is_gpu else 0.0,
        "natoms": len(build_cluster(case)),
        "n_order": None,
        "calc_s": None,
        "tree_setup_s": 0.0,
        "ms_solve_s": 0.0,
        "gpu_init_wait_s": None,
        "gpu_setup_s": None,
        "gpu_solve_s": None,
        "gpu_matvec_s": None,
        "gpu_precond_s": None,
        "gpu_ortho_s": None,
        "n_matvec": None,
        "iters_max": None,
        "n_r": None,
        "n_th": None,
        "gpu_vram_info_mib": None,
        "status": "ok" if (rc == 0 and res_path.exists()) else "fail",
    }

    m_meta = re.search(r"PILOT_META natoms=(\d+) n_order=(\d+) calc_s=([0-9.]+)", text)
    if m_meta:
        row["natoms"] = int(m_meta.group(1))
        row["n_order"] = int(m_meta.group(2))
        row["calc_s"] = float(m_meta.group(3))

    for m_t in re.finditer(r"MSSPEC_TIMING je,tree_setup_s,solve_s,n,na=\s+\d+\s+(\S+)\s+(\S+)\s+(\d+)\s+(\d+)", text):
        row["tree_setup_s"] += float(m_t.group(1))
        row["ms_solve_s"] += float(m_t.group(2))
        if row["n_order"] is None:
            row["n_order"] = int(m_t.group(3))

    iters = [int(m.group(1)) for m in re.finditer(r"TREE_GMRES iterations,rhs=\s+(\d+)", text)]
    if iters:
        row["iters_max"] = max(iters)

    m_gpu = re.search(
        r"GPU_GMRES .*?n_r=(\d+) n_th=(\d+) init_wait_s=(\S+) setup_s=(\S+) solve_s=(\S+) "
        r"matvec_s=(\S+) precond_s=(\S+) ortho_s=(\S+) n_matvec=(\d+) iters_max=(\d+) vram_mb=(\S+)",
        text,
    )
    if m_gpu:
        row["n_r"] = int(m_gpu.group(1))
        row["n_th"] = int(m_gpu.group(2))
        row["gpu_init_wait_s"] = float(m_gpu.group(3))
        row["gpu_setup_s"] = float(m_gpu.group(4))
        row["gpu_solve_s"] = float(m_gpu.group(5))
        row["gpu_matvec_s"] = float(m_gpu.group(6))
        row["gpu_precond_s"] = float(m_gpu.group(7))
        row["gpu_ortho_s"] = float(m_gpu.group(8))
        row["n_matvec"] = int(m_gpu.group(9))
        row["iters_max"] = int(m_gpu.group(10))
        row["gpu_vram_info_mib"] = float(m_gpu.group(11))

    subprocess.run(["rm", "-rf", str(run_dir / "calc")], check=False)
    row_path.write_text(json.dumps(row, indent=2))
    return row


def compute_accuracy(rows):
    by_key = {(r["case"], r["scan"], r["method"]): r for r in rows}
    for r in rows:
        r["ref_method"] = ""
        r["eps_2"] = None
        r["max_d"] = None
        r["one_minus_r"] = None
        if r["status"] != "ok":
            continue
        if r["case"] == "C6_cu111_r120":
            ref_m = "gpu_k3_axial_tree_tol4"
        else:
            ref_m = "cpu_lu"
        ref_r = by_key.get((r["case"], r["scan"], ref_m))
        if not ref_r or ref_r["status"] != "ok":
            continue
        r["ref_method"] = ref_m
        if r["method"] == ref_m:
            r["eps_2"] = 0.0
            r["max_d"] = 0.0
            r["one_minus_r"] = 0.0
            continue
        cur_cs = np.load(OUT_ROOT / r["case"] / r["scan"] / r["method"] / "result.npz")["cross_section"]
        ref_cs = np.load(OUT_ROOT / r["case"] / r["scan"] / ref_m / "result.npz")["cross_section"]
        r["eps_2"] = float(np.linalg.norm(cur_cs - ref_cs) / np.linalg.norm(ref_cs))
        r["max_d"] = float(np.max(np.abs(cur_cs - ref_cs)) / np.max(np.abs(ref_cs)))
        r["one_minus_r"] = 1.0 - float(np.corrcoef(cur_cs, ref_cs)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--cases", default="")
    ap.add_argument("--scans", default="")
    args = ap.parse_args()

    WORK_TMP.mkdir(parents=True, exist_ok=True)
    WORK_MPL.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.inspect:
        for c in CASES:
            cl = build_cluster(c)
            print(f"{c['id']:16s} natoms={len(cl):4d} R={c['radius_A']:4.1f}A E={c['energy_eV']:5.1f}eV level={c['level']} scans={c['scans']}")
        return

    # Warmup (untimed) on C1 polar for gpu_k3_axial_tree and cpu_lu
    warmup_dir = OUT_ROOT / "_warmup"
    for wm in ("cpu_lu", "cpu_gmres", "gpu_k3_axial_tree"):
        run_job(CASES[0], "polar", wm, warmup_dir / wm)

    case_filter = set(args.cases.split(",")) if args.cases else None
    scan_filter = set(args.scans.split(",")) if args.scans else None

    rows = []
    for c in CASES:
        if case_filter and c["id"] not in case_filter:
            continue
        for scan in c["scans"]:
            if scan_filter and scan not in scan_filter:
                continue
            for m in CASE_METHODS[c["id"]][scan]:
                print(f"[RUN] {c['id']} {scan} {m} ...", flush=True)
                r = run_job(c, scan, m, OUT_ROOT / c["id"] / scan / m)
                rows.append(r)
                print(f"      status={r['status']} n={r['n_order']} wall={r['wall_s']}s "
                      f"solve={r['ms_solve_s']}s gpu_solve={r['gpu_solve_s']} "
                      f"iters={r['iters_max']} rss={r['peak_rss_mib']}MiB vram_delta={r['gpu_vram_delta_mib']}MiB",
                      flush=True)

    # Re-collect all existing rows in pilot dir so summary covers everything
    all_rows = []
    for c in CASES:
        for scan in c["scans"]:
            for m in CASE_METHODS[c["id"]][scan]:
                rp = OUT_ROOT / c["id"] / scan / m / "row.json"
                if rp.exists():
                    all_rows.append(json.loads(rp.read_text()))

    compute_accuracy(all_rows)
    (OUT_ROOT / "summary.json").write_text(json.dumps(all_rows, indent=2))
    fields = list(all_rows[0].keys()) if all_rows else []
    if fields:
        with open(OUT_ROOT / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(all_rows)
    print(f"Saved {len(all_rows)} rows to {OUT_ROOT / 'summary.csv'}")


if __name__ == "__main__":
    main()
