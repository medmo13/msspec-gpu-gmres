#!/usr/bin/env python3
"""Stage 1 physics-overhaul benchmark & spectral diagnostics (zero solver edits).

Generates under results/m4/:
  1. msspec_defaults.json        - Exact default MsSpec physical parameters + verified active N.
  2. cpu_baselines_14t.csv       - Uniform 14-core OpenMP CPU Tree-GMRES across all 11 systems.
  3. disorder_failure_diag.json  - Disordered Cu(111) tree failure stderr/stdout + bond & Hankel norms.
  4. taylor_disorder_ablation.csv- Taylor clustering sweep on disordered 188-atom Cu(111).
  5. spectral_radii.csv          - Updated bare rho(K) including 534-atom Cu(111) (plus 852-at attempt).
  6. precond_spectral_radii.csv  - Updated preconditioned rho(I-M^-1 A) including 356-atom Cu(111).
  7. ritz_spectra.npz            - Full Hessenberg / Ritz spectra on W(6 eV), Ir(26 eV), Cu(150 eV).
  8. ritz_summary.json           - Non-normality, origin proximity, and unstable-mode metrics.
"""
from __future__ import annotations

import csv
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from scipy.special import spherical_jn, spherical_yn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "msspec_src"
BENCH = ROOT / "benchmarks"
OUT_DIR = ROOT / "results" / "m4"
PH_CACHE = ROOT / ".work" / "m3_phagen_cache"
WORK_TMP = ROOT / ".work" / "tmp"
WORK_MPL = ROOT / ".work" / "mpl"

sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(SRC))

import m4_jctc_enrichment as m4  # noqa: E402
from m4_jctc_enrichment import (  # noqa: E402
    CASES, EIG_REF, M2_RES, M3_RES,
    _read_hessenberg_bin, build_cluster_ase, compute_5_metrics,
    load_npz_curve, run_cpu_one, wait_cpu_idle,
)


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("MSSPEC_"):
            del env[k]
    env["TMPDIR"] = str(WORK_TMP)
    env["MPLCONFIGDIR"] = str(WORK_MPL)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    return env


def step_msspec_defaults() -> None:
    print("\n=== Step 1: Query MsSpec default physical parameters & active N ===", flush=True)
    probe_code = r"""
import json, resource, sys
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
import numpy as np
cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg['src'])
sys.path.insert(0, cfg['bench'])
from msspec.calculator import MSSPEC
from m4_jctc_enrichment import build_cluster_ase, CASES

c = MSSPEC(spectroscopy='PED', algorithm='gmres', folder=cfg['folder'], txt=None)
groups = {}
for gname in ['calculation_parameters', 'muffintin_parameters', 'source_parameters', 'tmatrix_parameters', 'spectroscopy_parameters', 'detector_parameters']:
    obj = getattr(c, gname, None)
    if obj is None:
        continue
    d = {}
    for attr in sorted(dir(obj)):
        if not attr.startswith('get_'):
            continue
        pname = attr[4:]
        if pname in ('parameter', 'parameters_names', 'name', 'section'):
            continue
        try:
            v = getattr(obj, attr)()
            if isinstance(v, (int, float, str, bool)) or v is None:
                d[pname] = v
            elif isinstance(v, (list, tuple)):
                d[pname] = list(v)
            else:
                d[pname] = repr(v)
        except Exception:
            pass
    groups[gname] = d

# Also check vk / lambda_e / muffin-tin info for C3 (Cu 150 eV), S1 (W 6 eV), S4 (disordered)
cl = build_cluster_ase(CASES['C3_cu111_r95'])
c.set_atoms(cl)
c.tmatrix_parameters.set_parameter('potential', 'muffin_tin')
c.tmatrix_parameters.set_parameter('exchange_correlation', 'hedin_lundqvist_real')
try:
    c.get_theta_scan(level='3p', theta=np.linspace(-90, 89, 10), phi=0.0, kinetic_energy=150.0,
                     malloc={'NPH_M': 200000, 'NDIM_M': 400000})
except Exception:
    pass
out = {"parameter_groups": groups, "nlmax_C3": int(getattr(c.phagenio, 'nlmax', -1))}
print("DEFAULTS_JSON:" + json.dumps(out))
"""
    folder = ROOT / ".work" / "m5_defaults"
    shutil.rmtree(folder, ignore_errors=True)
    env = _clean_env()
    env["MSSPEC_GPU_GMRES"] = "1"
    p = subprocess.run(
        [sys.executable, "-c", probe_code, json.dumps({"src": str(SRC), "bench": str(BENCH), "folder": str(folder)})],
        env=env, capture_output=True, text=True, timeout=120,
    )
    shutil.rmtree(folder, ignore_errors=True)
    info = {}
    for line in (p.stdout + "\n" + p.stderr).splitlines():
        if line.startswith("DEFAULTS_JSON:"):
            info = json.loads(line.split(":", 1)[1])
            break

    # Collect exact active N for all 17 cases from existing M2/M3/M4 files
    m2_rows = {}
    for rp in (ROOT / "results" / "m2").rglob("row.json"):
        r = json.loads(rp.read_text())
        if int(r.get("n", 0)) > 0:
            m2_rows[r["case"]] = {"na": int(r.get("natoms", r.get("na", 0))), "n": int(r["n"]), "lmax_json": None}
    m3_rows = {}
    for rp in (ROOT / "results" / "m3").rglob("row.json"):
        r = json.loads(rp.read_text())
        if int(r.get("n", 0)) > 0:
            m3_rows[r["case"]] = {"na": int(r.get("na", r.get("natoms", 0))), "n": int(r["n"]), "lmax": int(r.get("lmax", r.get("nlmax", 0)))}
    sr = {}
    with open(OUT_DIR / "spectral_radii.csv", newline="") as f:
        for r in csv.DictReader(f):
            if int(r.get("n", 0)) > 0:
                sr[r["case"]] = {"na": int(r["na"]), "lmax": int(r["lmax"]), "n": int(r["n"])}

    active_dims = {}
    for cid in CASES:
        cl = build_cluster_ase(CASES[cid])
        pos = cl.positions
        z = pos[:, 2]
        ab = int(cl.absorber)
        d = np.linalg.norm(pos - pos[ab], axis=1)
        d_nn = float(np.min(d[d > 1e-6]))
        if cid in m3_rows:
            rec = dict(m3_rows[cid])
        elif cid in m2_rows:
            rec = dict(m2_rows[cid])
            rec["lmax"] = sr[cid]["lmax"] if cid in sr else 10
        else:
            rec = dict(sr[cid])
        rec["absorber_depth_z_a"] = round(float(np.max(z) - z[ab]), 4)
        rec["r_nn_a"] = round(d_nn, 4)
        active_dims[cid] = rec

    info["active_cluster_dims"] = active_dims
    (OUT_DIR / "msspec_defaults.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"  Saved msspec_defaults.json (S4 active N={active_dims['S4_cu111_rattled']['n']})", flush=True)


def step_cpu_14t_and_disorder_diag() -> None:
    print("\n=== Step 2: Uniform 14-core CPU Tree-GMRES baselines + S4 failure diag ===", flush=True)
    csv_path = OUT_DIR / "cpu_baselines_14t.csv"
    fields = ["case", "scan", "method", "alg", "threads", "na", "lmax", "n", "status",
              "iters", "tree_s", "gsolve_s", "spec_s", "phagen_s", "wall_s", "peak_rss_mib",
              "eps_2_vs_ref", "load1m"]
    existing = {}
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("status") == "ok":
                    existing[(r["case"], r["scan"], r["method"])] = r

    # Warmup C1 on 14T briefly
    run_cpu_one("C1_cu111_r45", "polar", "_warmup_gm14", "gmres", 14, None, timeout=60)
    shutil.rmtree(OUT_DIR / "cpu_npz", ignore_errors=True)

    jobs_14t = [
        ("C3_cu111_r95",      "polar",  M2_RES / "A_kernel_ladder/C3_cu111_r95/polar/cpu_gmres/result.npz"),
        ("C6_cu111_r120",     "polar",  M2_RES / "A_kernel_ladder/C6_cu111_r120/polar/cpu_gmres/result.npz"),
        ("H3_cu111_e500_r60", "polar",  M3_RES / "M3_2_high_ke/H3_cu111_e500_r60/polar/cpu_gmres/result.npz"),
        ("H1_cu111_e300_r95", "polar",  M3_RES / "M3_2_high_ke/H1_cu111_e300_r95/polar/cpu_gmres/result.npz"),
        ("H2_cu111_e500_r95", "polar",  M3_RES / "M3_2_high_ke/H2_cu111_e500_r95/polar/cpu_gmres/result.npz"),
        ("M1_mgo001_r95",     "polar",  M3_RES / "M3_3_compounds/M1_mgo001_r95/polar/cpu_gmres/result.npz"),
        ("M2_gaas110_r95",    "polar",  M3_RES / "M3_3_compounds/M2_gaas110_r95/polar/cpu_gmres/result.npz"),
        ("M3_srtio3_001_r90", "polar",  M3_RES / "M3_3_compounds/M3_srtio3_001_r90/polar/cpu_gmres/result.npz"),
        ("S1_w110_e6_r80",    "polar",  M2_RES / "B_precond_showdown/S1_w110_e6_r80/polar/cpu_gmres/result.npz"),
        ("S2_ir111_e26_r90",  "polar",  M2_RES / "B_precond_showdown/S2_ir111_e26_r90/polar/cpu_gmres/result.npz"),
        ("S3_rh111_e27_r90",  "polar",  M2_RES / "B_precond_showdown/S3_rh111_e27_r90/polar/cpu_gmres/result.npz"),
    ]
    for cid, sc, refp in jobs_14t:
        key = (cid, sc, "cpu_gmres_14t")
        if key in existing:
            continue
        r = run_cpu_one(cid, sc, "cpu_gmres_14t", "gmres", 14, refp, timeout=450)
        row = {
            "case": r["case"], "scan": r["scan"], "method": r["method"], "alg": r["alg"],
            "threads": r["threads"], "na": r["na"], "lmax": r["lmax"], "n": r["n"],
            "status": r["status"], "iters": r["iters"], "tree_s": r["tree_s"],
            "gsolve_s": r["gsolve_s"], "spec_s": r["spec_s"], "phagen_s": r["phagen_s"],
            "wall_s": r["wall_s"], "peak_rss_mib": r["peak_rss_mib"],
            "eps_2_vs_ref": r["eps_2_vs_1t"], "load1m": r["load1m"],
        }
        existing[key] = row
        ordered = [existing[(c, s, "cpu_gmres_14t")] for c, s, _ in jobs_14t if (c, s, "cpu_gmres_14t") in existing]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(ordered)
    shutil.rmtree(OUT_DIR / "cpu_npz", ignore_errors=True)
    print(f"  Completed cpu_baselines_14t.csv ({len(existing)} rows)", flush=True)

    # Disordered Cu(111) tree failure diagnostic (CPU Tree-GMRES stderr/stdout + geometric bond & Hankel ratio)
    print("  Running disordered Cu(111) spanning-tree failure diagnostic...", flush=True)
    diag_code = r"""
import json, resource, sys
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
import numpy as np
cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg['src'])
sys.path.insert(0, cfg['bench'])
from msspec.calculator import MSSPEC
from m4_jctc_enrichment import build_cluster_ase, CASES

cl = build_cluster_ase(CASES['S4_cu111_rattled'])
calc = MSSPEC(spectroscopy='PED', algorithm='gmres', folder=cfg['folder'], txt=None)
calc.calculation_parameters.set_parameter('linear_solver_tolerance', 1e-3)
calc.calculation_parameters.set_parameter('linear_solver_max_iterations', 60)
calc.calculation_parameters.set_parameter('linear_solver_restart', 6)
calc.calculation_parameters.set_parameter('linear_solver_threads', 14)
calc.set_atoms(cl)
try:
    calc.get_theta_scan(level='3p', theta=np.linspace(-90, 89, 180), phi=0.0, kinetic_energy=150.0,
                        malloc={'NPH_M': 200000, 'NDIM_M': 400000})
    print("DIAG_EXIT: 0")
except Exception as ex:
    print("DIAG_EXCEPTION:", repr(ex))
"""
    folder = ROOT / ".work" / "m5_s4_diag"
    shutil.rmtree(folder, ignore_errors=True)
    env = _clean_env()
    env["OMP_NUM_THREADS"] = "14"
    env["MSSPEC_TREE_ACTION_THREADS"] = "14"
    env["MSSPEC_GPU_GMRES"] = "0"
    env["MSSPEC_FALLBACK_DENSE_MAX_MIB"] = "0"
    p = subprocess.run(
        [sys.executable, "-c", diag_code, json.dumps({"src": str(SRC), "bench": str(BENCH), "folder": str(folder)})],
        env=env, capture_output=True, text=True, timeout=120,
    )
    shutil.rmtree(folder, ignore_errors=True)

    # Geometric & free-propagator Hankel shell growth from cluster_geometries.npz
    geom = np.load(OUT_DIR / "cluster_geometries.npz")
    diag_stats = {}
    for k in ("C3_cu111_r95", "S4_cu111_rattled"):
        pos = np.asarray(geom[f"{k}_pos"], float)
        d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        nn = np.min(d, axis=1)
        upper = d[np.triu_indices(len(pos), k=1)]
        diag_stats[k] = {
            "natoms": int(len(pos)),
            "r_min_a": round(float(np.min(upper)), 4),
            "r_nn_p1_a": round(float(np.percentile(nn, 1)), 4),
            "r_nn_median_a": round(float(np.median(nn)), 4),
            "n_pairs_lt_2p35a": int(np.sum(upper < 2.35)),
            "n_pairs_lt_2p45a": int(np.sum(upper < 2.45)),
        }

    # Exact radial Hankel + exponential damping at 150 eV (~3.337 a0^-1, V0~10 eV, l=0..10)
    # 1 a0 = 0.529177210903 A; k_r ~ sqrt(2*m*(150+10)/hbar^2) in a.u. = sqrt(2*(160/27.211386)) = 3.429 a0^-1
    # Check exact Hankel growth factor |h_l^(1)(kr * r)| * exp(-ki * r) between r_min=2.5562 A and 2.2105 A
    a0 = 0.529177210903
    kr = np.sqrt(2.0 * (160.0 / 27.211386245988))  # 3.4293 a0^-1 (E_k=150 eV + ~10 eV inner potential)
    ki = 1.0 / (2.0 * (6.7 / a0))  # lambda_e ~ 6.7 A -> ki ~ 0.0395 a0^-1
    r_p_au = diag_stats["C3_cu111_r95"]["r_min_a"] / a0
    r_d_au = diag_stats["S4_cu111_rattled"]["r_min_a"] / a0
    ratios = {}
    for ell in (0, 2, 5, 8, 10):
        hp = abs(complex(spherical_jn(ell, kr * r_p_au), spherical_yn(ell, kr * r_p_au))) * np.exp(-ki * r_p_au)
        hd = abs(complex(spherical_jn(ell, kr * r_d_au), spherical_yn(ell, kr * r_d_au))) * np.exp(-ki * r_d_au)
        ratios[f"l{ell}"] = round(float(hd / hp), 3)

    solver_lines = [ln for ln in (p.stdout + "\n" + p.stderr).splitlines()
                    if any(w in ln for w in ("STATUS", "STOP", "NaN", "Inf", "IEEE", "finite", "DIAG_", "iterations", "none_available"))]
    out_diag = {
        "geometry": diag_stats,
        "free_propagator_hankel_ratio_2p21_vs_2p56": ratios,
        "cpu_tree_rc": p.returncode,
        "cpu_tree_lines": solver_lines[-15:],
    }
    (OUT_DIR / "disorder_failure_diag.json").write_text(json.dumps(out_diag, indent=2) + "\n")
    print(f"  S4 diag: r_min {diag_stats['C3_cu111_r95']['r_min_a']} -> {diag_stats['S4_cu111_rattled']['r_min_a']} A, Hankel ratios={ratios}", flush=True)


def step_taylor_disorder_ablation() -> None:
    print("\n=== Step 3: Taylor clustering ablation on disordered Cu(111) ===", flush=True)
    ref_npz = M2_RES / "A_kernel_ladder/S4_cu111_rattled/polar/cpu_lu/result.npz"
    theta_ref, cs_ref = load_npz_curve(ref_npz)
    assert len(theta_ref) == 180

    # First verify S4 raw distinct pair distances/angles without deduplication
    worker = r"""
import json, resource, sys, time
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
import numpy as np
cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg['src'])
sys.path.insert(0, cfg['bench'])
from msspec.calculator import MSSPEC
from m4_jctc_enrichment import build_cluster_ase, CASES
from phagen_cache import wrap_calc_phagen

cl = build_cluster_ase(CASES['S4_cu111_rattled'])
calc = MSSPEC(spectroscopy='PED', algorithm='gmres', folder=cfg['folder'], txt=None)
calc.calculation_parameters.set_parameter('linear_solver_tolerance', 1e-3)
calc.calculation_parameters.set_parameter('linear_solver_max_iterations', 60)
calc.calculation_parameters.set_parameter('linear_solver_restart', 6)
calc.set_atoms(cl)
wrap_calc_phagen(calc, cfg['phagen_cache_dir'])
t0 = time.perf_counter()
data = calc.get_theta_scan(level='3p', theta=np.linspace(-90, 89, 180), phi=0.0, kinetic_energy=150.0,
                           malloc={'NPH_M': 200000, 'NDIM_M': 400000})
wall = time.perf_counter() - t0
ds = data.get_last_dset()
np.savez(cfg['out_npz'], cs=np.asarray(ds.cross_section, float), theta=np.asarray(ds.theta, float))
print(f"PY_TAYLOR wall_s={wall:.4f}")
"""

    configs = [
        ("core8_exact_1e8",      "block_3d", 8, 4, "1e-8"),
        ("core8_taylor_0p02",    "block_3d", 8, 4, "0.02"),
        ("core8_taylor_0p05",    "block_3d", 8, 4, "0.05"),
        ("core8_taylor_0p10",    "block_3d", 8, 4, "0.10"),
        ("tree_gpu_exact_1e8",   "tree_gpu", 0, 0, "1e-8"),
        ("tree_gpu_taylor_0p05", "tree_gpu", 0, 0, "0.05"),
    ]
    rows = []
    for label, pkind, p2c, p2k, dtol in configs:
        folder = ROOT / ".work" / "m5_taylor" / label
        out_npz = ROOT / ".work" / "m5_taylor" / f"{label}.npz"
        shutil.rmtree(folder, ignore_errors=True)
        if out_npz.exists():
            out_npz.unlink()
        out_npz.parent.mkdir(parents=True, exist_ok=True)

        env = _clean_env()
        env["MSSPEC_GPU_GMRES"] = "1"
        env["MSSPEC_GPU_GMRES_KERNEL"] = "k3_axial_cached"
        env["MSSPEC_GPU_GMRES_PREC"] = "mp32"
        env["MSSPEC_GPU_GMRES_PRECOND"] = pkind
        env["MSSPEC_GPU_GMRES_P2_CORE"] = str(p2c)
        env["MSSPEC_GPU_GMRES_P2_K"] = str(p2k)
        env["MSSPEC_GPU_GMRES_DEDUP_TOL"] = dtol
        env["MSSPEC_FALLBACK_DENSE_MAX_MIB"] = "0"

        p = subprocess.run(
            [sys.executable, "-c", worker, json.dumps({
                "src": str(SRC), "bench": str(BENCH), "folder": str(folder),
                "phagen_cache_dir": str(PH_CACHE), "out_npz": str(out_npz),
            })],
            env=env, capture_output=True, text=True, timeout=120,
        )
        txt = p.stdout + "\n" + p.stderr
        shutil.rmtree(folder, ignore_errors=True)
        kv = {}
        for ln in txt.splitlines():
            if ln.startswith("GPU_GMRES "):
                kv = dict(re.findall(r"([A-Za-z0-9_]+)=([^\s]+)", ln))

        status = "ok" if (p.returncode == 0 and out_npz.exists() and kv) else "error"
        m = {}
        if status == "ok":
            _, cs = load_npz_curve(out_npz)
            m = compute_5_metrics(cs, cs_ref, theta_ref, is_polar=True)
        row = {
            "config": label,
            "precond": pkind,
            "dedup_tol": dtol,
            "status": status,
            "n_r": int(kv.get("n_r", 0)),
            "n_th": int(kv.get("n_th", 0)),
            "gpu_setup_s": float(kv.get("setup_s", 0.0)),
            "gpu_solve_s": float(kv.get("solve_s", 0.0)),
            "iters": int(kv.get("iters_max", 0)),
            "vram_mb": float(kv.get("vram_mb", 0.0)),
            "eps_2_pct": round(m["eps_2_pct"], 4) if m else "",
            "eps_inf_pct": round(m["eps_inf_pct"], 4) if m else "",
            "R_pendry": f"{m['R_pendry']:.3e}" if m else "",
        }
        rows.append(row)
        print(f"  [Taylor {label}] status={status} n_r={row['n_r']} n_th={row['n_th']} setup={row['gpu_setup_s']:.3f}s solve={row['gpu_solve_s']:.3f}s it={row['iters']} eps2={row['eps_2_pct']}% Rp={row['R_pendry']}", flush=True)

    fields = ["config", "precond", "dedup_tol", "status", "n_r", "n_th", "gpu_setup_s", "gpu_solve_s", "iters", "vram_mb", "eps_2_pct", "eps_inf_pct", "R_pendry"]
    with open(OUT_DIR / "taylor_disorder_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _run_rho_keep_h(cid: str, rho_m: int, rho_precond: int, precond_kind: str,
                    p3_order: int = 2, p2_k: int = 4, p2_core: int = 8,
                    kernel: str = "k3_axial_cached", prec: str = "mp32_ref", timeout: int = 240):
    folder = ROOT / ".work" / "m5_eig" / f"{cid}_{rho_precond}_{precond_kind}_{rho_m}"
    dump_bin = ROOT / ".work" / "m5_eig" / f"{cid}_{rho_precond}_{precond_kind}_{rho_m}.bin"
    shutil.rmtree(folder, ignore_errors=True)
    if dump_bin.exists():
        dump_bin.unlink()
    dump_bin.parent.mkdir(parents=True, exist_ok=True)

    env = _clean_env()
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
        "src": str(SRC), "bench": str(BENCH), "case_spec": CASES[cid],
        "folder": str(folder), "phagen_cache_dir": str(PH_CACHE),
        "use_phagen_cache": True, "lmaxt": None,
    }
    t0 = time.perf_counter()
    timed_out = False
    try:
        p = subprocess.run([sys.executable, "-c", m4.WORKER_EIG, json.dumps(cfg)],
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
    for ln in txt.splitlines():
        if ln.startswith("PY_RHO "):
            for tok in ln.split()[1:]:
                k, v = tok.split("=", 1)
                py[k] = float(v)
        elif ln.startswith("GPU_RHO_PROBE "):
            for tok in ln.split()[1:]:
                k, v = tok.split("=", 1)
                if k == "wall_s":
                    probe_s = float(v)

    ok = (not timed_out) and rc == 0 and dump_bin.exists()
    H = None
    if ok:
        H = _read_hessenberg_bin(dump_bin)
    shutil.rmtree(folder, ignore_errors=True)
    if dump_bin.exists():
        dump_bin.unlink()

    out = {
        "status": "timeout" if timed_out else ("ok" if ok else "error"),
        "na": int(py.get("na", 0)),
        "lmax": int(py.get("nlmax", 0)),
        "n": int(py.get("n", 0)),
        "probe_s": probe_s,
        "H": H,
        "txt_tail": "\n".join(txt.splitlines()[-6:]),
    }
    if H is not None:
        m_done = int(H.shape[0])
        eigs = np.linalg.eigvals(H)
        idx_dom = int(np.argmax(np.abs(eigs)))
        rho = float(np.abs(eigs[idx_dom]))
        prev_m = min(60 if rho_precond == 0 else max(20, m_done - 20), max(1, m_done - 1))
        eigs_prev = np.linalg.eigvals(H[:prev_m, :prev_m])
        rho_prev = float(np.max(np.abs(eigs_prev)))
        # Eigenvector condition number & Henrici departure from normality
        _, V = np.linalg.eig(H)
        svals = np.linalg.svd(V, compute_uv=False)
        kappa_v = float(svals[0] / svals[-1]) if svals[-1] > 1e-15 else float("inf")
        henrici = float(np.sqrt(max(0.0, float(np.sum(np.abs(H) ** 2)) - float(np.sum(np.abs(eigs) ** 2)))))
        # Transient amplification of E^k over 1 GMRES(6) restart cycle
        hk = np.eye(m_done, dtype=np.complex128)
        pow_norms = []
        for _ in range(1, 7):
            hk = hk @ H
            pow_norms.append(round(float(np.linalg.norm(hk, 2)), 4))

        lam_ma = 1.0 - eigs  # eigenvalues of M^-1 A = I - E
        out.update({
            "m_done": m_done,
            "rho": rho,
            "rho_prev": rho_prev,
            "conv_rel": abs(rho - rho_prev) / max(rho, 1e-12),
            "lambda_re": float(eigs[idx_dom].real),
            "lambda_im": float(eigs[idx_dom].imag),
            "eigs_err": eigs,
            "eigs_ma": lam_ma,
            "n_err_gt_1": int(np.sum(np.abs(eigs) > 1.0)),
            "n_err_gt_0p5": int(np.sum(np.abs(eigs) > 0.5)),
            "min_abs_ma": float(np.min(np.abs(lam_ma))),
            "max_abs_ma": float(np.max(np.abs(lam_ma))),
            "n_ma_re_le_0": int(np.sum(lam_ma.real <= 0.0)),
            "kappa_V": kappa_v,
            "henrici": henrici,
            "pow_norms_1to6": pow_norms,
        })
    return out


def step_spectral_and_ritz() -> None:
    print("\n=== Step 4: Missing spectral radii & Ritz spectrum diagnostics ===", flush=True)

    # A. Add C7 (534 atoms) bare rho(K) and try C8 (852 atoms) at m=40 cleanly
    with open(OUT_DIR / "spectral_radii.csv", newline="") as f:
        sr_rows = [r for r in csv.DictReader(f) if r["case"] not in ("C7_cu111_r140", "C8_cu111_r165")]
    fields_a = ["case", "ke", "na", "lmax", "n", "m_arnoldi", "rho", "rho_m60", "conv_rel",
                "lambda_re", "lambda_im", "rho_eig_ref", "rel_diff_vs_eig", "status", "wall_s"]

    existing_sr = {r["case"] for r in sr_rows if r.get("status") == "ok"}
    for cid, rm in [("C7_cu111_r140", 80), ("C8_cu111_r165", 40)]:
        if cid in existing_sr:
            continue
        r = _run_rho_keep_h(cid, rho_m=rm, rho_precond=0, precond_kind="none",
                            kernel="k3_axial_cached", prec="mp32_ref", timeout=240)
        if r["status"] == "ok":
            sr_rows.append({
                "case": cid, "ke": f"{CASES[cid]['ke']:.1f}", "na": r["na"], "lmax": r["lmax"],
                "n": r["n"], "m_arnoldi": r["m_done"], "rho": f"{r['rho']:.6f}",
                "rho_m60": f"{r['rho_prev']:.6f}", "conv_rel": f"{r['conv_rel']:.3e}",
                "lambda_re": f"{r['lambda_re']:.6f}", "lambda_im": f"{r['lambda_im']:.6f}",
                "rho_eig_ref": "", "rel_diff_vs_eig": "", "status": "ok", "wall_s": f"{r['probe_s']:.3f}",
            })
            print(f"  [Bare rho(K) {cid}] rho={r['rho']:.6f} conv_rel={r['conv_rel']:.3e} wall={r['probe_s']:.2f}s", flush=True)
        else:
            print(f"  [Bare rho(K) {cid}] skipped cleanly (status={r['status']})", flush=True)

    with open(OUT_DIR / "spectral_radii.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields_a)
        w.writeheader()
        w.writerows(sr_rows)

    # B. Rebuild all 9 crossover systems x 2 preconditioners cleanly using m4 schema
    cases_b = [
        "C3_cu111_r95", "C6_cu111_r120", "S4_cu111_rattled", "H3_cu111_e500_r60",
        "M1_mgo001_r95", "M2_gaas110_r95",
        "S1_w110_e6_r80", "S2_ir111_e26_r90", "S3_rh111_e27_r90",
    ]
    preconds_b = [("poly_ord2", "poly_near"), ("core8_block", "block_3d")]
    pr_rows = []
    fields_b = ["case", "ke", "na", "lmax", "n", "precond", "m_arnoldi", "rho_err", "rho_err_m40", "conv_rel", "status", "wall_s"]
    for cid in cases_b:
        for pname, pkind in preconds_b:
            r = _run_rho_keep_h(cid, rho_m=60, rho_precond=1, precond_kind=pkind,
                                p3_order=2, p2_k=4, p2_core=8,
                                kernel="k3_axial_cached", prec="mp32_ref", timeout=240)
            if r["status"] == "ok":
                pr_rows.append({
                    "case": cid,
                    "ke": f"{CASES[cid]['ke']:.1f}",
                    "na": r["na"],
                    "lmax": r["lmax"],
                    "n": r["n"],
                    "precond": pname,
                    "m_arnoldi": r["m_done"],
                    "rho_err": f"{r['rho']:.6f}",
                    "rho_err_m40": f"{r['rho_prev']:.6f}",
                    "conv_rel": f"{r['conv_rel']:.3e}",
                    "status": "ok",
                    "wall_s": f"{r['probe_s']:.3f}",
                })
                print(f"  [Precond rho {cid} {pname}] rho_err={r['rho']:.6f} conv_rel={r['conv_rel']:.3e}", flush=True)

    with open(OUT_DIR / "precond_spectral_radii.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields_b)
        w.writeheader()
        w.writerows(pr_rows)

    # C. Detailed Ritz eigenvalue & non-normality audit (W 6 eV m=60,80,120; Ir 26 eV m=80; Cu 188 m=80)
    ritz_specs = [
        ("W_6eV",   "S1_w110_e6_r80",    "none",        0, 120),
        ("W_6eV",   "S1_w110_e6_r80",    "poly_near",   1, 60),
        ("W_6eV",   "S1_w110_e6_r80",    "poly_near",   1, 80),
        ("W_6eV",   "S1_w110_e6_r80",    "poly_near",   1, 120),
        ("W_6eV",   "S1_w110_e6_r80",    "block_3d",    1, 60),
        ("W_6eV",   "S1_w110_e6_r80",    "block_3d",    1, 80),
        ("W_6eV",   "S1_w110_e6_r80",    "block_3d",    1, 120),
        ("W_6eV",   "S1_w110_e6_r80",    "tree_gpu",    1, 80),
        ("Ir_26eV", "S2_ir111_e26_r90",  "none",        0, 80),
        ("Ir_26eV", "S2_ir111_e26_r90",  "poly_near",   1, 80),
        ("Ir_26eV", "S2_ir111_e26_r90",  "block_3d",    1, 80),
        ("Ir_26eV", "S2_ir111_e26_r90",  "tree_gpu",    1, 80),
        ("Cu_150eV","C3_cu111_r95",      "none",        0, 80),
        ("Cu_150eV","C3_cu111_r95",      "poly_near",   1, 80),
        ("Cu_150eV","C3_cu111_r95",      "block_3d",    1, 80),
    ]
    npz_data = {}
    summary = {}
    for label, cid, pkind, rp, rm in ritz_specs:
        r = _run_rho_keep_h(cid, rho_m=rm, rho_precond=rp, precond_kind=pkind,
                            p3_order=2, p2_k=4, p2_core=8,
                            kernel="k3_axial_cached", prec="mp32_ref", timeout=180)
        key = f"{label}__{pkind}__m{rm}"
        if r["status"] != "ok":
            summary[key] = {"status": r["status"]}
            continue
        npz_data[f"{key}_eigs_err"] = r["eigs_err"]
        npz_data[f"{key}_eigs_ma"] = r["eigs_ma"]
        summary[key] = {
            "case": cid, "precond": pkind, "m": r["m_done"],
            "rho": round(r["rho"], 6),
            "rho_prev": round(r["rho_prev"], 6),
            "conv_rel": f"{r['conv_rel']:.3e}",
            "n_err_gt_1": r["n_err_gt_1"],
            "n_err_gt_0p5": r["n_err_gt_0p5"],
            "min_abs_ma": round(r["min_abs_ma"], 6),
            "max_abs_ma": round(r["max_abs_ma"], 6),
            "n_ma_re_le_0": r["n_ma_re_le_0"],
            "kappa_V": round(r["kappa_V"], 2),
            "henrici": round(r["henrici"], 4),
            "pow_norms_1to6": r["pow_norms_1to6"],
        }
        print(f"  [Ritz {key}] rho={r['rho']:.4f} |E|>1:{r['n_err_gt_1']} Re(MA)<=0:{r['n_ma_re_le_0']} min|MA|={r['min_abs_ma']:.4f} henrici={r['henrici']:.2f} E6={r['pow_norms_1to6'][-1]}", flush=True)

    np.savez(OUT_DIR / "ritz_spectra.npz", **npz_data)
    (OUT_DIR / "ritz_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved ritz_spectra.npz & ritz_summary.json", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "eig_ritz"])
    args = ap.parse_args()
    if args.part == "all":
        step_msspec_defaults()
        step_cpu_14t_and_disorder_diag()
        step_taylor_disorder_ablation()
        step_spectral_and_ritz()
    else:
        step_spectral_and_ritz()
    print("\nALL STAGE 1 BENCHMARKS & DIAGNOSTICS COMPLETE.", flush=True)
