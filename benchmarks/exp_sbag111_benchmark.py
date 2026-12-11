#!/usr/bin/env python3
"""Low-energy photoelectron diffraction (LEPD) validation on Sb/Ag(111) (hv = 80 & 90 eV).

Dataset & physics provenance:
  Cruguel, H., Lepine, B., Ababou, S., Solal, F., Jezequel, G., Natoli, C. R., & Belkhou, R. (1997),
  "Photoelectron diffraction evidence for a surface substitutional site of Sb in the Sb-induced smooth
  growth of Ag on Ag(111)", Phys. Rev. B 55(24), R16061-R16064, DOI: 10.1103/PhysRevB.55.R16061.
  Experimental azimuthal curves (theta = 40 deg) digitized from Figs. 1-2 into exp_cruguel1997_digitized.csv.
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
from ase.build import fcc111

ROOT = Path("/home/mohammed/Desktop/REAL-WORK/Conv_EYE")
SRC_GPU = ROOT / "msspec_src"
SRC_SE_FAST = Path(
    "/home/mohammed/Desktop/REAL-WORK/MsSpec_SE_fast/release/msspec_fast_SE_fact/code/src"
)
BENCH = ROOT / "benchmarks"
OUT_DIR = ROOT / "results" / "exp_sbag111"
RUNS_DIR = OUT_DIR / "runs"
WORK_DIR = ROOT / ".work" / "exp_sbag111"
PH_CACHE = ROOT / ".work" / "exp_sbag111_phagen_cache"
WORK_TMP = ROOT / ".work" / "tmp"
WORK_MPL = ROOT / ".work" / "mpl"

for _d in (OUT_DIR, RUNS_DIR, WORK_DIR, PH_CACHE, WORK_TMP, WORK_MPL):
    _d.mkdir(parents=True, exist_ok=True)

ENV_GPU_CORE8 = {
    "MSSPEC_GPU_GMRES": "1",
    "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
    "MSSPEC_GPU_GMRES_PREC": "mp32",
    "MSSPEC_GPU_GMRES_PRECOND": "block_3d",
    "MSSPEC_GPU_GMRES_P2_K": "4",
    "MSSPEC_GPU_GMRES_P2_CORE": "8",
    "MSSPEC_GPU_POST": "1",
    "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
}

ENV_GPU_POLY2 = {
    "MSSPEC_GPU_GMRES": "1",
    "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
    "MSSPEC_GPU_GMRES_PREC": "mp32",
    "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
    "MSSPEC_GPU_GMRES_P3_ORDER": "2",
    "MSSPEC_GPU_POST": "1",
    "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
}

PHI_HALF = np.linspace(0.0, 120.0, 41)
PHI_FULL = np.linspace(-120.0, 120.0, 81)


def fold_c3v(cs_half: np.ndarray) -> np.ndarray:
    """Extend 120-deg periodic scan on [0, 120] onto [-120, 120] (81 points)."""
    assert len(cs_half) == 41
    left = cs_half.copy()
    left = 0.5 * (left + left[::-1])
    out = np.empty(81, dtype=float)
    out[:41] = left
    out[40:] = left
    return out


def norm01(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    return (arr - lo) / max(hi - lo, 1e-30)


def schindler_rfactor(sim: np.ndarray, exp: np.ndarray) -> tuple[float, float]:
    """Compute normalized reliability factor R_a and Pearson correlation r on [0, 1] curves."""
    s = norm01(sim)
    e = norm01(exp)
    ra = float(np.sum((s - e) ** 2) / np.sum(s ** 2 + e ** 2))
    r = float(np.corrcoef(s, e)[0, 1]) if np.std(s) > 0 else 0.0
    return ra, r


def _observable_metrics(cs_sim: np.ndarray, cs_ref: np.ndarray) -> dict[str, float]:
    eps2 = 100.0 * float(np.linalg.norm(cs_sim - cs_ref) / max(np.linalg.norm(cs_ref), 1e-30))
    floor = 0.01 * float(np.max(np.abs(cs_ref)))
    eps_inf = 100.0 * float(np.max(np.abs(cs_sim - cs_ref) / np.maximum(np.abs(cs_ref), floor)))
    rc = float(np.corrcoef(cs_sim, cs_ref)[0, 1]) if np.std(cs_sim) > 0 else 0.0
    # Discrete angular Pendry R_P across the 81-point azimuthal curve
    dphi = 3.0
    if len(cs_ref) >= 5:
        ds = np.gradient(cs_sim, dphi)
        dr = np.gradient(cs_ref, dphi)
        v = 0.05 * float(np.max(np.abs(cs_ref)))
        ls = ds / (cs_sim ** 2 + v ** 2) * cs_sim
        lr = dr / (cs_ref ** 2 + v ** 2) * cs_ref
        rp = float(np.sum((ls - lr) ** 2) / max(np.sum(ls ** 2 + lr ** 2), 1e-30))
    else:
        rp = float("nan")
    return {"eps2_pct": eps2, "eps_inf_pct": eps_inf, "R_P": rp, "one_minus_r": 1.0 - rc}


def load_digitized_exp() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(open(OUT_DIR / "exp_cruguel1997_digitized.csv")))
    phi = np.array([float(r["phi_deg"]) for r in rows], dtype=float)
    i80 = np.array([float(r["I_80eV"]) for r in rows], dtype=float)
    i90 = np.array([float(r["I_90eV"]) for r in rows], dtype=float)
    return phi, i80, i90


def build_sbag_cluster(cfg: str = "cfg1", radius: float = 13.0, a: float = 4.0853) -> tuple[list[str], np.ndarray, int]:
    slab = fcc111("Ag", size=(17, 17, 7), a=a)
    pos = slab.get_positions()
    ztop = pos[:, 2].max()
    cands = np.where(np.abs(pos[:, 2] - ztop) < 0.05)[0]
    cx, cy = pos[:, 0].mean(), pos[:, 1].mean()
    ei = cands[int(np.argmin(np.hypot(pos[cands, 0] - cx, pos[cands, 1] - cy)))]
    rel = pos - pos[ei]

    # Align +x (phi=0) directly over a nearest 2nd-layer Ag atom per Fig. 3 of Cruguel et al. (1997)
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

    a_nn = a / math.sqrt(2.0)
    r_2nn = math.sqrt(3.0) * a_nn
    top_2nn = np.where((np.abs(s_pos[:, 2]) < 0.05) & (np.abs(np.hypot(s_pos[:, 0], s_pos[:, 1]) - r_2nn) < 0.15))[0]
    assert len(top_2nn) == 6
    c2_idx, c3_idx = [], []
    for idx in top_2nn:
        ang_deg = math.degrees(math.atan2(s_pos[idx, 1], s_pos[idx, 0])) % 360.0
        if any(abs((ang_deg - t + 180.0) % 360.0 - 180.0) < 5.0 for t in (0.0, 120.0, 240.0)):
            c2_idx.append(idx)
        else:
            c3_idx.append(idx)
    assert len(c2_idx) == 3 and len(c3_idx) == 3
    if cfg == "cfg2":
        for idx in c2_idx:
            syms[idx] = "Sb"
    elif cfg == "cfg3":
        for idx in c3_idx:
            syms[idx] = "Sb"
    elif cfg == "cfg4":
        for idx in c2_idx + c3_idx:
            syms[idx] = "Sb"
    return syms, s_pos, ai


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


def _parse_solver_logs(txt: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "gpu_setup_s": 0.0, "gsolve_s": 0.0, "post_gpu_s": 0.0, "iters": 0,
        "vram_mb": 0.0, "n": 0, "na": 0, "ms_solve_s": 0.0, "tree_setup_s": 0.0,
        "edgedp_recur_s": 0.0, "edgedp_total_s": 0.0, "solver_status": "",
    }
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("GPU_GMRES "):
            for tok in s.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try: fv = float(v)
                    except ValueError: continue
                    if k == "setup_s": out["gpu_setup_s"] = fv
                    elif k == "solve_s": out["gsolve_s"] = fv
                    elif k == "iters_max": out["iters"] = int(fv)
                    elif k == "vram_mb": out["vram_mb"] = fv
                    elif k == "n": out["n"] = int(fv)
                    elif k == "na": out["na"] = int(fv)
        elif s.startswith("GPU_POST "):
            for tok in s.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k in ("post_gpu_s", "post_s", "wall_s"):
                        try: out["post_gpu_s"] = float(v)
                        except ValueError: pass
        elif "MSSPEC_TIMING" in s and "=" in s:
            rhs = s.split("=", 1)[1].split()
            if len(rhs) >= 5:
                out["tree_setup_s"] = float(rhs[1])
                out["ms_solve_s"] = float(rhs[2])
                out["n"] = int(float(rhs[3]))
                out["na"] = int(float(rhs[4]))
        elif "MSSPEC_SOLVER_STATUS" in s and "=" in s:
            out["solver_status"] = s.split("=", 1)[1].strip()
        elif "EDGEDP: seconds" in s:
            nums = re.findall(r"[-+]?\d*\.\d+(?:[eEdD][-+]?\d+)?", s)
            if len(nums) >= 4:
                out["edgedp_recur_s"] = float(nums[-1])
                out["edgedp_total_s"] = sum(float(x) for x in nums[-4:])
        elif s.startswith("PY_DONE "):
            for tok in s.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try: out[k] = float(v)
                    except ValueError: pass
    return out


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
calc = MSSPEC(spectroscopy="PED", algorithm=alg, polarization="linear_qOz", folder=cfg["folder"], txt=None)
calc.source_parameters.set_parameter("energy", float(cfg["hv"]))
calc.source_parameters.set_parameter("theta", float(cfg["theta_light"]))
calc.source_parameters.set_parameter("phi", 0.0)
calc.muffintin_parameters.set_parameter("interstitial_potential", float(cfg["v0"]))

damp = cfg.get("damping")
if damp is None:
    calc.calculation_parameters.set_parameter("vibrational_damping", None)
else:
    calc.calculation_parameters.set_parameter("vibrational_damping", damp)
    calc.calculation_parameters.set_parameter("use_debye_model", True)
    calc.calculation_parameters.set_parameter("temperature", 300.0)
    calc.calculation_parameters.set_parameter("debye_temperature", 225.0)

if alg == "gmres":
    calc.calculation_parameters.set_parameter("linear_solver_tolerance", float(cfg.get("tol", 1e-3)))
    calc.calculation_parameters.set_parameter("linear_solver_max_iterations", int(cfg.get("cap", 120)))
    calc.calculation_parameters.set_parameter("linear_solver_restart", int(cfg.get("restart", 6)))
    if int(cfg.get("threads", 0)) > 0:
        calc.calculation_parameters.set_parameter("linear_solver_threads", int(cfg["threads"]))
elif alg == "expansion":
    calc.calculation_parameters.set_parameter("RA_cutoff", int(cfg["ra_cutoff"]))
    calc.calculation_parameters.set_parameter("scattering_order", int(cfg["scattering_order"]))

calc.set_atoms(cl)
ph_s, sp_s = [], []
wrap_calc_phagen(calc, cfg["phagen_cache_dir"], phagen_calls_list=ph_s)

orig_sp = calc.run_spec
def timed_sp(*args, **kwargs):
    t0 = time.perf_counter()
    res = orig_sp(*args, **kwargs)
    sp_s.append(time.perf_counter() - t0)
    return res
calc.run_spec = timed_sp

phi_grid = np.linspace(0.0, 120.0, 41)
t0 = time.perf_counter()
data = calc.get_phi_scan(level="4d", kinetic_energy=float(cfg["ke"]), theta=40.0, phi=phi_grid)
wall_s = time.perf_counter() - t0
ds = data.get_last_dset()
nlmax = int(calc.phagenio.nlmax)
rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
np.savez(
    cfg["out_npz"],
    phi=np.asarray(ds.phi, float),
    cs=np.asarray(ds.cross_section, float),
    nlmax=nlmax,
    na=len(cl),
)
print(
    f"PY_DONE na={len(cl)} nlmax={nlmax} wall_s={wall_s:.6f} "
    f"phagen_s={sum(ph_s):.6f} spec_s={sum(sp_s):.6f} rss_mib={rss_mib:.3f}",
    flush=True,
)
"""


def run_job(
    tag: str, syms: list[str], pos: np.ndarray, abs_i: int, alg: str, src_path: Path, env_extra: dict[str, Any],
    *, hv: float, ke: float, v0: float = 20.0, theta_light: float = 45.0, damping: str | None = None,
    tol: float = 1e-3, cap: int = 120, threads: int = 0, ra_cutoff: int | None = None,
    scattering_order: int | None = None, timeout: int = 600, force: bool = False,
    allow_fail: bool = False,
) -> dict[str, Any]:
    rdir = RUNS_DIR / tag
    rdir.mkdir(parents=True, exist_ok=True)
    row_path = rdir / "row.json"
    npz_path = rdir / "result.npz"
    log_path = rdir / "run.log"
    if row_path.exists() and not force:
        prev = json.loads(row_path.read_text())
        if prev.get("status") == "ok" and npz_path.exists():
            return prev
        if allow_fail and prev.get("status") in ("failed_converge", "error"):
            return prev

    cl_json = WORK_DIR / f"cl_{tag}.json"
    cl_json.write_text(json.dumps({"syms": syms, "pos": pos.tolist(), "abs": int(abs_i)}))
    calc_folder = WORK_DIR / f"calc_{tag}"
    shutil.rmtree(calc_folder, ignore_errors=True)
    if npz_path.exists():
        npz_path.unlink()

    cfg = {
        "src": str(src_path), "bench": str(BENCH), "cluster_json": str(cl_json),
        "folder": str(calc_folder), "phagen_cache_dir": str(PH_CACHE),
        "alg": alg, "hv": hv, "ke": ke, "v0": v0, "theta_light": theta_light, "damping": damping,
        "tol": tol, "cap": cap, "restart": 6, "threads": threads,
        "ra_cutoff": ra_cutoff, "scattering_order": scattering_order, "out_npz": str(npz_path),
    }
    env = _clean_env(env_extra)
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
        txt = (exc.stdout or "") + "\n" + (exc.stderr or "")
    wall_tot = time.perf_counter() - t0
    log_path.write_text(txt)
    shutil.rmtree(calc_folder, ignore_errors=True)

    parsed = _parse_solver_logs(txt)
    ok = (not timed_out) and rc == 0 and npz_path.exists()
    na = int(parsed.get("na", len(syms)))
    nlmax = int(parsed.get("nlmax", 0))
    n_dim = int(parsed.get("n", 0)) or (na * (nlmax + 1) ** 2 if nlmax > 0 else 0)
    dense_gib = (16.0 * n_dim * n_dim) / (1024.0 ** 3)
    solve_s = parsed["gsolve_s"] if (alg == "gmres" and parsed["gsolve_s"] > 0) else (
        parsed["ms_solve_s"] if parsed["ms_solve_s"] > 0 else parsed.get("spec_s", wall_tot)
    )
    status = "timeout" if timed_out else ("ok" if ok else ("failed_converge" if "none_available" in parsed["solver_status"] else "error"))
    row = {
        "tag": tag, "status": status, "rc": rc, "alg": alg, "hv": hv, "ke": ke, "v0": v0,
        "damping": damping or "rigid", "na": na, "nlmax": nlmax, "n": n_dim,
        "dense_gib": round(dense_gib, 3), "solve_s": round(solve_s, 4),
        "gpu_setup_s": round(parsed["gpu_setup_s"], 4), "tree_setup_s": round(parsed["tree_setup_s"], 4),
        "spec_s": round(float(parsed.get("spec_s", 0.0)), 4), "phagen_s": round(float(parsed.get("phagen_s", 0.0)), 4),
        "wall_s": round(float(parsed.get("wall_s", wall_tot)), 4), "iters": int(parsed["iters"]),
        "vram_mb": round(parsed["vram_mb"], 1), "rss_mib": round(float(parsed.get("rss_mib", 0.0)), 1),
        "solver_status": parsed["solver_status"], "ra_cutoff": ra_cutoff, "scattering_order": scattering_order,
    }
    row_path.write_text(json.dumps(row, indent=2))
    print(f"[{tag:30s}] st={status:15s} N={n_dim:5d} dense={dense_gib:4.2f}GiB solve={solve_s:6.3f}s vram={row['vram_mb']:5.1f}MiB wall={row['wall_s']:6.2f}s", flush=True)
    return row


def run_rho_probe(tag: str, syms: list[str], pos: np.ndarray, abs_i: int, hv: float, ke: float, v0: float, damping: str | None, precond_mode: int, precond_kind: str) -> dict[str, Any]:
    cl_json = WORK_DIR / f"rho_cl_{tag}.json"
    cl_json.write_text(json.dumps({"syms": syms, "pos": pos.tolist(), "abs": int(abs_i)}))
    dump_bin = WORK_DIR / f"rho_{tag}.bin"
    fld = WORK_DIR / f"rho_f_{tag}"
    shutil.rmtree(fld, ignore_errors=True)
    if dump_bin.exists(): dump_bin.unlink()
    env = _clean_env({
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
        "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
        "MSSPEC_GPU_GMRES_PREC": "mp32_ref", "MSSPEC_GPU_GMRES_PRECOND": precond_kind,
        "MSSPEC_GPU_GMRES_P3_ORDER": "2", "MSSPEC_GPU_GMRES_P2_K": "4", "MSSPEC_GPU_GMRES_P2_CORE": "8",
        "MSSPEC_GPU_RHO_PROBE": "80", "MSSPEC_GPU_RHO_PRECOND": str(precond_mode),
        "MSSPEC_GPU_RHO_EXIT": "1", "MSSPEC_GPU_RHO_DUMP": str(dump_bin),
        "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
    })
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
calc = MSSPEC(spectroscopy="PED", algorithm="gmres", polarization="linear_qOz", folder="{fld}", txt=None)
calc.source_parameters.set_parameter("energy", {hv})
calc.source_parameters.set_parameter("theta", 45.0)
calc.source_parameters.set_parameter("phi", 0.0)
calc.muffintin_parameters.set_parameter("interstitial_potential", {v0})
if {repr(damping)} is None:
    calc.calculation_parameters.set_parameter("vibrational_damping", None)
else:
    calc.calculation_parameters.set_parameter("vibrational_damping", {repr(damping)})
    calc.calculation_parameters.set_parameter("use_debye_model", True)
    calc.calculation_parameters.set_parameter("temperature", 300.0)
    calc.calculation_parameters.set_parameter("debye_temperature", 225.0)
calc.set_atoms(cl)
wrap_calc_phagen(calc, "{PH_CACHE}")
calc.get_phi_scan(level="4d", kinetic_energy={ke}, theta=40.0, phi=np.array([0.0, 30.0]))
"""
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    shutil.rmtree(fld, ignore_errors=True)
    rho, m_done = float("nan"), 0
    if dump_bin.exists():
        raw = dump_bin.read_bytes()
        m_done = int(np.frombuffer(raw[:4], dtype=np.int32)[0])
        H = np.frombuffer(raw, dtype=np.complex128, count=m_done * m_done, offset=4).reshape(m_done, m_done)
        rho = float(np.max(np.abs(np.linalg.eigvals(H))))
        dump_bin.unlink()
    parsed = _parse_solver_logs(p.stdout + "\n" + p.stderr)
    print(f"  [RHO {tag:22s}] N={parsed['n']} m={m_done} rho={rho:.5f}", flush=True)
    return {"tag": tag, "na": len(syms), "n": parsed["n"], "m": m_done, "rho": rho}


def stage_calibrate() -> None:
    _, i80_exp, i90_exp = load_digitized_exp()
    for v0 in (20.0, 25.0):
        for ke80 in (46.0, 47.0):
            ke90 = ke80 + 10.0
            curves = {}
            for cfg in ("cfg1", "cfg2", "cfg3", "cfg4"):
                syms, pos, ai = build_sbag_cluster(cfg)
                r8 = run_job(f"cal_{cfg}_v{int(v0)}_k{int(ke80)}", syms, pos, ai, "gmres", SRC_GPU,
                             {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **ENV_GPU_CORE8},
                             hv=80.0, ke=ke80, v0=v0)
                r9 = run_job(f"cal_{cfg}_v{int(v0)}_k{int(ke90)}", syms, pos, ai, "gmres", SRC_GPU,
                             {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **ENV_GPU_CORE8},
                             hv=90.0, ke=ke90, v0=v0)
                curves[(cfg, 80)] = fold_c3v(np.load(RUNS_DIR / r8["tag"] / "result.npz")["cs"])
                curves[(cfg, 90)] = fold_c3v(np.load(RUNS_DIR / r9["tag"] / "result.npz")["cs"])
            curves[("cfg_star", 80)] = 0.40 * curves[("cfg2", 80)] + 0.60 * curves[("cfg4", 80)]
            curves[("cfg_star", 90)] = 0.40 * curves[("cfg2", 90)] + 0.60 * curves[("cfg4", 90)]
            print(f"\n--- Cal V0={v0:.0f}, ke={ke80:.0f}/{ke90:.0f} ---")
            for cfg in ("cfg1", "cfg2", "cfg3", "cfg4", "cfg_star"):
                ra8, r8 = schindler_rfactor(curves[(cfg, 80)], i80_exp)
                ra9, r9 = schindler_rfactor(curves[(cfg, 90)], i90_exp)
                print(f"  {cfg:8s}: 80eV(r={r8:.4f}, Ra={ra8:.4f}) | 90eV(r={r9:.4f}, Ra={ra9:.4f})")


def stage_run(v0: float = 20.0, ke80: float = 47.0, force: bool = False) -> None:
    ke90 = ke80 + 10.0
    clusters = {c: build_sbag_cluster(c) for c in ("cfg1", "cfg2", "cfg3", "cfg4")}
    s1, p1, a1 = clusters["cfg1"]

    # 1. Spectral radius probes
    spec = {
        "hv80_bare_rigid": run_rho_probe("hv80_bare_rigid", s1, p1, a1, 80.0, ke80, v0, None, 0, "none"),
        "hv80_poly2_rigid": run_rho_probe("hv80_poly2_rigid", s1, p1, a1, 80.0, ke80, v0, None, 1, "poly_near"),
        "hv80_core8_rigid": run_rho_probe("hv80_core8_rigid", s1, p1, a1, 80.0, ke80, v0, None, 1, "block_3d"),
        "hv80_bare_avgtl": run_rho_probe("hv80_bare_avgtl", s1, p1, a1, 80.0, ke80, v0, "averaged_tl", 0, "none"),
        "hv90_bare_rigid": run_rho_probe("hv90_bare_rigid", s1, p1, a1, 90.0, ke90, v0, None, 0, "none"),
        "hv90_poly2_rigid": run_rho_probe("hv90_poly2_rigid", s1, p1, a1, 90.0, ke90, v0, None, 1, "poly_near"),
        "hv90_core8_rigid": run_rho_probe("hv90_core8_rigid", s1, p1, a1, 90.0, ke90, v0, None, 1, "block_3d"),
    }
    (OUT_DIR / "spectral_radius.json").write_text(json.dumps(spec, indent=2))

    gpu_env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **ENV_GPU_CORE8}
    poly_env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **ENV_GPU_POLY2}
    lu_env = {"OPENBLAS_NUM_THREADS": "20", "MKL_NUM_THREADS": "20", "OMP_NUM_THREADS": "1"}
    cpugm_env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "14", "MSSPEC_TREE_ACTION_THREADS": "14",
                 "MSSPEC_GPU_GMRES": "0", "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0"}
    se_env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "8", "MSSPEC_EDGEDP": "1", "MSSPEC_EDGEDP_FACT": "1"}

    # 2. poly_near failure check + block_3d across cfg1..cfg4 + tight tau=1e-4
    for hv, ke in ((80.0, ke80), (90.0, ke90)):
        hvt = int(hv)
        run_job(f"hv{hvt}_cfg1_gpu_poly2_fail", s1, p1, a1, "gmres", SRC_GPU, poly_env,
                hv=hv, ke=ke, v0=v0, cap=120, force=force, allow_fail=True)
        for cfg in ("cfg1", "cfg2", "cfg3", "cfg4"):
            sc, pc, ac = clusters[cfg]
            run_job(f"hv{hvt}_{cfg}_gpu_core8", sc, pc, ac, "gmres", SRC_GPU, gpu_env,
                    hv=hv, ke=ke, v0=v0, tol=1e-3, cap=120, force=force)
        run_job(f"hv{hvt}_cfg1_gpu_core8_tol4", s1, p1, a1, "gmres", SRC_GPU, gpu_env,
                hv=hv, ke=ke, v0=v0, tol=1e-4, cap=120, force=force)

    # 3. 20-thread CPU Dense LU & 14-thread CPU Spanning-Tree GMRES
    for hv, ke in ((80.0, ke80), (90.0, ke90)):
        hvt = int(hv)
        run_job(f"hv{hvt}_cfg1_lu20t", s1, p1, a1, "inversion", SRC_GPU, lu_env, hv=hv, ke=ke, v0=v0, force=force)
        run_job(f"hv{hvt}_cfg1_cpugm14t", s1, p1, a1, "gmres", SRC_GPU, cpugm_env,
                hv=hv, ke=ke, v0=v0, tol=1e-3, cap=120, threads=14, force=force)
    for cfg in ("cfg2", "cfg4"):
        sc, pc, ac = clusters[cfg]
        run_job(f"hv90_{cfg}_lu20t", sc, pc, ac, "inversion", SRC_GPU, lu_env, hv=90.0, ke=ke90, v0=v0, force=force)

    # 4. Series Expansion (MsSpec_SE_fast Factorised Edge Recursion)
    for hv, ke in ((80.0, ke80), (90.0, ke90)):
        hvt = int(hv)
        for n_ord in (1, 2, 3, 4, 6, 8):
            run_job(f"hv{hvt}_cfg1_se_ra4_n{n_ord}", s1, p1, a1, "expansion", SRC_SE_FAST, se_env,
                    hv=hv, ke=ke, v0=v0, ra_cutoff=4, scattering_order=n_ord, force=force)
        for n_ord in (2, 4, 6):
            run_job(f"hv{hvt}_cfg1_se_ra6_n{n_ord}", s1, p1, a1, "expansion", SRC_SE_FAST, se_env,
                    hv=hv, ke=ke, v0=v0, ra_cutoff=6, scattering_order=n_ord, force=force)
            for cfg in ("cfg2", "cfg4"):
                sc, pc, ac = clusters[cfg]
                run_job(f"hv{hvt}_{cfg}_se_ra4_n{n_ord}", sc, pc, ac, "expansion", SRC_SE_FAST, se_env,
                        hv=hv, ke=ke, v0=v0, ra_cutoff=4, scattering_order=n_ord, force=force)

    # 5. averaged_tl (300 K) confirmation at 80 eV
    run_job("hv80_cfg1_gpu_core8_avgtl", s1, p1, a1, "gmres", SRC_GPU, gpu_env,
            hv=80.0, ke=ke80, v0=v0, damping="averaged_tl", tol=1e-3, cap=120, force=force)
    for n_ord in (2, 4, 6, 8):
        run_job(f"hv80_cfg1_se_ra4_n{n_ord}_avgtl", s1, p1, a1, "expansion", SRC_SE_FAST, se_env,
                hv=80.0, ke=ke80, v0=v0, damping="averaged_tl", ra_cutoff=4, scattering_order=n_ord, force=force)


def stage_analyze() -> None:
    phi_exp, i80_exp, i90_exp = load_digitized_exp()
    spec = json.loads((OUT_DIR / "spectral_radius.json").read_text())
    rows_out = []
    curves_save: dict[str, np.ndarray] = {"phi_exp": phi_exp, "I80_exp": i80_exp, "I90_exp": i90_exp}

    for hv, i_exp in ((80.0, i80_exp), (90.0, i90_exp)):
        hvt = int(hv)
        lu_c1 = np.load(RUNS_DIR / f"hv{hvt}_cfg1_lu20t" / "result.npz")["cs"]
        gpu_c1 = np.load(RUNS_DIR / f"hv{hvt}_cfg1_gpu_core8" / "result.npz")["cs"]

        for cfg in ("cfg1", "cfg2", "cfg3", "cfg4"):
            tag = f"hv{hvt}_{cfg}_gpu_core8"
            r = json.loads((RUNS_DIR / tag / "row.json").read_text())
            cs = np.load(RUNS_DIR / tag / "result.npz")["cs"]
            c_fold = fold_c3v(cs)
            ra_e, rc_e = schindler_rfactor(c_fold, i_exp)
            curves_save[f"hv{hvt}_{cfg}_gpu"] = c_fold
            m = _observable_metrics(cs, lu_c1) if cfg == "cfg1" else {}
            if cfg in ("cfg2", "cfg4") and (RUNS_DIR / f"hv{hvt}_{cfg}_lu20t" / "result.npz").exists():
                cs_l = np.load(RUNS_DIR / f"hv{hvt}_{cfg}_lu20t" / "result.npz")["cs"]
                m = _observable_metrics(cs, cs_l)
            rows_out.append({
                "hv": hvt, "cfg": cfg, "method": "gpu_core8", "damping": "rigid", "order": "", "ra_cutoff": "",
                "n": r["n"], "dense_gib": r["dense_gib"], "vram_mb": r["vram_mb"], "rss_mib": r["rss_mib"],
                "solve_s": r["solve_s"], "setup_s": r["gpu_setup_s"], "wall_s": r["wall_s"], "iters": r["iters"],
                "eps2_vs_lu_pct": round(m["eps2_pct"], 4) if m else "",
                "R_P_vs_lu": round(m["R_P"], 6) if m else "",
                "R_a_exp": round(ra_e, 4), "pearson_r_exp": round(rc_e, 4),
            })

        # cfg_star (0.40 cfg2 + 0.60 cfg4)
        cstar_gpu = 0.40 * curves_save[f"hv{hvt}_cfg2_gpu"] + 0.60 * curves_save[f"hv{hvt}_cfg4_gpu"]
        curves_save[f"hv{hvt}_cfgstar_gpu"] = cstar_gpu
        ra_st, rc_st = schindler_rfactor(cstar_gpu, i_exp)
        rows_out.append({
            "hv": hvt, "cfg": "cfg_star", "method": "gpu_core8", "damping": "rigid", "order": "", "ra_cutoff": "",
            "n": rows_out[-1]["n"], "dense_gib": rows_out[-1]["dense_gib"],
            "vram_mb": rows_out[-1]["vram_mb"], "rss_mib": "", "solve_s": "", "setup_s": "", "wall_s": "", "iters": "",
            "eps2_vs_lu_pct": "", "R_P_vs_lu": "", "R_a_exp": round(ra_st, 4), "pearson_r_exp": round(rc_st, 4),
        })

        # Dense LU & CPU GMRES rows
        for mtag, mname in ((f"hv{hvt}_cfg1_lu20t", "lu20t"), (f"hv{hvt}_cfg1_cpugm14t", "cpugm14t"),
                            (f"hv{hvt}_cfg1_gpu_core8_tol4", "gpu_core8_tol4"),
                            (f"hv{hvt}_cfg1_gpu_poly2_fail", "gpu_poly2")):
            rp = RUNS_DIR / mtag / "row.json"
            if not rp.exists(): continue
            r = json.loads(rp.read_text())
            if r["status"] == "ok":
                cs = np.load(RUNS_DIR / mtag / "result.npz")["cs"]
                c_fold = fold_c3v(cs)
                ra_e, rc_e = schindler_rfactor(c_fold, i_exp)
                curves_save[mtag] = c_fold
                m = _observable_metrics(cs, lu_c1)
                rows_out.append({
                    "hv": hvt, "cfg": "cfg1", "method": mname, "damping": "rigid", "order": "", "ra_cutoff": "",
                    "n": r["n"], "dense_gib": r["dense_gib"], "vram_mb": r["vram_mb"], "rss_mib": r["rss_mib"],
                    "solve_s": r["solve_s"], "setup_s": r["gpu_setup_s"] or r["tree_setup_s"],
                    "wall_s": r["wall_s"], "iters": r["iters"],
                    "eps2_vs_lu_pct": round(m["eps2_pct"], 4), "R_P_vs_lu": round(m["R_P"], 6),
                    "R_a_exp": round(ra_e, 4), "pearson_r_exp": round(rc_e, 4),
                })
            else:
                rows_out.append({
                    "hv": hvt, "cfg": "cfg1", "method": mname, "damping": "rigid", "order": "", "ra_cutoff": "",
                    "n": r["n"], "dense_gib": r["dense_gib"], "vram_mb": r["vram_mb"], "rss_mib": r["rss_mib"],
                    "solve_s": "", "setup_s": "", "wall_s": r["wall_s"], "iters": "",
                    "eps2_vs_lu_pct": "diverged", "R_P_vs_lu": "", "R_a_exp": "", "pearson_r_exp": "",
                })

        if (RUNS_DIR / f"hv{hvt}_cfg2_lu20t" / "result.npz").exists():
            c2 = fold_c3v(np.load(RUNS_DIR / f"hv{hvt}_cfg2_lu20t" / "result.npz")["cs"])
            c4 = fold_c3v(np.load(RUNS_DIR / f"hv{hvt}_cfg4_lu20t" / "result.npz")["cs"])
            cstar_lu = 0.40 * c2 + 0.60 * c4
            curves_save[f"hv{hvt}_cfgstar_lu"] = cstar_lu
            m_st = _observable_metrics(cstar_gpu, cstar_lu)
            ra_l, rc_l = schindler_rfactor(cstar_lu, i_exp)
            rows_out.append({
                "hv": hvt, "cfg": "cfg_star", "method": "lu20t", "damping": "rigid", "order": "", "ra_cutoff": "",
                "n": r["n"], "dense_gib": r["dense_gib"], "vram_mb": 0.0, "rss_mib": "", "solve_s": "", "setup_s": "",
                "wall_s": "", "iters": "", "eps2_vs_lu_pct": round(m_st["eps2_pct"], 4), "R_P_vs_lu": round(m_st["R_P"], 6),
                "R_a_exp": round(ra_l, 4), "pearson_r_exp": round(rc_l, 4),
            })

        # Series expansion rows (cfg1 RA=4 & RA=6, plus cfg_star RA=4)
        for n_ord in (1, 2, 3, 4, 6, 8):
            stag = f"hv{hvt}_cfg1_se_ra4_n{n_ord}"
            if (RUNS_DIR / stag / "result.npz").exists():
                r = json.loads((RUNS_DIR / stag / "row.json").read_text())
                cs = np.load(RUNS_DIR / stag / "result.npz")["cs"]
                c_fold = fold_c3v(cs)
                curves_save[stag] = c_fold
                m = _observable_metrics(cs, lu_c1)
                ra_e, rc_e = schindler_rfactor(c_fold, i_exp)
                rows_out.append({
                    "hv": hvt, "cfg": "cfg1", "method": "se_fact", "damping": "rigid", "order": n_ord, "ra_cutoff": 4,
                    "n": r["n"], "dense_gib": r["dense_gib"], "vram_mb": 0.0, "rss_mib": r["rss_mib"],
                    "solve_s": r["solve_s"], "setup_s": 0.0, "wall_s": r["wall_s"], "iters": n_ord,
                    "eps2_vs_lu_pct": round(m["eps2_pct"], 4), "R_P_vs_lu": round(m["R_P"], 6),
                    "R_a_exp": round(ra_e, 4), "pearson_r_exp": round(rc_e, 4),
                })
        for n_ord in (2, 4, 6):
            stag = f"hv{hvt}_cfg1_se_ra6_n{n_ord}"
            if (RUNS_DIR / stag / "result.npz").exists():
                r = json.loads((RUNS_DIR / stag / "row.json").read_text())
                cs = np.load(RUNS_DIR / stag / "result.npz")["cs"]
                m = _observable_metrics(cs, lu_c1)
                ra_e, rc_e = schindler_rfactor(fold_c3v(cs), i_exp)
                rows_out.append({
                    "hv": hvt, "cfg": "cfg1", "method": "se_fact", "damping": "rigid", "order": n_ord, "ra_cutoff": 6,
                    "n": r["n"], "dense_gib": r["dense_gib"], "vram_mb": 0.0, "rss_mib": r["rss_mib"],
                    "solve_s": r["solve_s"], "setup_s": 0.0, "wall_s": r["wall_s"], "iters": n_ord,
                    "eps2_vs_lu_pct": round(m["eps2_pct"], 4), "R_P_vs_lu": round(m["R_P"], 6),
                    "R_a_exp": round(ra_e, 4), "pearson_r_exp": round(rc_e, 4),
                })
            s2_t, s4_t = f"hv{hvt}_cfg2_se_ra4_n{n_ord}", f"hv{hvt}_cfg4_se_ra4_n{n_ord}"
            if (RUNS_DIR / s2_t / "result.npz").exists() and (RUNS_DIR / s4_t / "result.npz").exists():
                c2s = fold_c3v(np.load(RUNS_DIR / s2_t / "result.npz")["cs"])
                c4s = fold_c3v(np.load(RUNS_DIR / s4_t / "result.npz")["cs"])
                c_st = 0.40 * c2s + 0.60 * c4s
                curves_save[f"hv{hvt}_cfgstar_se_n{n_ord}"] = c_st
                m_s = _observable_metrics(c_st, cstar_gpu)
                ra_s, rc_s = schindler_rfactor(c_st, i_exp)
                rows_out.append({
                    "hv": hvt, "cfg": "cfg_star", "method": "se_fact", "damping": "rigid", "order": n_ord, "ra_cutoff": 4,
                    "n": 20096, "dense_gib": 6.017, "vram_mb": 0.0, "rss_mib": "", "solve_s": "", "setup_s": "", "wall_s": "",
                    "iters": n_ord, "eps2_vs_lu_pct": round(m_s["eps2_pct"], 4), "R_P_vs_lu": round(m_s["R_P"], 6),
                    "R_a_exp": round(ra_s, 4), "pearson_r_exp": round(rc_s, 4),
                })

    # averaged_tl 80 eV rows
    if (RUNS_DIR / "hv80_cfg1_gpu_core8_avgtl" / "result.npz").exists():
        cs_avg = np.load(RUNS_DIR / "hv80_cfg1_gpu_core8_avgtl" / "result.npz")["cs"]
        for n_ord in (2, 4, 6, 8):
            t_avg = f"hv80_cfg1_se_ra4_n{n_ord}_avgtl"
            if (RUNS_DIR / t_avg / "result.npz").exists():
                r = json.loads((RUNS_DIR / t_avg / "row.json").read_text())
                cs = np.load(RUNS_DIR / t_avg / "result.npz")["cs"]
                m = _observable_metrics(cs, cs_avg)
                ra_e, rc_e = schindler_rfactor(fold_c3v(cs), i80_exp)
                rows_out.append({
                    "hv": 80, "cfg": "cfg1", "method": "se_fact", "damping": "averaged_tl", "order": n_ord, "ra_cutoff": 4,
                    "n": r["n"], "dense_gib": r["dense_gib"], "vram_mb": 0.0, "rss_mib": r["rss_mib"],
                    "solve_s": r["solve_s"], "setup_s": 0.0, "wall_s": r["wall_s"], "iters": n_ord,
                    "eps2_vs_lu_pct": round(m["eps2_pct"], 4), "R_P_vs_lu": round(m["R_P"], 6),
                    "R_a_exp": round(ra_e, 4), "pearson_r_exp": round(rc_e, 4),
                })

    np.savez_compressed(OUT_DIR / "curves.npz", **curves_save)
    with open(OUT_DIR / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        w.writeheader(); w.writerows(rows_out)
    (OUT_DIR / "summary.json").write_text(json.dumps({
        "dataset": "Cruguel, Natoli et al. PRB 55, R16061 (1997), Sb/Ag(111) Sb 4d LEPD (digitized Figs. 1-2)",
        "spectral": spec, "rows": rows_out,
    }, indent=2))
    print("\n=== Sb/Ag(111) Summary ===")
    for r in rows_out:
        if r["cfg"] == "cfg1":
            print(f"  hv={r['hv']} {r['method']:14s} d={r['damping']:11s} n={str(r['order']):2s} ra={str(r['ra_cutoff']):1s} | solve={str(r['solve_s']):6s} eps2={str(r['eps2_vs_lu_pct']):11s} r_exp={str(r['pearson_r_exp']):6s} Ra={str(r['R_a_exp'])}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["calibrate", "run", "analyze", "all"], required=True)
    ap.add_argument("--v0", type=float, default=20.0)
    ap.add_argument("--ke80", type=float, default=47.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.stage == "calibrate": stage_calibrate()
    elif args.stage == "run": stage_run(args.v0, args.ke80, force=args.force)
    elif args.stage == "analyze": stage_analyze()
    elif args.stage == "all":
        stage_run(args.v0, args.ke80, force=args.force)
        stage_analyze()


if __name__ == "__main__":
    main()
