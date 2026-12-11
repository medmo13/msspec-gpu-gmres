#!/usr/bin/env python3
"""Intermediate-energy synchrotron XPD validation on Au2Sn/Au(111) Sn 4d (E_k = 211.7 eV).

Dataset provenance (CC-BY-4.0):
  Hochhaus, J. A., Hilgers, S., Schmitz, M., Kesper, L., Berges, U., & Westphal, C. (2025),
  "Structural analysis of Sn on Au(111) at low coverages: Towards the Au2Sn surface alloy
  with alternating fcc and hcp domains", Sci. Rep. 15, 7953, DOI: 10.1038/s41598-025-91733-2.
  Raw archive: TUDOdata, DOI: 10.17877/TUDODATA-2026-3D1ERC (expdata_Sn4d.a2d, sn_s.a2d, best/0059.ms).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter

ROOT = Path("/home/mohammed/Desktop/REAL-WORK/Conv_EYE")
SRC_GPU = ROOT / "msspec_src"
SRC_SE_FAST = Path(
    "/home/mohammed/Desktop/REAL-WORK/MsSpec_SE_fast/release/msspec_fast_SE_fact/code/src"
)
BENCH = ROOT / "benchmarks"
OUT_DIR = ROOT / "results" / "exp_au2sn"
RAW_DIR = OUT_DIR / "raw"
RUNS_DIR = OUT_DIR / "runs"
WORK_DIR = ROOT / ".work" / "exp_au2sn"
PH_CACHE = ROOT / ".work" / "exp_au2sn_phagen_cache"
WORK_TMP = ROOT / ".work" / "tmp"
WORK_MPL = ROOT / ".work" / "mpl"

for _d in (OUT_DIR, RAW_DIR, RUNS_DIR, WORK_DIR, PH_CACHE, WORK_TMP, WORK_MPL):
    _d.mkdir(parents=True, exist_ok=True)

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

ENV_GPU_REF = {
    "MSSPEC_GPU_GMRES": "1",
    "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
    "MSSPEC_GPU_GMRES_PREC": "mp32_ref",
    "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
    "MSSPEC_GPU_GMRES_P3_ORDER": "2",
    "MSSPEC_GPU_POST": "1",
    "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
}

THETAS = np.linspace(2.0, 72.0, 36)
PHIS = np.linspace(0.0, 358.2, 200)
THETAS_FINE = np.linspace(2.0, 72.0, 71)
PHIS_FINE = np.arange(360, dtype=float)


def read_a2d(path: Path) -> np.ndarray:
    lines = path.read_text().splitlines()
    return np.array(
        [[float(x) for x in l.split()] for l in lines if l.strip() and not l.startswith("#")],
        dtype=float,
    )


def parse_best_ms() -> tuple[list[str], np.ndarray, np.ndarray]:
    txt = (RAW_DIR / "best_0059.ms").read_text(errors="replace")
    syms, pos, emits = [], [], []
    in_emit = False
    n_em = 0
    for l in txt.splitlines():
        s = l.strip()
        if s.startswith("add cluster atom"):
            p = s.split()
            syms.append(p[3])
            pos.append([float(p[5]), float(p[6]), float(p[7])])
        elif s.startswith("emitters "):
            in_emit = True
            n_em = int(s.split()[1])
        elif in_emit:
            parts = s.split()
            if len(parts) >= 3:
                try:
                    emits.append([float(parts[0]), float(parts[1]), float(parts[2])])
                    if len(emits) == n_em:
                        in_emit = False
                except ValueError:
                    in_emit = False
    return syms, np.array(pos, dtype=float), np.array(emits, dtype=float)


def build_emitter_cluster(
    syms: list[str], pos: np.ndarray, emit_xyz: np.ndarray, radius_a: float
) -> tuple[list[str], np.ndarray, int]:
    rel = pos - emit_xyz
    dist = np.linalg.norm(rel, axis=1)
    keep = dist <= radius_a
    idx = np.where(keep)[0]
    sub_syms = [syms[i] for i in idx]
    sub_pos = rel[idx].copy()
    abs_i = int(np.argmin(np.linalg.norm(sub_pos, axis=1)))
    sub_pos -= sub_pos[abs_i]
    return sub_syms, sub_pos, abs_i


def ring_interp(th: np.ndarray, ph: np.ndarray, cs: np.ndarray) -> np.ndarray:
    grid = np.zeros((len(THETAS), len(PHIS)), dtype=float)
    for i, t0 in enumerate(THETAS):
        m = np.abs(th - t0) < 0.25
        p_ring = ph[m] % 360.0
        c_ring = cs[m]
        order = np.argsort(p_ring)
        p_ring, c_ring = p_ring[order], c_ring[order]
        p_ext = np.concatenate([p_ring - 360.0, p_ring, p_ring + 360.0])
        c_ext = np.concatenate([c_ring, c_ring, c_ring])
        grid[i] = np.interp(PHIS, p_ext, c_ext)
    return grid


def resample_ring_fine_1deg(th: np.ndarray, ph: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """Resample Osterwalder polar rings onto a fine 1.0x1.0 deg grid via periodic CubicSpline."""
    ring_f = np.zeros((len(THETAS), len(PHIS_FINE)), dtype=float)
    for i, t0 in enumerate(THETAS):
        m = np.abs(th - t0) < 0.25
        p_r = ph[m] % 360.0
        c_r = cs[m]
        order = np.argsort(p_r)
        p_r, c_r = p_r[order], c_r[order]
        keep = np.concatenate([[True], np.diff(p_r) > 1e-6])
        p_r, c_r = p_r[keep], c_r[keep]
        if p_r[0] > 1e-6:
            p_r = np.concatenate([[0.0], p_r])
            c_r = np.concatenate([[c_r[-1]], c_r])
        if abs(p_r[-1] - 360.0) > 1e-6:
            p_r = np.concatenate([p_r, [360.0]])
            c_r = np.concatenate([c_r, [c_r[0]]])
        else:
            c_r[-1] = c_r[0]
        ring_f[i] = CubicSpline(p_r, c_r, bc_type="periodic")(PHIS_FINE)
    return CubicSpline(THETAS, ring_f, axis=0)(THETAS_FINE)


def resample_a2d_fine_1deg(arr_36_200: np.ndarray) -> np.ndarray:
    """Resample 36x200 .a2d dataset onto the fine 71x360 (1.0x1.0 deg) CubicSpline grid."""
    p_ext = np.append(PHIS, 360.0)
    c_ext = np.column_stack([arr_36_200, arr_36_200[:, 0]])
    ring_f = CubicSpline(p_ext, c_ext, axis=1, bc_type="periodic")(PHIS_FINE)
    return CubicSpline(THETAS, ring_f, axis=0)(THETAS_FINE)


def rot_phi(arr: np.ndarray, deg: float) -> np.ndarray:
    x = np.arange(arr.shape[1], dtype=float)
    sh = deg / (360.0 / arr.shape[1])
    out = np.empty_like(arr)
    for r in range(arr.shape[0]):
        out[r] = np.interp((x - sh) % arr.shape[1], np.arange(arr.shape[1] + 1), np.append(arr[r], arr[r, 0]))
    return out


def to_anisotropy(I_grid: np.ndarray) -> np.ndarray:
    m = I_grid.mean(axis=1, keepdims=True)
    return (I_grid - m) / np.maximum(np.abs(m), 1e-30)


def fit_against_exp(
    I_grid: np.ndarray,
    chi_exp: np.ndarray,
    *,
    mirror_col: int | None = None,
    sigma_ang: float = 0.55,
    fixed_shift: tuple[int, bool] | None = None,
) -> dict[str, Any]:
    if I_grid.shape[1] == 360:
        I3 = (I_grid + np.roll(I_grid, -120, axis=1) + np.roll(I_grid, -240, axis=1)) / 3.0
    else:
        I3 = (I_grid + rot_phi(I_grid, 120.0) + rot_phi(I_grid, 240.0)) / 3.0
    if mirror_col is None:
        c3 = to_anisotropy(I3)
        mirror_col = max(
            range(c3.shape[1]),
            key=lambda m: float(np.corrcoef(c3.ravel(), np.roll(c3[:, ::-1], m, axis=1).ravel())[0, 1]),
        )
    Im = 0.5 * (I3 + np.roll(I3[:, ::-1], mirror_col, axis=1))
    if sigma_ang > 0.0:
        dth = 1.0 if Im.shape[0] == len(THETAS_FINE) else 2.0
        dph = 1.0 if Im.shape[1] == 360 else 1.8
        Im = gaussian_filter(Im, sigma=(sigma_ang / dth, sigma_ang / dph), mode=("nearest", "wrap"))
    chi = to_anisotropy(Im)

    if fixed_shift is not None:
        sh, fl = fixed_shift
        c = np.roll(chi[:, ::-1] if fl else chi, sh, axis=1)
        ra = float(np.sum((c - chi_exp) ** 2) / np.sum(c ** 2 + chi_exp ** 2))
        rc = float(np.corrcoef(c.ravel(), chi_exp.ravel())[0, 1])
        return {"R_a": ra, "pearson_r": rc, "shift": int(sh), "flip": bool(fl), "mirror_col": int(mirror_col), "chi": c}

    best_ra, best_rc, best_sh, best_fl, best_c = 1e9, -1.0, 0, False, chi
    for fl in (False, True):
        c0 = chi[:, ::-1] if fl else chi
        for sh in range(chi.shape[1]):
            cs = np.roll(c0, sh, axis=1)
            ra = float(np.sum((cs - chi_exp) ** 2) / np.sum(cs ** 2 + chi_exp ** 2))
            if ra < best_ra:
                best_ra = ra
                best_rc = float(np.corrcoef(cs.ravel(), chi_exp.ravel())[0, 1])
                best_sh = sh
                best_fl = fl
                best_c = cs
    return {
        "R_a": best_ra,
        "pearson_r": best_rc,
        "shift": int(best_sh),
        "flip": bool(best_fl),
        "mirror_col": int(mirror_col),
        "chi": best_c,
    }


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
        "edgedp_recur_s": 0.0, "edgedp_total_s": 0.0,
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
pol = cfg.get("polarization", "linear_qOz")
calc = MSSPEC(spectroscopy="PED", algorithm=alg, polarization=pol, folder=cfg["folder"], txt=None)
calc.source_parameters.set_parameter("energy", float(cfg.get("hv", 236.0)))
calc.source_parameters.set_parameter("theta", float(cfg.get("theta_light", -55.0)))
calc.source_parameters.set_parameter("phi", float(cfg.get("phi_light", 0.0)))
calc.muffintin_parameters.set_parameter("interstitial_potential", float(cfg.get("v0", 15.7)))
damp = cfg.get("damping", "debye_waller")
if damp is None:
    calc.calculation_parameters.set_parameter("vibrational_damping", None)
else:
    calc.calculation_parameters.set_parameter("vibrational_damping", damp)
    calc.calculation_parameters.set_parameter("use_debye_model", True)
    calc.calculation_parameters.set_parameter("temperature", float(cfg.get("temperature", 300.0)))
    calc.calculation_parameters.set_parameter("debye_temperature", float(cfg.get("debye_temperature", 170.0)))

if alg == "gmres":
    calc.calculation_parameters.set_parameter("linear_solver_tolerance", float(cfg.get("tol", 1e-3)))
    calc.calculation_parameters.set_parameter("linear_solver_max_iterations", int(cfg.get("cap", 40)))
    calc.calculation_parameters.set_parameter("linear_solver_restart", int(cfg.get("restart", 6)))
    if int(cfg.get("threads", 0)) > 0:
        calc.calculation_parameters.set_parameter("linear_solver_threads", int(cfg["threads"]))
elif alg == "expansion":
    calc.calculation_parameters.set_parameter("RA_cutoff", int(cfg["ra_cutoff"]))
    calc.calculation_parameters.set_parameter("scattering_order", int(cfg["scattering_order"]))

if cfg.get("lmaxt") is not None:
    calc.tmatrix_parameters.set_parameter("lmax_mode", "imposed")
    calc.tmatrix_parameters.set_parameter("lmaxt", int(cfg["lmaxt"]))

calc.set_atoms(cl)
ph_s, sp_s = [], []
if cfg.get("use_phagen_cache", True):
    wrap_calc_phagen(calc, cfg["phagen_cache_dir"], phagen_calls_list=ph_s)

orig_sp = calc.run_spec
def timed_sp(*args, **kwargs):
    t0 = time.perf_counter()
    res = orig_sp(*args, **kwargs)
    sp_s.append(time.perf_counter() - t0)
    return res
calc.run_spec = timed_sp

malloc = {"NPH_M": 400000, "NDIM_M": 1200000}
thetas = np.linspace(2.0, 72.0, 36)
phis = np.linspace(0.0, 358.2, 200)

t0 = time.perf_counter()
if cfg.get("scan_mode", "stereo") == "stereo":
    data = calc.get_theta_phi_scan(level="4d", kinetic_energy=211.7, theta=thetas, phi=phis, malloc=malloc)
else:
    data = calc.get_theta_scan(level="4d", kinetic_energy=211.7, theta=thetas, phi=0.0, malloc=malloc)
wall_s = time.perf_counter() - t0
ds = data.get_last_dset()
nlmax = int(calc.phagenio.nlmax)
rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
np.savez(
    cfg["out_npz"],
    theta=np.asarray(ds.theta, float),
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
    *, polarization: str | None = "linear_qOz", theta_light: float = 55.0, v0: float = 15.7,
    damping: str | None = "debye_waller", temperature: float = 300.0, debye_temperature: float = 170.0,
    lmaxt: int | None = None, tol: float = 1e-3, cap: int = 40, restart: int = 6, threads: int = 0,
    ra_cutoff: int | None = None, scattering_order: int | None = None, scan_mode: str = "stereo",
    timeout: int = 900, force: bool = False,
) -> dict[str, Any]:
    rdir = RUNS_DIR / tag
    rdir.mkdir(parents=True, exist_ok=True)
    row_path = rdir / "row.json"
    npz_path = rdir / "result.npz"
    log_path = rdir / "run.log"
    if row_path.exists() and npz_path.exists() and not force:
        prev = json.loads(row_path.read_text())
        if prev.get("status") == "ok":
            return prev

    cl_json = WORK_DIR / f"cl_{tag}.json"
    cl_json.write_text(json.dumps({"syms": syms, "pos": pos.tolist(), "abs": int(abs_i)}))
    calc_folder = WORK_DIR / f"calc_{tag}"
    shutil.rmtree(calc_folder, ignore_errors=True)
    if npz_path.exists():
        npz_path.unlink()

    cfg = {
        "src": str(src_path), "bench": str(BENCH), "cluster_json": str(cl_json),
        "folder": str(calc_folder), "phagen_cache_dir": str(PH_CACHE), "use_phagen_cache": True,
        "alg": alg, "polarization": polarization, "theta_light": theta_light, "v0": v0,
        "damping": damping, "temperature": temperature, "debye_temperature": debye_temperature,
        "lmaxt": lmaxt, "tol": tol, "cap": cap, "restart": restart, "threads": threads,
        "ra_cutoff": ra_cutoff, "scattering_order": scattering_order, "scan_mode": scan_mode,
        "out_npz": str(npz_path),
    }
    env_merged = dict(env_extra)
    if damping is not None and "MSSPEC_DEBYE_QD" not in env_merged:
        env_merged["MSSPEC_DEBYE_QD"] = "1.5174"
    env = _clean_env(env_merged)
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
    row = {
        "tag": tag, "status": "timeout" if timed_out else ("ok" if ok else "error"), "rc": rc,
        "alg": alg, "damping": damping or "rigid", "na": na, "nlmax": nlmax, "n": n_dim, "dense_gib": round(dense_gib, 3),
        "solve_s": round(solve_s, 4), "gpu_setup_s": round(parsed["gpu_setup_s"], 4),
        "tree_setup_s": round(parsed["tree_setup_s"], 4), "post_gpu_s": round(parsed["post_gpu_s"], 4),
        "spec_s": round(float(parsed.get("spec_s", 0.0)), 4), "phagen_s": round(float(parsed.get("phagen_s", 0.0)), 4),
        "wall_s": round(float(parsed.get("wall_s", wall_tot)), 4), "iters": int(parsed["iters"]),
        "vram_mb": round(parsed["vram_mb"], 1), "rss_mib": round(float(parsed.get("rss_mib", 0.0)), 1),
        "edgedp_recur_s": round(parsed["edgedp_recur_s"], 4), "edgedp_total_s": round(parsed["edgedp_total_s"], 4),
        "ra_cutoff": ra_cutoff, "scattering_order": scattering_order,
    }
    row_path.write_text(json.dumps(row, indent=2))
    print(f"[{tag:28s}] st={row['status']} na={na:3d} l={nlmax:2d} N={n_dim:6d} dense={dense_gib:5.2f}GiB solve={solve_s:7.3f}s vram={row['vram_mb']:6.1f}MiB rss={row['rss_mib']:7.1f}MiB wall={row['wall_s']:6.2f}s", flush=True)
    return row


def run_rho_probe(
    tag: str, syms: list[str], pos: np.ndarray, abs_i: int,
    precond_mode: int = 0, precond_kind: str = "none",
    *, damping: str | None = "debye_waller", theta_light: float = 55.0,
    temperature: float = 300.0, debye_temperature: float = 170.0,
) -> dict[str, Any]:
    cl_json = WORK_DIR / f"rho_cl_{tag}.json"
    cl_json.write_text(json.dumps({"syms": syms, "pos": pos.tolist(), "abs": int(abs_i)}))
    dump_bin = WORK_DIR / f"rho_{tag}.bin"
    fld = WORK_DIR / f"rho_f_{tag}"
    shutil.rmtree(fld, ignore_errors=True)
    if dump_bin.exists(): dump_bin.unlink()
    env_dict = {
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
        "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
        "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": precond_kind,
        "MSSPEC_GPU_GMRES_P3_ORDER": "2", "MSSPEC_GPU_RHO_PROBE": "80",
        "MSSPEC_GPU_RHO_PRECOND": str(precond_mode), "MSSPEC_GPU_RHO_EXIT": "1",
        "MSSPEC_GPU_RHO_DUMP": str(dump_bin), "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
    }
    if damping is not None:
        env_dict["MSSPEC_DEBYE_QD"] = "1.5174"
    env = _clean_env(env_dict)
    damp_py = (
        'calc.calculation_parameters.set_parameter("vibrational_damping", None)'
        if damping is None else
        f'calc.calculation_parameters.set_parameter("vibrational_damping", "{damping}")\n'
        'calc.calculation_parameters.set_parameter("use_debye_model", True)\n'
        f'calc.calculation_parameters.set_parameter("temperature", {temperature})\n'
        f'calc.calculation_parameters.set_parameter("debye_temperature", {debye_temperature})'
    )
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
calc.source_parameters.set_parameter("energy", 236.0)
calc.source_parameters.set_parameter("theta", {theta_light})
calc.source_parameters.set_parameter("phi", 0.0)
calc.muffintin_parameters.set_parameter("interstitial_potential", 15.7)
{damp_py}
calc.set_atoms(cl)
wrap_calc_phagen(calc, "{PH_CACHE}")
calc.get_theta_scan(level="4d", kinetic_energy=211.7, theta=np.array([2.0, 30.0]), phi=0.0, malloc={{"NPH_M": 400000, "NDIM_M": 1200000}})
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
    print(f"  [RHO {tag}] na={len(syms)} N={parsed['n']} m={m_done} rho={rho:.6f}", flush=True)
    return {"tag": tag, "na": len(syms), "n": parsed["n"], "m": m_done, "rho": rho}


def stage_align() -> None:
    syms, pos, emits = parse_best_ms()
    chi_exp = read_a2d(RAW_DIR / "expdata_Sn4d.a2d")
    chi_edac = read_a2d(RAW_DIR / "sn_s.a2d")
    configs = [
        ("linqoz_m55_auto", "linear_qOz", -55.0, None),
        ("linqoz_p55_auto", "linear_qOz", +55.0, None),
        ("linxoy_m55_auto", "linear_xOy", -55.0, None),
        ("unpol_m55_auto", None, -55.0, None),
        ("linqoz_m55_l8", "linear_qOz", -55.0, 8),
    ]
    results = []
    for cname, pol, th_l, lm in configs:
        I_tot = np.zeros((len(THETAS), len(PHIS)), dtype=float)
        for ei in range(len(emits)):
            s_sym, s_pos, ai = build_emitter_cluster(syms, pos, emits[ei], 9.0)
            tag = f"align_{cname}_em{ei}"
            r = run_job(tag, s_sym, s_pos, ai, "gmres", SRC_GPU,
                        {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **ENV_GPU_BEST},
                        polarization=pol, theta_light=th_l, lmaxt=lm)
            assert r["status"] == "ok", f"Align run failed: {tag}"
            d = np.load(RUNS_DIR / tag / "result.npz")
            I_tot += ring_interp(d["theta"], d["phi"], d["cs"])
        for sig in (0.0, 1.5, 2.5):
            fe = fit_against_exp(I_tot, chi_exp, sigma_ang=sig)
            fd = fit_against_exp(I_tot, chi_edac, sigma_ang=sig)
            row = {
                "config": cname, "sigma_ang": sig,
                "exp_Ra": round(fe["R_a"], 4), "exp_r": round(fe["pearson_r"], 4),
                "edac_Ra": round(fd["R_a"], 4), "edac_r": round(fd["pearson_r"], 4),
                "shift": fe["shift"], "flip": fe["flip"], "mirror_col": fe["mirror_col"],
            }
            results.append(row)
            print(f"  ALIGN {cname:16s} sig={sig:.1f} -> vs EXP: R_a={fe['R_a']:.4f}, r={fe['pearson_r']:.4f} (sh={fe['shift']}, fl={fe['flip']}, m={fe['mirror_col']}) | vs EDAC: r={fd['pearson_r']:.4f}", flush=True)
    (OUT_DIR / "align_report.json").write_text(json.dumps(results, indent=2))


def stage_run(pol: str | None, theta_light: float, force: bool = False) -> None:
    syms, pos, emits = parse_best_ms()
    radii = [7.5, 9.0, 11.0, 13.0, 14.5, 15.0]
    s_sym15, _, _ = build_emitter_cluster(syms, pos, emits[0], 15.0)
    print(f"Cluster R=15.0 A em0: na={len(s_sym15)}", flush=True)

    # Spectral radius probes: 300 K debye_waller across radii + rigid R=13.0 A for bare Hamiltonian series check
    spec_out: dict[str, Any] = {}
    for rad in radii:
        s_sym, s_pos, ai = build_emitter_cluster(syms, pos, emits[0], rad)
        spec_out[f"R{rad:.1f}_dw_bare"] = run_rho_probe(
            f"R{rad:.1f}_dw_bare", s_sym, s_pos, ai, 0, "none", damping="debye_waller", theta_light=theta_light
        )
        spec_out[f"R{rad:.1f}_dw_poly2"] = run_rho_probe(
            f"R{rad:.1f}_dw_poly2", s_sym, s_pos, ai, 1, "poly_near", damping="debye_waller", theta_light=theta_light
        )
    s13_rho, p13_rho, a13_rho = build_emitter_cluster(syms, pos, emits[0], 13.0)
    spec_out["R13.0_rigid_bare"] = run_rho_probe(
        "R13.0_rigid_bare", s13_rho, p13_rho, a13_rho, 0, "none", damping=None, theta_light=theta_light
    )
    (OUT_DIR / "spectral_radius.json").write_text(json.dumps(spec_out, indent=2))

    # Primary experimental accuracy & scaling ladder: 300 K debye_waller across all 7 emitters
    env_gpu_core8 = {
        **ENV_GPU_BEST,
        "MSSPEC_GPU_GMRES_PRECOND": "block_3d",
        "MSSPEC_GPU_GMRES_P2_K": "4",
        "MSSPEC_GPU_GMRES_P2_CORE": "8",
    }
    for rad in radii:
        cap_use = 100 if rad >= 14.5 else 40
        for ei in range(len(emits)):
            s_sym, s_pos, ai = build_emitter_cluster(syms, pos, emits[ei], rad)
            tag = f"R{rad:.1f}_em{ei}_gpu"
            r = run_job(tag, s_sym, s_pos, ai, "gmres", SRC_GPU,
                        {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **ENV_GPU_BEST},
                        polarization=pol, theta_light=theta_light, damping="debye_waller",
                        tol=1e-3, cap=cap_use, force=force)
            if r["status"] != "ok" and rad >= 14.5:
                run_job(tag, s_sym, s_pos, ai, "gmres", SRC_GPU,
                        {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **env_gpu_core8},
                        polarization=pol, theta_light=theta_light, damping="debye_waller",
                        tol=1e-3, cap=100, force=True)

    s13, p13, a13 = build_emitter_cluster(syms, pos, emits[0], 13.0)
    run_job("R13.0_em0_gpu_ref4", s13, p13, a13, "gmres", SRC_GPU,
            {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **ENV_GPU_REF},
            polarization=pol, theta_light=theta_light, damping="debye_waller",
            tol=1e-4, cap=60, force=force)

    # Dense LU 20T & CPU spanning-tree GMRES 14T parity/timing at R=9.0 A and R=11.0 A (300 K debye_waller)
    s9, p9, a9 = build_emitter_cluster(syms, pos, emits[0], 9.0)
    r_lu9 = run_job("R9.0_em0_lu20t", s9, p9, a9, "inversion", SRC_GPU,
                    {"OPENBLAS_NUM_THREADS": "20", "MKL_NUM_THREADS": "20", "OMP_NUM_THREADS": "1"},
                    polarization=pol, theta_light=theta_light, damping="debye_waller",
                    timeout=600, force=force)
    run_job("R9.0_em0_cpugm14t", s9, p9, a9, "gmres", SRC_GPU,
            {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "14", "MSSPEC_TREE_ACTION_THREADS": "14",
             "MSSPEC_GPU_GMRES": "0", "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0"},
            polarization=pol, theta_light=theta_light, damping="debye_waller",
            tol=1e-3, cap=40, threads=14, timeout=600, force=force)
    if r_lu9["status"] == "ok" and r_lu9["wall_s"] < 120.0:
        for ei in range(1, len(emits)):
            se, pe, ae = build_emitter_cluster(syms, pos, emits[ei], 9.0)
            run_job(f"R9.0_em{ei}_lu20t", se, pe, ae, "inversion", SRC_GPU,
                    {"OPENBLAS_NUM_THREADS": "20", "MKL_NUM_THREADS": "20", "OMP_NUM_THREADS": "1"},
                    polarization=pol, theta_light=theta_light, damping="debye_waller",
                    timeout=600, force=force)

    s11, p11, a11 = build_emitter_cluster(syms, pos, emits[0], 11.0)
    run_job("R11.0_em0_lu20t", s11, p11, a11, "inversion", SRC_GPU,
            {"OPENBLAS_NUM_THREADS": "20", "MKL_NUM_THREADS": "20", "OMP_NUM_THREADS": "1"},
            polarization=pol, theta_light=theta_light, damping="debye_waller",
            timeout=900, force=force)
    run_job("R11.0_em0_cpugm14t", s11, p11, a11, "gmres", SRC_GPU,
            {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "14", "MSSPEC_TREE_ACTION_THREADS": "14",
             "MSSPEC_GPU_GMRES": "0", "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0"},
            polarization=pol, theta_light=theta_light, damping="debye_waller",
            tol=1e-3, cap=40, threads=14, timeout=600, force=force)

    # Exact-Hamiltonian Factorised Edge Recursion order-divergence ladder (rigid lattice, rho=1.558)
    for ei in range(len(emits)):
        se, pe, ae = build_emitter_cluster(syms, pos, emits[ei], 13.0)
        run_job(f"R13.0_em{ei}_gpu_rigid", se, pe, ae, "gmres", SRC_GPU,
                {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **ENV_GPU_BEST},
                polarization=pol, theta_light=theta_light, damping=None, tol=1e-3, cap=40, force=force)
    run_job("R11.0_em0_gpu_rigid", s11, p11, a11, "gmres", SRC_GPU,
            {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **ENV_GPU_BEST},
            polarization=pol, theta_light=theta_light, damping=None, tol=1e-3, cap=40, force=force)
    run_job("R11.0_em0_lu20t_rigid", s11, p11, a11, "inversion", SRC_GPU,
            {"OPENBLAS_NUM_THREADS": "20", "MKL_NUM_THREADS": "20", "OMP_NUM_THREADS": "1"},
            polarization=pol, theta_light=theta_light, damping=None, timeout=900, force=force)

    se_env = {
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "8",
        "MSSPEC_EDGEDP": "1", "MSSPEC_EDGEDP_FACT": "1", "MSSPEC_EDGEDP_MAXGB": "8",
    }
    for n_ord in (2, 4, 6, 8, 10):
        for ei in range(len(emits)):
            se, pe, ae = build_emitter_cluster(syms, pos, emits[ei], 13.0)
            run_job(f"R13.0_em{ei}_se_ra4_n{n_ord}", se, pe, ae, "expansion", SRC_SE_FAST, se_env,
                    polarization=pol, theta_light=theta_light, damping=None,
                    ra_cutoff=4, scattering_order=n_ord, timeout=300, force=force)
    for n_ord in (2, 4, 6, 8, 10):
        run_job(f"R11.0_em0_se_ra4_n{n_ord}", s11, p11, a11, "expansion", SRC_SE_FAST, se_env,
                polarization=pol, theta_light=theta_light, damping=None,
                ra_cutoff=4, scattering_order=n_ord, timeout=300, force=force)
    for n_ord in (2, 4, 6):
        run_job(f"R13.0_em0_se_ra6_n{n_ord}", s13, p13, a13, "expansion", SRC_SE_FAST, se_env,
                polarization=pol, theta_light=theta_light, damping=None,
                ra_cutoff=6, scattering_order=n_ord, timeout=300, force=force)

    # Single-emitter check confirming divergence also occurs under 300 K debye_waller (MSSPEC_DEBYE_QD=1.5174)
    for n_ord in (2, 4, 6, 8):
        run_job(f"R11.0_em0_se_dw_ra4_n{n_ord}", s11, p11, a11, "expansion", SRC_SE_FAST, se_env,
                polarization=pol, theta_light=theta_light, damping="debye_waller",
                ra_cutoff=4, scattering_order=n_ord, timeout=180, force=force)
        run_job(f"R13.0_em0_se_dw_ra4_n{n_ord}", s13, p13, a13, "expansion", SRC_SE_FAST, se_env,
                polarization=pol, theta_light=theta_light, damping="debye_waller",
                ra_cutoff=4, scattering_order=n_ord, timeout=180, force=force)


def _observable_metrics(cs_sim: np.ndarray, cs_ref: np.ndarray) -> dict[str, float]:
    eps2 = 100.0 * float(np.linalg.norm(cs_sim - cs_ref) / max(np.linalg.norm(cs_ref), 1e-30))
    floor = 0.01 * float(np.max(np.abs(cs_ref)))
    eps_inf = 100.0 * float(np.max(np.abs(cs_sim - cs_ref) / np.maximum(np.abs(cs_ref), floor)))
    rc = float(np.corrcoef(cs_sim.ravel(), cs_ref.ravel())[0, 1]) if np.std(cs_sim) > 0 else 0.0
    return {"eps2_pct": eps2, "eps_inf_pct": eps_inf, "one_minus_r": 1.0 - rc}


def stage_analyze(sigma_ang: float = 0.55) -> None:
    chi_exp_raw = read_a2d(RAW_DIR / "expdata_Sn4d.a2d")
    chi_edac_raw = read_a2d(RAW_DIR / "sn_s.a2d")
    chi_exp = resample_a2d_fine_1deg(chi_exp_raw)
    chi_edac = resample_a2d_fine_1deg(chi_edac_raw)
    if sigma_ang > 0.0:
        chi_exp = gaussian_filter(chi_exp, sigma=(sigma_ang, sigma_ang), mode=("nearest", "wrap"))
        chi_edac = gaussian_filter(chi_edac, sigma=(sigma_ang, sigma_ang), mode=("nearest", "wrap"))
    spec = json.loads((OUT_DIR / "spectral_radius.json").read_text())

    radii = [c for c in (7.5, 9.0, 11.0, 13.0, 14.5, 15.0)
             if all((RUNS_DIR / f"R{c:.1f}_em{ei}_gpu" / "result.npz").exists() for ei in range(7))]
    maps_save: dict[str, np.ndarray] = {"thetas": THETAS_FINE, "phis": PHIS_FINE, "chi_exp": chi_exp, "chi_edac": chi_edac}
    radii_rows = []
    ref_mirror = 60
    ref_shift = (0, False)
    for rad in radii:
        I_tot = np.zeros((len(THETAS_FINE), len(PHIS_FINE)), dtype=float)
        rows_em = []
        for ei in range(7):
            tag = f"R{rad:.1f}_em{ei}_gpu"
            r = json.loads((RUNS_DIR / tag / "row.json").read_text())
            d = np.load(RUNS_DIR / tag / "result.npz")
            I_tot += resample_ring_fine_1deg(d["theta"], d["phi"], d["cs"])
            rows_em.append(r)
        fit_e = fit_against_exp(I_tot, chi_exp, mirror_col=ref_mirror, sigma_ang=sigma_ang, fixed_shift=ref_shift)
        fit_d = fit_against_exp(I_tot, chi_edac, mirror_col=ref_mirror, sigma_ang=sigma_ang, fixed_shift=ref_shift)
        maps_save[f"chi_gpu_R{rad:.1f}"] = fit_e["chi"]
        maps_save[f"I_gpu_R{rad:.1f}"] = I_tot
        radii_rows.append({
            "radius_a": rad, "na_min": min(r["na"] for r in rows_em), "na_max": max(r["na"] for r in rows_em),
            "nlmax": max(r["nlmax"] for r in rows_em), "n_max": max(r["n"] for r in rows_em),
            "dense_max_gib": max(r["dense_gib"] for r in rows_em),
            "vram_max_gib": round(max(r["vram_mb"] for r in rows_em) / 1024.0, 3),
            "gpu_solve_em0_s": rows_em[0]["solve_s"], "gpu_solve_sum7_s": round(sum(r["solve_s"] for r in rows_em), 3),
            "gpu_wall_sum7_s": round(sum(r["wall_s"] for r in rows_em), 3), "iters_max": max(r["iters"] for r in rows_em),
            "rho_k": round(spec.get(f"R{rad:.1f}_dw_bare", {}).get("rho", float("nan")), 4),
            "rho_poly2": round(spec.get(f"R{rad:.1f}_dw_poly2", {}).get("rho", float("nan")), 4),
            "R_a": round(fit_e["R_a"], 4), "pearson_r": round(fit_e["pearson_r"], 4), "edac_r": round(fit_d["pearson_r"], 4),
            "shift": fit_e["shift"], "flip": fit_e["flip"], "mirror_col": fit_e["mirror_col"],
        })

    baselines = {}
    for rad in (9.0, 11.0):
        g_tag, lu_tag, cg_tag = f"R{rad:.1f}_em0_gpu", f"R{rad:.1f}_em0_lu20t", f"R{rad:.1f}_em0_cpugm14t"
        if (RUNS_DIR / lu_tag / "result.npz").exists():
            rg = json.loads((RUNS_DIR / g_tag / "row.json").read_text())
            rl = json.loads((RUNS_DIR / lu_tag / "row.json").read_text())
            m_gl = _observable_metrics(np.load(RUNS_DIR / g_tag / "result.npz")["cs"], np.load(RUNS_DIR / lu_tag / "result.npz")["cs"])
            b = {
                "radius_a": rad, "na": rg["na"], "nlmax": rg["nlmax"], "n": rg["n"], "dense_gib": rg["dense_gib"],
                "gpu_solve_s": rg["solve_s"], "gpu_setup_s": rg["gpu_setup_s"], "gpu_vram_gib": round(rg["vram_mb"] / 1024.0, 3),
                "lu_solve_s": rl["solve_s"], "lu_wall_s": rl["wall_s"], "lu_rss_gib": round(rl["rss_mib"] / 1024.0, 3),
                "speedup_vs_lu": round(rl["solve_s"] / max(rg["solve_s"], 1e-6), 1),
                "mem_ratio_vs_lu": round(rg["dense_gib"] / max(rg["vram_mb"] / 1024.0, 1e-6), 1),
                "eps2_gpu_vs_lu_pct": round(m_gl["eps2_pct"], 4), "one_minus_r_gpu_vs_lu": m_gl["one_minus_r"],
            }
            if (RUNS_DIR / cg_tag / "row.json").exists():
                rcg = json.loads((RUNS_DIR / cg_tag / "row.json").read_text())
                b["cpugm14t_solve_s"] = rcg["solve_s"]
                b["cpugm14t_tree_setup_s"] = rcg["tree_setup_s"]
                b["speedup_vs_cpugm14t"] = round((rcg["solve_s"] + rcg["tree_setup_s"]) / max(rg["solve_s"] + rg["gpu_setup_s"], 1e-6), 1)
            baselines[f"R{rad:.1f}_em0"] = b

    if (RUNS_DIR / "R11.0_em0_gpu_rigid" / "result.npz").exists() and (RUNS_DIR / "R11.0_em0_lu20t_rigid" / "result.npz").exists():
        m_rig = _observable_metrics(
            np.load(RUNS_DIR / "R11.0_em0_gpu_rigid" / "result.npz")["cs"],
            np.load(RUNS_DIR / "R11.0_em0_lu20t_rigid" / "result.npz")["cs"],
        )
        baselines["R11.0_em0_rigid_vs_lu"] = m_rig

    if all((RUNS_DIR / f"R9.0_em{ei}_lu20t" / "result.npz").exists() for ei in range(7)):
        I_lu9 = np.zeros((len(THETAS_FINE), len(PHIS_FINE)), dtype=float)
        lu_sum_s, lu_wall_s = 0.0, 0.0
        for ei in range(7):
            rl = json.loads((RUNS_DIR / f"R9.0_em{ei}_lu20t" / "row.json").read_text())
            dl = np.load(RUNS_DIR / f"R9.0_em{ei}_lu20t" / "result.npz")
            I_lu9 += resample_ring_fine_1deg(dl["theta"], dl["phi"], dl["cs"])
            lu_sum_s += rl["solve_s"]; lu_wall_s += rl["wall_s"]
        fit_lu9 = fit_against_exp(I_lu9, chi_exp, mirror_col=ref_mirror, sigma_ang=sigma_ang, fixed_shift=ref_shift)
        maps_save["chi_lu_R9.0"] = fit_lu9["chi"]
        baselines["R9.0_full7_lu20t"] = {"solve_sum7_s": round(lu_sum_s, 2), "wall_sum7_s": round(lu_wall_s, 2), "R_a": round(fit_lu9["R_a"], 4), "pearson_r": round(fit_lu9["pearson_r"], 4)}

    if (RUNS_DIR / "R13.0_em0_gpu_ref4" / "result.npz").exists():
        baselines["R13.0_em0_vs_ref4"] = _observable_metrics(
            np.load(RUNS_DIR / "R13.0_em0_gpu" / "result.npz")["cs"],
            np.load(RUNS_DIR / "R13.0_em0_gpu_ref4" / "result.npz")["cs"],
        )

    div_rows = []
    # Exact-Hamiltonian rigid SE divergence (compared against rigid GPU GMRES & LU baselines)
    if all((RUNS_DIR / f"R13.0_em{ei}_gpu_rigid" / "result.npz").exists() for ei in range(7)):
        I_gpu13_rig = np.zeros((len(THETAS_FINE), len(PHIS_FINE)), dtype=float)
        for ei in range(7):
            d = np.load(RUNS_DIR / f"R13.0_em{ei}_gpu_rigid" / "result.npz")
            I_gpu13_rig += resample_ring_fine_1deg(d["theta"], d["phi"], d["cs"])
        fit_gr = fit_against_exp(I_gpu13_rig, chi_exp, mirror_col=ref_mirror, sigma_ang=sigma_ang, fixed_shift=ref_shift)
        shift_rig = (fit_gr["shift"], fit_gr["flip"])
        maps_save["I_gpu_rigid_R13.0"] = I_gpu13_rig
        maps_save["chi_gpu_rigid_R13.0"] = fit_gr["chi"]
        dg13_rig0 = np.load(RUNS_DIR / "R13.0_em0_gpu_rigid" / "result.npz")["cs"]
    else:
        I_gpu13_rig = maps_save.get("I_gpu_R13.0")
        shift_rig = ref_shift
        dg13_rig0 = np.load(RUNS_DIR / "R13.0_em0_gpu" / "result.npz")["cs"]

    dg13_dw0 = np.load(RUNS_DIR / "R13.0_em0_gpu" / "result.npz")["cs"]
    dg11_dw0 = np.load(RUNS_DIR / "R11.0_em0_gpu" / "result.npz")["cs"]
    dl11_rig0 = np.load(RUNS_DIR / "R11.0_em0_lu20t_rigid" / "result.npz")["cs"] if (RUNS_DIR / "R11.0_em0_lu20t_rigid" / "result.npz").exists() else np.load(RUNS_DIR / "R11.0_em0_gpu_rigid" / "result.npz")["cs"]

    for n_ord in (2, 4, 6, 8, 10):
        if all((RUNS_DIR / f"R13.0_em{ei}_se_ra4_n{n_ord}" / "result.npz").exists() for ei in range(7)):
            I_se = np.zeros((len(THETAS_FINE), len(PHIS_FINE)), dtype=float)
            s_tot, w_tot, rss_max = 0.0, 0.0, 0.0
            for ei in range(7):
                tag = f"R13.0_em{ei}_se_ra4_n{n_ord}"
                r = json.loads((RUNS_DIR / tag / "row.json").read_text())
                d = np.load(RUNS_DIR / tag / "result.npz")
                I_se += resample_ring_fine_1deg(d["theta"], d["phi"], d["cs"])
                s_tot += r["solve_s"]; w_tot += r["wall_s"]; rss_max = max(rss_max, r["rss_mib"])
            d0 = np.load(RUNS_DIR / f"R13.0_em0_se_ra4_n{n_ord}" / "result.npz")["cs"]
            m_em0 = _observable_metrics(d0, dg13_rig0)
            m_7 = _observable_metrics(I_se, I_gpu13_rig)
            fit_se = fit_against_exp(I_se, chi_exp, mirror_col=ref_mirror, sigma_ang=sigma_ang, fixed_shift=shift_rig)
            maps_save[f"chi_se13_ra4_n{n_ord}"] = fit_se["chi"]
            div_rows.append({
                "scope": "R13.0_full7_rigid", "radius_a": 13.0, "ra_cutoff": 4, "order": n_ord,
                "eps2_em0_pct": round(m_em0["eps2_pct"], 4), "eps2_full7_pct": round(m_7["eps2_pct"], 4),
                "R_a_exp": round(fit_se["R_a"], 4), "pearson_r_exp": round(fit_se["pearson_r"], 4),
                "solve_s": round(s_tot, 3), "wall_s": round(w_tot, 3), "rss_mib": round(rss_max, 1),
            })
        t11 = f"R11.0_em0_se_ra4_n{n_ord}"
        if (RUNS_DIR / t11 / "result.npz").exists():
            r = json.loads((RUNS_DIR / t11 / "row.json").read_text())
            m = _observable_metrics(np.load(RUNS_DIR / t11 / "result.npz")["cs"], dl11_rig0)
            div_rows.append({
                "scope": "R11.0_em0_rigid", "radius_a": 11.0, "ra_cutoff": 4, "order": n_ord,
                "eps2_em0_pct": round(m["eps2_pct"], 4), "eps2_full7_pct": "", "R_a_exp": "", "pearson_r_exp": "",
                "solve_s": r["solve_s"], "wall_s": r["wall_s"], "rss_mib": r["rss_mib"],
            })
    for n_ord in (2, 4, 6):
        t6 = f"R13.0_em0_se_ra6_n{n_ord}"
        if (RUNS_DIR / t6 / "result.npz").exists():
            r = json.loads((RUNS_DIR / t6 / "row.json").read_text())
            m = _observable_metrics(np.load(RUNS_DIR / t6 / "result.npz")["cs"], dg13_rig0)
            div_rows.append({
                "scope": "R13.0_em0_rigid_ra6", "radius_a": 13.0, "ra_cutoff": 6, "order": n_ord,
                "eps2_em0_pct": round(m["eps2_pct"], 4), "eps2_full7_pct": "", "R_a_exp": "", "pearson_r_exp": "",
                "solve_s": r["solve_s"], "wall_s": r["wall_s"], "rss_mib": r["rss_mib"],
            })
    for n_ord in (2, 4, 6, 8):
        for rad_tag, ref_cs in [("R11.0", dg11_dw0), ("R13.0", dg13_dw0)]:
            tdw = f"{rad_tag}_em0_se_dw_ra4_n{n_ord}"
            if (RUNS_DIR / tdw / "result.npz").exists():
                r = json.loads((RUNS_DIR / tdw / "row.json").read_text())
                m = _observable_metrics(np.load(RUNS_DIR / tdw / "result.npz")["cs"], ref_cs)
                div_rows.append({
                    "scope": f"{rad_tag}_em0_dw", "radius_a": float(rad_tag[1:]), "ra_cutoff": 4, "order": n_ord,
                    "eps2_em0_pct": round(m["eps2_pct"], 4), "eps2_full7_pct": "", "R_a_exp": "", "pearson_r_exp": "",
                    "solve_s": r["solve_s"], "wall_s": r["wall_s"], "rss_mib": r["rss_mib"],
                })

    np.savez_compressed(OUT_DIR / "maps.npz", **maps_save)
    with open(OUT_DIR / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(radii_rows[0].keys()))
        w.writeheader(); w.writerows(radii_rows)
    with open(OUT_DIR / "order_divergence.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(div_rows[0].keys()))
        w.writeheader(); w.writerows(div_rows)
    (OUT_DIR / "summary.json").write_text(json.dumps({
        "dataset": "TUDOdata Au2Sn/Au(111) Sn 4d (211.7 eV, CC-BY-4.0, 10.17877/TUDODATA-2026-3D1ERC)",
        "sigma_ang_deg": sigma_ang, "damping": "debye_waller_300K_Td170K",
        "radii": radii_rows, "baselines": baselines,
        "order_divergence": div_rows, "spectral": spec,
    }, indent=2))
    print("\n=== Au2Sn/Au(111) Summary (300 K Debye-Waller) ===")
    for r in radii_rows:
        print(f"  R={r['radius_a']:4.1f} A na={r['na_min']}-{r['na_max']} Nmax={r['n_max']} dense={r['dense_max_gib']:.1f}GiB vram={r['vram_max_gib']:.2f}GiB rho={r['rho_k']:.3f} R_a={r['R_a']:.4f} r={r['pearson_r']:.4f}")
    print("=== Order divergence (R=13.0 A rigid, 7 emitters, RA=4) ===")
    for r in div_rows:
        if r["scope"] == "R13.0_full7_rigid":
            print(f"  n={r['order']:2d}: eps2_full7={r['eps2_full7_pct']:9.2f}% eps2_em0={r['eps2_em0_pct']:9.2f}% R_a={r['R_a_exp']:.4f} r={r['pearson_r_exp']:+.4f}")
        elif r["scope"] == "R13.0_em0_dw":
            print(f"  [300K DW] n={r['order']:2d}: eps2_em0={r['eps2_em0_pct']:9.2f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["align", "run", "analyze", "all"], required=True)
    ap.add_argument("--pol", default="linear_qOz")
    ap.add_argument("--theta-light", type=float, default=55.0)
    ap.add_argument("--sigma-ang", type=float, default=0.55)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    pol = None if args.pol.lower() == "none" else args.pol
    if args.stage == "align": stage_align()
    elif args.stage == "run": stage_run(pol, args.theta_light, force=args.force)
    elif args.stage == "analyze": stage_analyze(args.sigma_ang)
    elif args.stage == "all":
        stage_run(pol, args.theta_light, force=args.force)
        stage_analyze(args.sigma_ang)


if __name__ == "__main__":
    main()
