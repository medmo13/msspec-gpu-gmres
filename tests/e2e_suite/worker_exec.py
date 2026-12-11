"""Isolated subprocess worker and runner for opaque-box E2E solver execution."""
from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from tests.e2e_suite import (
    BENCHMARKS_DIR,
    CONV_EYE_ROOT,
    MSSPEC_SRC,
    PHAGEN_CACHE_DIR,
    VENV_PYTHON,
    WORK_MPL,
    WORK_ROOT,
    WORK_TMP,
)
from tests.e2e_suite.telemetry import VramMonitor, check_vram_budget, parse_solver_logs


def _apply_worker_rlimit() -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    if soft != hard:
        resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))


def _assert_import_isolation() -> Path:
    import msspec

    resolved = Path(msspec.__file__).resolve()
    expected_root = MSSPEC_SRC.resolve()
    if not resolved.is_relative_to(expected_root):
        raise RuntimeError(
            f"Import isolation violation: msspec loaded from {resolved}, expected under {expected_root}"
        )
    return resolved


def _apply_calc_params(calc: Any, cfg: dict[str, Any]) -> None:
    if cfg.get("default_mode", False):
        return

    alg = cfg["algorithm"]
    if alg == "gmres":
        if cfg.get("tol") is not None:
            calc.calculation_parameters.set_parameter("linear_solver_tolerance", float(cfg["tol"]))
        if cfg.get("cap") is not None:
            calc.calculation_parameters.set_parameter("linear_solver_max_iterations", int(cfg["cap"]))
        if cfg.get("restart") is not None:
            calc.calculation_parameters.set_parameter("linear_solver_restart", int(cfg["restart"]))
        if cfg.get("fixed_steps") is not None:
            calc.calculation_parameters.set_parameter("linear_solver_fixed_steps", int(cfg["fixed_steps"]))
        if cfg.get("axial_translation") is not None:
            calc.calculation_parameters.set_parameter("linear_solver_axial_translation", bool(cfg["axial_translation"]))
        if cfg.get("threads") is not None and int(cfg["threads"]) > 0:
            calc.calculation_parameters.set_parameter("linear_solver_threads", int(cfg["threads"]))
        if cfg.get("verify") is not None:
            calc.calculation_parameters.set_parameter("linear_solver_verify", bool(cfg["verify"]))
        if cfg.get("diagnostics") is not None:
            calc.calculation_parameters.set_parameter("linear_solver_diagnostics", bool(cfg["diagnostics"]))
        if cfg.get("iterate_dump") is not None:
            calc.calculation_parameters.set_parameter("linear_solver_iterate_dump", bool(cfg["iterate_dump"]))

    params = cfg.get("params") or {}
    group_map = {
        "source": "source_parameters",
        "muffintin": "muffintin_parameters",
        "tmatrix": "tmatrix_parameters",
        "detector": "detector_parameters",
        "calculation": "calculation_parameters",
        "spectroscopy": "spectroscopy_parameters",
    }
    for group_key, attr_name in group_map.items():
        group_vals = params.get(group_key)
        if not group_vals:
            continue
        target = getattr(calc, attr_name)
        for p_name, p_val in group_vals.items():
            target.set_parameter(p_name, p_val)


def _attach_timings_and_cache(calc: Any, cfg: dict[str, Any]) -> tuple[list[float], list[int], list[float]]:
    ph_calls: list[float] = []
    ph_hits: list[int] = []
    sp_calls: list[float] = []

    if cfg.get("phagen_cache", False):
        bench_str = str(BENCHMARKS_DIR)
        if bench_str not in sys.path:
            sys.path.insert(0, bench_str)
        from phagen_cache import wrap_calc_phagen

        cache_dir = cfg.get("phagen_cache_dir") or str(PHAGEN_CACHE_DIR)
        wrap_calc_phagen(calc, cache_dir, phagen_calls_list=ph_calls, hit_flags_list=ph_hits)
    else:
        orig_ph = calc.run_phagen

        def timed_ph() -> Any:
            t0 = time.perf_counter()
            res = orig_ph()
            ph_calls.append(time.perf_counter() - t0)
            ph_hits.append(0)
            return res

        calc.run_phagen = timed_ph

    orig_sp = calc.run_spec

    def timed_sp(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        res = orig_sp(*args, **kwargs)
        sp_calls.append(time.perf_counter() - t0)
        return res

    calc.run_spec = timed_sp
    return ph_calls, ph_hits, sp_calls


def _build_grid(scan_cfg: dict[str, Any]) -> dict[str, Any]:
    scan_kind = scan_cfg["scan_kind"]
    if scan_kind == "polar":
        th_spec = scan_cfg.get("theta_linspace", [-90.0, 89.0, 180])
        theta = np.linspace(float(th_spec[0]), float(th_spec[1]), int(th_spec[2]))
        return {"theta": theta, "phi": float(scan_cfg.get("phi", 0.0))}
    if scan_kind == "azimuthal":
        if "phi_linspace" in scan_cfg:
            ph_spec = scan_cfg["phi_linspace"]
            phi = np.linspace(float(ph_spec[0]), float(ph_spec[1]), int(ph_spec[2]))
        else:
            phi = np.linspace(0.0, 358.0, 180)
        return {"theta": float(scan_cfg.get("theta", 40.0)), "phi": phi}
    if scan_kind == "stereo":
        th_spec = scan_cfg.get("theta_linspace", [0.0, 90.0, 46])
        ph_spec = scan_cfg.get("phi_linspace", [0.0, 360.0, 181])
        return {
            "theta": np.linspace(float(th_spec[0]), float(th_spec[1]), int(th_spec[2])),
            "phi": np.linspace(float(ph_spec[0]), float(ph_spec[1]), int(ph_spec[2])),
        }
    if scan_kind == "energy":
        return {"theta": float(scan_cfg.get("theta", 0.0)), "phi": float(scan_cfg.get("phi", 0.0))}
    raise ValueError(f"Unsupported scan_kind: {scan_kind}")


def _run_worker_main(cfg_path: Path) -> int:
    sys.dont_write_bytecode = True
    _apply_worker_rlimit()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    src_str = str(MSSPEC_SRC)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    _assert_import_isolation()
    from msspec.calculator import MSSPEC
    from msspec.iodata import Data
    from tests.e2e_suite.clusters import build_cluster_by_spec

    mode = cfg.get("mode", "scan")
    if mode == "eig_reject":
        try:
            MSSPEC(spectroscopy="EIG", algorithm="gmres", folder=cfg["folder"], txt=None)
        except ValueError as exc:
            np.savez(cfg["out_npz"], rejected=np.asarray([1], dtype=np.int32))
            print(f"PY_EIG_REJECT ok=1 msg={exc}", flush=True)
            return 0
        print("PY_EIG_REJECT ok=0 msg=ValueError_not_raised", flush=True)
        return 2

    cluster = build_cluster_by_spec(cfg["cluster"])
    if cluster is None:
        print("PY_SKIP reason=cluster_unavailable", flush=True)
        return 3

    alg = cfg["algorithm"]
    pol = cfg.get("polarization", None)
    calc_kwargs: dict[str, Any] = {
        "spectroscopy": cfg.get("spectroscopy", "PED"),
        "algorithm": alg,
        "folder": cfg["folder"],
        "txt": None,
    }
    if pol is not None:
        calc_kwargs["polarization"] = pol

    calc = MSSPEC(**calc_kwargs)
    save_dict: dict[str, Any] = {"natoms": np.asarray(len(cluster), dtype=np.int32)}

    try:
        _apply_calc_params(calc, cfg)
        calc.set_atoms(cluster)
        ph_calls, ph_hits, sp_calls = _attach_timings_and_cache(calc, cfg)

        malloc = cfg.get("malloc") or {"NPH_M": 200000, "NDIM_M": 400000}

        if mode == "sequential_suite":
            # T3-05: C1 polar -> C1 stereo -> set_atoms(C2) -> C2 polar on one calc instance.
            tw0 = time.perf_counter()
            d0 = calc.get_theta_scan(
                level="3p", theta=np.linspace(-90.0, 89.0, 180), phi=0.0, kinetic_energy=150.0, malloc=malloc
            )
            ds0 = d0.get_last_dset()
            save_dict["cs_0"] = np.asarray(ds0.cross_section, dtype=np.float64)
            save_dict["theta_0"] = np.asarray(ds0.theta, dtype=np.float64)

            d1 = calc.get_theta_phi_scan(
                level="3p",
                theta=np.linspace(0.0, 90.0, 46),
                phi=np.linspace(0.0, 360.0, 181),
                kinetic_energy=150.0,
                malloc={"NPH_M": 200000, "NDIM_M": 400000},
            )
            ds1 = d1.get_last_dset()
            save_dict["cs_1"] = np.asarray(ds1.cross_section, dtype=np.float64)
            save_dict["theta_1"] = np.asarray(ds1.theta, dtype=np.float64)
            save_dict["phi_1"] = np.asarray(ds1.phi, dtype=np.float64)

            c2_cluster = build_cluster_by_spec({"kind": "baseline", "case_id": "C2_cu111_r75"})
            calc.set_atoms(c2_cluster)
            d2 = calc.get_theta_scan(
                level="3p", theta=np.linspace(-90.0, 89.0, 180), phi=0.0, kinetic_energy=150.0, malloc=malloc
            )
            ds2 = d2.get_last_dset()
            save_dict["cs_2"] = np.asarray(ds2.cross_section, dtype=np.float64)
            save_dict["theta_2"] = np.asarray(ds2.theta, dtype=np.float64)
            wall_s = time.perf_counter() - tw0
            nlmax = int(getattr(calc.phagenio, "nlmax", 0) or 0)
        else:
            scans = cfg.get("scans") or [cfg["scan"]]
            tw0 = time.perf_counter()
            last_data = None
            for idx, sc in enumerate(scans):
                t_sc0 = time.perf_counter()
                ph0 = len(ph_calls)
                sp0 = len(sp_calls)
                grid = _build_grid(sc)
                level = sc["level"]
                ke = sc["ke"]
                sk = sc["scan_kind"]
                if sk == "polar":
                    last_data = calc.get_theta_scan(
                        level=level, theta=grid["theta"], phi=grid["phi"], kinetic_energy=ke, malloc=malloc
                    )
                elif sk == "azimuthal":
                    last_data = calc.get_phi_scan(
                        level=level, theta=grid["theta"], phi=grid["phi"], kinetic_energy=ke, malloc=malloc
                    )
                elif sk == "stereo":
                    last_data = calc.get_theta_phi_scan(
                        level=level, theta=grid["theta"], phi=grid["phi"], kinetic_energy=ke, malloc=malloc
                    )
                elif sk == "energy":
                    last_data = calc.get_energy_scan(
                        level=level, theta=grid["theta"], phi=grid["phi"], kinetic_energy=ke, malloc=malloc
                    )
                ds = last_data.get_last_dset()
                e_wall = time.perf_counter() - t_sc0
                e_ph = float(sum(ph_calls[ph0:]))
                e_sp = float(sum(sp_calls[sp0:]))
                save_dict[f"cs_{idx}"] = np.asarray(ds.cross_section, dtype=np.float64)
                save_dict[f"theta_{idx}"] = np.asarray(ds.theta, dtype=np.float64)
                save_dict[f"phi_{idx}"] = np.asarray(ds.phi, dtype=np.float64)
                save_dict[f"energy_{idx}"] = np.asarray(ds.energy, dtype=np.float64)
                if idx == 0:
                    save_dict["cs"] = save_dict["cs_0"]
                    save_dict["theta"] = save_dict["theta_0"]
                    save_dict["phi"] = save_dict["phi_0"]
                    save_dict["energy"] = save_dict["energy_0"]
                print(
                    f"PY_ENERGY_TIMING idx={idx} wall_s={e_wall:.6f} phagen_s={e_ph:.6f} spec_s={e_sp:.6f}",
                    flush=True,
                )

            wall_s = time.perf_counter() - tw0
            nlmax = int(getattr(calc.phagenio, "nlmax", 0) or 0)

            if mode == "hdf5_roundtrip" and last_data is not None:
                h5_path = Path(cfg["h5_path"])
                h5_path.parent.mkdir(parents=True, exist_ok=True)
                last_data.save(str(h5_path))
                loaded = Data.load(str(h5_path))
                ds_orig = last_data.get_last_dset()
                ds_load = loaded.get_last_dset()
                bit_exact = (
                    np.array_equal(ds_orig.cross_section, ds_load.cross_section)
                    and np.array_equal(ds_orig.theta, ds_load.theta)
                    and np.array_equal(ds_orig.phi, ds_load.phi)
                    and np.array_equal(ds_orig.energy, ds_load.energy)
                )
                save_dict["h5_bit_exact"] = np.asarray([1 if bit_exact else 0], dtype=np.int32)

        save_dict["nlmax"] = np.asarray(nlmax, dtype=np.int32)
        ph_s = float(sum(ph_calls))
        ph_hit = int(ph_hits[0]) if ph_hits else 0
        sp_s = float(sum(sp_calls))
        rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        print(
            f"PY_DONE natoms={len(cluster)} nlmax={nlmax} wall_s={wall_s:.6f} "
            f"phagen_s={ph_s:.6f} phagen_hit={ph_hit} spec_s={sp_s:.6f} rss_mib={rss_mib:.3f}",
            flush=True,
        )
    finally:
        if "cs" in save_dict or "cs_0" in save_dict:
            Path(cfg["out_npz"]).parent.mkdir(parents=True, exist_ok=True)
            np.savez(cfg["out_npz"], **save_dict)
        calc.shutdown()
        if mode == "hdf5_roundtrip":
            folder_exists = Path(cfg["folder"]).exists()
            print(f"PY_SHUTDOWN folder_exists={int(folder_exists)}", flush=True)
    return 0


def run_isolated_job(
    job_name: str,
    cfg: dict[str, Any],
    *,
    env_extra: dict[str, Any] | None = None,
    work_dir: Path | None = None,
    timeout: int = 600,
    omp_threads: int = 1,
    openblas_threads: int = 1,
    keep_calc_folder: bool = False,
) -> dict[str, Any]:
    """Execute a single solver job in an isolated subprocess with clean env and VRAM polling."""
    WORK_TMP.mkdir(parents=True, exist_ok=True)
    WORK_MPL.mkdir(parents=True, exist_ok=True)
    base_work = work_dir or (WORK_ROOT / "jobs" / job_name)
    base_work.mkdir(parents=True, exist_ok=True)

    calc_folder = base_work / "calc"
    shutil.rmtree(calc_folder, ignore_errors=True)
    out_npz = base_work / "result.npz"
    if out_npz.exists():
        out_npz.unlink()
    cfg_path = base_work / "worker_cfg.json"

    worker_cfg = dict(cfg)
    worker_cfg["folder"] = str(calc_folder)
    worker_cfg["out_npz"] = str(out_npz)
    if worker_cfg.get("mode") == "hdf5_roundtrip" and "h5_path" not in worker_cfg:
        worker_cfg["h5_path"] = str(base_work / "roundtrip.h5")
    cfg_path.write_text(json.dumps(worker_cfg, indent=2), encoding="utf-8")

    # Scrub all MSSPEC_* environment variables before applying explicit overrides.
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("MSSPEC_"):
            del env[k]

    env["TMPDIR"] = str(WORK_TMP)
    env["MPLCONFIGDIR"] = str(WORK_MPL)
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["OPENBLAS_NUM_THREADS"] = str(openblas_threads)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    existing_pp = env.get("PYTHONPATH", "")
    root_str = str(CONV_EYE_ROOT)
    env["PYTHONPATH"] = f"{root_str}:{existing_pp}" if existing_pp else root_str

    if env_extra:
        for k, v in env_extra.items():
            env[str(k)] = str(v)

    timed_out = False
    t0 = time.perf_counter()
    with VramMonitor(interval_s=0.15) as vmon:
        try:
            proc = subprocess.run(
                [VENV_PYTHON, "-W", "ignore", "-m", "tests.e2e_suite.worker_exec", str(cfg_path)],
                cwd=str(CONV_EYE_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            rc = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -9
            stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    sub_wall_s = time.perf_counter() - t0

    if not keep_calc_folder:
        shutil.rmtree(calc_folder, ignore_errors=True)

    combined = stdout + "\n" + stderr
    (base_work / "worker.log").write_text(combined, encoding="utf-8")
    parsed = parse_solver_logs(combined)

    gm_list = parsed["gpu_gmres"]
    solver_vram_mb = max((float(g.get("vram_mb", 0.0)) for g in gm_list), default=0.0)
    vram_ok, effective_vram_mb = check_vram_budget(solver_vram_mb, vmon.peak_mib)

    npz_data = None
    if rc == 0 and out_npz.exists():
        with np.load(out_npz) as npz:
            npz_data = {k: npz[k].copy() for k in npz.files}

    return {
        "job_name": job_name,
        "rc": rc,
        "timed_out": timed_out,
        "stdout": stdout,
        "stderr": stderr,
        "log": combined,
        "parsed": parsed,
        "sub_wall_s": sub_wall_s,
        "smi_base_mb": vmon.base_mib,
        "smi_peak_mb": vmon.peak_mib,
        "smi_delta_mb": vmon.delta_mib,
        "solver_vram_mb": solver_vram_mb,
        "effective_vram_mb": effective_vram_mb,
        "vram_ok": vram_ok,
        "calc_folder": str(calc_folder),
        "out_npz": str(out_npz),
        "data": npz_data,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: worker_exec.py <cfg.json>")
    raise SystemExit(_run_worker_main(Path(sys.argv[1])))
