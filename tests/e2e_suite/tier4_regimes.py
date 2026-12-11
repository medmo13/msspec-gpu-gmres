"""Tier 4 39-Regime Baseline & Extended Experimental Benchmark Gate."""
from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from tests.e2e_suite import PHAGEN_CACHE_DIR, WORK_ROOT
from tests.e2e_suite.clusters import AU2SN_RAW_MS, BASELINE_CASES, build_cluster_by_spec
from tests.e2e_suite.metrics import compute_5_metrics, validate_coordinate_parity, validate_cross_section
from tests.e2e_suite.regimes import (
    BASELINE_REGIMES,
    CONFIG_SPECS,
    EXTENDED_REGIMES,
    SMOKE_REGIME_KEYS,
    validate_regimes_against_csv,
)
from tests.e2e_suite.telemetry import check_host_clean
from tests.e2e_suite.tier1_features import make_canonical_ref_key
from tests.e2e_suite.worker_exec import run_isolated_job

_TIER4_WORK = WORK_ROOT / "tier4"
_TIER4_PHAGEN_CACHE = PHAGEN_CACHE_DIR / "tier4"


def _build_scan_cfg(case_id: str, scan: str) -> dict[str, Any]:
    c = BASELINE_CASES[case_id]
    if scan == "stereo":
        return {
            "scan_kind": "stereo",
            "level": c["level"],
            "ke": float(c["ke"]),
            "theta_linspace": [0.0, 90.0, 46],
            "phi_linspace": [0.0, 360.0, 181],
        }
    return {
        "scan_kind": "polar",
        "level": c["level"],
        "ke": float(c["ke"]),
        "theta_linspace": [-90.0, 89.0, 180],
        "phi": 0.0,
    }


def _prime_phagen_cache_for_case(case_id: str, cache_dir: Path, primed_cases: set[str]) -> None:
    if case_id in primed_cases:
        return
    scan_cfg = _build_scan_cfg(case_id, "polar")
    spec = CONFIG_SPECS["BEST_P3_gpuPost"]
    cfg = {
        "mode": "scan",
        "cluster": {"kind": "baseline", "case_id": case_id},
        "algorithm": "gmres",
        "default_mode": False,
        "tol": 1e-3,
        "cap": 60,
        "restart": 6,
        "phagen_cache": True,
        "phagen_cache_dir": str(cache_dir),
        "scan": scan_cfg,
    }
    run_isolated_job(
        f"prime_{case_id}",
        cfg,
        env_extra=spec["env"],
        work_dir=_TIER4_WORK / "prime" / case_id,
        timeout=300,
    )
    primed_cases.add(case_id)


def _get_or_compute_baseline_ref(
    case_id: str,
    scan: str,
    ref_type: str,
    ref_cache_dir: Path,
    mem_cache: dict[tuple[str, str, str], dict[str, Any]],
    shared_refs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    key = (case_id, scan, ref_type)
    if key in mem_cache:
        return mem_cache[key]

    npz_path = ref_cache_dir / f"{case_id}_{scan}_{ref_type}.npz"
    scan_cfg = _build_scan_cfg(case_id, scan)
    if ref_type == "cpu_lu":
        cfg = {
            "mode": "scan",
            "cluster": {"kind": "baseline", "case_id": case_id},
            "algorithm": "inversion",
            "default_mode": False,
            "scan": scan_cfg,
        }
        env_extra = None
    elif ref_type == "mp32_ref_tol4":
        cfg = {
            "mode": "scan",
            "cluster": {"kind": "baseline", "case_id": case_id},
            "algorithm": "gmres",
            "default_mode": False,
            "tol": 1e-4,
            "cap": 60,
            "restart": 6,
            "scan": scan_cfg,
        }
        env_extra = CONFIG_SPECS["mp32_ref_tol4"]["env"]
    else:
        raise ValueError(f"Unknown ref_type: {ref_type}")

    ckey = make_canonical_ref_key(cfg, env_extra)
    if shared_refs is not None and ckey in shared_refs:
        res = shared_refs[ckey]
    else:
        res = run_isolated_job(
            f"ref_{case_id}_{scan}_{ref_type}",
            cfg,
            env_extra=env_extra,
            work_dir=_TIER4_WORK / "refs_work" / f"{case_id}_{scan}_{ref_type}",
            timeout=1800 if ref_type == "cpu_lu" else 900,
            openblas_threads=8 if ref_type == "cpu_lu" else 1,
        )
        if shared_refs is not None and res["rc"] == 0 and res["data"] is not None:
            shared_refs[ckey] = res

    if res["rc"] == 0 and res["data"] is not None:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz_path, **res["data"])
    mem_cache[key] = res
    return res


def _extract_timing_and_vram(res: dict[str, Any]) -> dict[str, Any]:
    parsed = res["parsed"]
    gm_list = parsed["gpu_gmres"]
    gp_list = parsed["gpu_post"]
    ms_list = parsed["msspec_timing"]
    pd = parsed["py_done"]

    if gm_list:
        gsolve_s = float(sum(float(g.get("solve_s", 0.0)) for g in gm_list)) if len(gm_list) > 1 else float(gm_list[0].get("solve_s", 0.0))
        setup_s = float(np.mean([float(g.get("setup_s", 0.0)) for g in gm_list]))
        iters_max = max(int(g.get("iters_max", 0)) for g in gm_list)
        n_mat = int(gm_list[0].get("n", 0))
        na = int(gm_list[0].get("na", 0))
        nrhs = int(gm_list[0].get("nrhs", 0))
        solver_vram_mb = max(float(g.get("vram_mb", 0.0)) for g in gm_list)
    else:
        gsolve_s = float(ms_list[0]["solve_s"]) if ms_list else float(pd.get("spec_s", 0.0))
        setup_s = float(ms_list[0]["tree_setup_s"]) if ms_list else 0.0
        iters_max = 0
        n_mat = int(ms_list[0]["n"]) if ms_list else 0
        na = int(ms_list[0]["na"]) if ms_list else int(pd.get("natoms", 0))
        nrhs = 0
        solver_vram_mb = 0.0

    post_gpu_s = float(sum(float(g.get("post_gpu_s", 0.0)) for g in gp_list))
    wall_s = float(pd.get("wall_s", res["sub_wall_s"]))
    phagen_s = float(pd.get("phagen_s", 0.0))
    return {
        "gsolve_s": gsolve_s,
        "setup_s": setup_s,
        "post_gpu_s": post_gpu_s,
        "phagen_s": phagen_s,
        "wall_s": wall_s,
        "iters_max": iters_max,
        "n": n_mat,
        "na": na,
        "nrhs": nrhs,
        "solver_vram_mb": solver_vram_mb,
        "smi_peak_mb": res["smi_peak_mb"],
        "smi_delta_mb": res["smi_delta_mb"],
        "effective_vram_mb": res["effective_vram_mb"],
    }


def _evaluate_extended_regime(
    ext: dict[str, Any],
    *,
    cache_dir: Path,
    allow_busy_host: bool,
    host_clean: bool,
    timing_margin: float,
) -> dict[str, Any]:
    cl_spec = ext["cluster"]
    cl = build_cluster_by_spec(cl_spec)
    if cl is None:
        return {
            "id": ext["id"],
            "suite": ext["suite"],
            "status": "SKIP",
            "reason": f"Missing read-only input file ({AU2SN_RAW_MS})",
            "passed": True,
        }

    # Build scans list (exp_cu807 runs 2 phi scans in 1 calc session)
    if ext["scan_kind"] == "polar" and "phis" in ext:
        scans = [
            {
                "scan_kind": "polar",
                "level": ext["level"],
                "ke": ext["ke"],
                "theta_linspace": ext["theta_linspace"],
                "phi": float(p),
            }
            for p in ext["phis"]
        ]
    else:
        sc: dict[str, Any] = {
            "scan_kind": ext["scan_kind"],
            "level": ext["level"],
            "ke": ext["ke"],
        }
        for k in ("theta_linspace", "phi_linspace", "theta", "phi"):
            if k in ext:
                sc[k] = ext[k]
        scans = [sc]

    base_cfg = {
        "mode": "scan",
        "cluster": cl_spec,
        "polarization": ext.get("polarization"),
        "params": ext.get("params", {}),
        "malloc": ext.get("malloc"),
        "phagen_cache": ext.get("phagen_cache", True),
        "phagen_cache_dir": str(cache_dir),
        "scans": scans,
    }

    # Prime PHAGEN cache if requested so timing matches cached extended benchmarks
    if ext.get("phagen_cache", True):
        run_isolated_job(
            f"ext_prime_{ext['id']}",
            {**base_cfg, "algorithm": "gmres", "default_mode": False, "tol": ext["tol"], "cap": ext["cap"], "restart": ext["restart"]},
            env_extra=ext["env"],
            work_dir=_TIER4_WORK / "ext_prime" / ext["id"],
            timeout=900,
        )

    if ext["ref_type"] == "cpu_lu":
        ref_cfg = {**base_cfg, "algorithm": "inversion", "default_mode": False}
        ref_res = run_isolated_job(
            f"ext_ref_{ext['id']}",
            ref_cfg,
            work_dir=_TIER4_WORK / "ext_refs" / ext["id"],
            timeout=1800,
            openblas_threads=8,
        )
    else:
        ref_cfg = {**base_cfg, "algorithm": "gmres", "default_mode": False, "tol": 1e-4, "cap": 60, "restart": 6}
        ref_res = run_isolated_job(
            f"ext_ref_{ext['id']}",
            ref_cfg,
            env_extra=CONFIG_SPECS["mp32_ref_tol4"]["env"],
            work_dir=_TIER4_WORK / "ext_refs" / ext["id"],
            timeout=1800,
        )

    test_cfg = {
        **base_cfg,
        "algorithm": "gmres",
        "default_mode": False,
        "tol": ext["tol"],
        "cap": ext["cap"],
        "restart": ext["restart"],
    }
    test_res = run_isolated_job(
        f"ext_{ext['id']}",
        test_cfg,
        env_extra=ext["env"],
        work_dir=_TIER4_WORK / "ext_runs" / ext["id"],
        timeout=1200,
    )

    if test_res["rc"] != 0 or test_res["data"] is None or ref_res["rc"] != 0 or ref_res["data"] is None:
        return {
            "id": ext["id"],
            "suite": ext["suite"],
            "status": "ERROR",
            "rc": test_res["rc"],
            "ref_rc": ref_res["rc"],
            "passed": False,
        }

    # Combine multi-phi scans (e.g. exp_cu807) for accuracy check
    cs_parts = [test_res["data"][f"cs_{i}"] for i in range(len(scans))]
    ref_parts = [ref_res["data"][f"cs_{i}"] for i in range(len(scans))]
    cs_comb = np.concatenate(cs_parts) if len(cs_parts) > 1 else cs_parts[0]
    ref_comb = np.concatenate(ref_parts) if len(ref_parts) > 1 else ref_parts[0]
    ok_cs, msg_cs = validate_cross_section(cs_comb)
    met = compute_5_metrics(cs_comb, ref_comb, is_polar=False)
    tv = _extract_timing_and_vram(test_res)
    # For multi-phi exp_cu807, baseline_gsolve_s is solve_phi0_s (first GPU_GMRES call)
    gsolve_cmp = float(test_res["parsed"]["gpu_gmres"][0]["solve_s"]) if (len(scans) > 1 and test_res["parsed"]["gpu_gmres"]) else tv["gsolve_s"]

    acc_ok = ok_cs and (met["eps_2"] < 0.10)
    vram_ok = test_res["vram_ok"]
    reg_ok = (gsolve_cmp <= ext["baseline_gsolve_s"] * (1.0 + timing_margin)) and (
        tv["wall_s"] <= ext["baseline_wall_s"] * (1.0 + timing_margin)
    )
    timing_gate_ok = reg_ok or (allow_busy_host and not host_clean)
    passed = acc_ok and vram_ok and timing_gate_ok
    return {
        "id": ext["id"],
        "suite": ext["suite"],
        "status": "OK" if passed else ("REGRESSION" if (acc_ok and vram_ok) else "FAIL"),
        "passed": passed,
        "eps_2": met["eps_2"],
        "eps_2_pct": met["eps_2_pct"],
        "eps_inf": met["eps_inf"],
        "one_minus_r": met["one_minus_r"],
        "gsolve_s": gsolve_cmp,
        "baseline_gsolve_s": ext["baseline_gsolve_s"],
        "wall_s": tv["wall_s"],
        "baseline_wall_s": ext["baseline_wall_s"],
        "speedup_gsolve": ext["baseline_gsolve_s"] / max(gsolve_cmp, 1e-9),
        "speedup_wall": ext["baseline_wall_s"] / max(tv["wall_s"], 1e-9),
        "vram_mb": tv["solver_vram_mb"],
        "effective_vram_mb": tv["effective_vram_mb"],
        "vram_ok": vram_ok,
        "timing_ok": reg_ok,
        "reason": msg_cs if not ok_cs else "",
    }


def run_tier4(
    *,
    smoke: bool = False,
    dry_run: bool = False,
    extended: bool = False,
    extended_full: bool = False,
    allow_busy_host: bool = False,
    timing_margin: float = 0.0,
    output_dir: Path | None = None,
    shared_refs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    csv_check = validate_regimes_against_csv()

    if smoke:
        smoke_set = set(SMOKE_REGIME_KEYS)
        selected_baseline = [r for r in BASELINE_REGIMES if (r["case"], r["scan"], r["config"]) in smoke_set]
    else:
        selected_baseline = list(BASELINE_REGIMES)

    selected_extended: list[dict[str, Any]] = []
    if extended or extended_full:
        selected_extended = [e for e in EXTENDED_REGIMES if (extended_full or e.get("anchor", True))]

    if dry_run:
        baseline_clusters: dict[str, int] = {}
        for r in selected_baseline:
            cid = r["case"]
            if cid not in baseline_clusters:
                cl = build_cluster_by_spec({"kind": "baseline", "case_id": cid})
                assert cl is not None and len(cl) == BASELINE_CASES[cid]["expected_na"]
                baseline_clusters[cid] = len(cl)

        ext_checks: dict[str, Any] = {}
        for ext in selected_extended:
            cl = build_cluster_by_spec(ext["cluster"])
            if cl is None:
                ext_checks[ext["id"]] = {"status": "SKIP", "reason": f"missing {AU2SN_RAW_MS}"}
            else:
                assert len(cl) == ext["expected_na"], f"{ext['id']} na={len(cl)} != {ext['expected_na']}"
                ext_checks[ext["id"]] = {"status": "READY", "na": len(cl)}

        return {
            "tier": "tier4",
            "dry_run": True,
            "smoke": smoke,
            "extended": extended or extended_full,
            "extended_full": extended_full,
            "csv_validation": csv_check,
            "baseline_selected_count": len(selected_baseline),
            "baseline_clusters_verified": baseline_clusters,
            "extended_selected_count": len(selected_extended),
            "extended_clusters_verified": ext_checks,
            "passed": True,
        }

    host_check = check_host_clean(allow_busy_host=allow_busy_host)
    if host_check["status"] == "CONTENTION_FAIL":
        return {
            "tier": "tier4",
            "dry_run": False,
            "passed": False,
            "host_check": host_check,
            "reason": f"Host/GPU contention gate failed: {host_check['reasons']}",
        }

    # Fresh per-session reference cache and PHAGEN cache
    ref_cache_dir = _TIER4_WORK / "session_refs"
    shutil.rmtree(ref_cache_dir, ignore_errors=True)
    ref_cache_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(_TIER4_PHAGEN_CACHE, ignore_errors=True)
    _TIER4_PHAGEN_CACHE.mkdir(parents=True, exist_ok=True)

    # Quick warmup so CUDA context initialization does not penalize regime #1
    run_isolated_job(
        "tier4_warmup",
        {
            "mode": "scan",
            "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
            "algorithm": "gmres",
            "default_mode": False,
            "tol": 1e-3,
            "cap": 60,
            "restart": 6,
            "scan": _build_scan_cfg("C1_cu111_r45", "polar"),
        },
        env_extra=CONFIG_SPECS["K3_v3"]["env"],
        work_dir=_TIER4_WORK / "warmup",
        timeout=180,
    )

    mem_refs: dict[tuple[str, str, str], dict[str, Any]] = {}
    primed_cases: set[str] = set()
    rows: list[dict[str, Any]] = []

    for reg in selected_baseline:
        cid = reg["case"]
        sc = reg["scan"]
        cfg_name = reg["config"]
        ref_res = _get_or_compute_baseline_ref(cid, sc, reg["ref"], ref_cache_dir, mem_refs, shared_refs=shared_refs)
        if reg["phagen_cache"]:
            _prime_phagen_cache_for_case(cid, _TIER4_PHAGEN_CACHE, primed_cases)

        worker_cfg = {
            "mode": "scan",
            "cluster": {"kind": "baseline", "case_id": cid},
            "algorithm": "gmres",
            "default_mode": False,
            "tol": reg["tol"],
            "cap": reg["cap"],
            "restart": reg["restart"],
            "phagen_cache": reg["phagen_cache"],
            "phagen_cache_dir": str(_TIER4_PHAGEN_CACHE),
            "scan": _build_scan_cfg(cid, sc),
        }
        job_name = f"r{reg['id']:02d}_{cid}_{sc}_{cfg_name}"
        res = run_isolated_job(
            job_name,
            worker_cfg,
            env_extra=reg["env"],
            work_dir=_TIER4_WORK / "runs" / job_name,
            timeout=600,
        )

        tv = _extract_timing_and_vram(res)
        ok_status = res["rc"] == 0 and res["data"] is not None and ref_res["rc"] == 0 and ref_res["data"] is not None
        if ok_status:
            cs = res["data"]["cs"]
            ref_cs = ref_res["data"]["cs"]
            theta = res["data"].get("theta")
            ok_cs, msg_cs = validate_cross_section(cs, expected_len=reg["n_dirs"])
            ok_th, msg_th = validate_coordinate_parity(theta, ref_res["data"].get("theta"), "theta")
            met = compute_5_metrics(cs, ref_cs, theta=theta, is_polar=(sc == "polar"))
            acc_ok = ok_cs and ok_th and (met["eps_2"] < 0.10)
            coord_msg = "" if (ok_cs and ok_th) else f"{msg_cs}; {msg_th}"
        else:
            met = {"eps_2": float("nan"), "eps_2_pct": float("nan"), "eps_inf": float("nan"),
                   "eps_inf_pct": float("nan"), "R_pendry": float("nan"), "R2": float("nan"), "one_minus_r": float("nan")}
            acc_ok = False
            coord_msg = f"rc={res['rc']}, ref_rc={ref_res['rc']}"

        vram_ok = res["vram_ok"]
        gsolve_s = tv["gsolve_s"]
        wall_s = tv["wall_s"]
        base_g = reg["baseline_gsolve_s"]
        base_w = reg["baseline_wall_s"]
        timing_ok = (gsolve_s <= base_g * (1.0 + timing_margin)) and (wall_s <= base_w * (1.0 + timing_margin))
        timing_gate_ok = True if smoke else (timing_ok or (allow_busy_host and not host_check["clean"]))
        passed = ok_status and acc_ok and vram_ok and timing_gate_ok

        status_str = "ok" if passed else ("regression" if (ok_status and acc_ok and vram_ok) else "fail")
        row = {
            "id": reg["id"],
            "case": cid,
            "scan": sc,
            "config": cfg_name,
            "source": reg["source"],
            "ref": reg["ref"],
            "status": status_str,
            "passed": passed,
            "eps_2": met["eps_2"],
            "eps_2_pct": met["eps_2_pct"],
            "eps_inf": met["eps_inf"],
            "R_pendry": None if math.isnan(met["R_pendry"]) else met["R_pendry"],
            "R2": met["R2"],
            "one_minus_r": met["one_minus_r"],
            "gsolve_s": round(gsolve_s, 6),
            "baseline_gsolve_s": base_g,
            "speedup_gsolve": round(base_g / max(gsolve_s, 1e-9), 4),
            "wall_s": round(wall_s, 6),
            "baseline_wall_s": base_w,
            "speedup_wall": round(base_w / max(wall_s, 1e-9), 4),
            "vram_mb": round(tv["solver_vram_mb"], 2),
            "vram_delta_mb": round(float(tv["smi_delta_mb"] or 0.0), 2),
            "effective_vram_mb": round(float(tv["effective_vram_mb"]), 2),
            "baseline_vram_mb": reg["baseline_vram_mb"],
            "vram_ok": vram_ok,
            "timing_ok": timing_ok,
            "note": coord_msg,
        }
        rows.append(row)
        print(
            f"[TIER4 {reg['id']:02d}/39 {cid} {sc} {cfg_name}] status={status_str} "
            f"eps2={met['eps_2_pct']:.4f}% gsolve={gsolve_s:.4f}s(base={base_g:.4f}s) "
            f"wall={wall_s:.3f}s(base={base_w:.3f}s) vram={row['effective_vram_mb']:.1f}MiB",
            flush=True,
        )

    ext_rows: list[dict[str, Any]] = []
    for ext in selected_extended:
        er = _evaluate_extended_regime(
            ext,
            cache_dir=_TIER4_PHAGEN_CACHE,
            allow_busy_host=allow_busy_host,
            host_clean=host_check["clean"],
            timing_margin=timing_margin,
        )
        ext_rows.append(er)
        print(f"[TIER4-EXT {ext['id']}] status={er['status']} passed={er['passed']}", flush=True)

    all_passed = all(r["passed"] for r in rows) and all(e["passed"] for e in ext_rows)
    out_summary = {
        "tier": "tier4",
        "dry_run": False,
        "smoke": smoke,
        "extended": extended or extended_full,
        "extended_full": extended_full,
        "host_check": host_check,
        "timing_margin": timing_margin,
        "baseline_count": len(rows),
        "baseline_passed": sum(1 for r in rows if r["passed"]),
        "extended_count": len(ext_rows),
        "extended_passed": sum(1 for e in ext_rows if e["passed"]),
        "worst_eps_2_pct": max((r["eps_2_pct"] for r in rows if math.isfinite(r["eps_2_pct"])), default=0.0),
        "max_effective_vram_mb": max((r["effective_vram_mb"] for r in rows), default=0.0),
        "passed": all_passed,
        "baseline_rows": rows,
        "extended_rows": ext_rows,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "tier4_results.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
        csv_fields = [
            "id", "case", "scan", "config", "source", "ref", "status", "passed",
            "eps_2", "eps_inf", "R_pendry", "R2", "one_minus_r",
            "gsolve_s", "baseline_gsolve_s", "speedup_gsolve",
            "wall_s", "baseline_wall_s", "speedup_wall",
            "vram_mb", "vram_delta_mb", "effective_vram_mb", "vram_ok", "timing_ok",
        ]
        with (output_dir / "tier4_results.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in csv_fields})

    return out_summary
