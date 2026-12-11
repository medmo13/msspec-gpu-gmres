"""Tier 3 E2E Pairwise Cross-Feature Combination Suite (10 tests: T3-01..10)."""
from __future__ import annotations

import shutil
from typing import Any

import numpy as np

from tests.e2e_suite import PHAGEN_CACHE_DIR, WORK_ROOT
from tests.e2e_suite.clusters import BASELINE_CASES, build_cluster_by_spec
from tests.e2e_suite.metrics import compute_5_metrics, validate_cross_section
from tests.e2e_suite.tier1_features import _RefCache, _check_res_vs_ref, _scan_spec_for_case
from tests.e2e_suite.worker_exec import run_isolated_job

_TIER3_WORK = WORK_ROOT / "tier3"

_EXP_K5_P3_POST = {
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

_EXP_K3_P1_POST = {
    "MSSPEC_GPU_GMRES": "1",
    "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
    "MSSPEC_GPU_GMRES_PREC": "mp32",
    "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
    "MSSPEC_GPU_POST": "1",
    "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
}

TIER3_CATALOG: list[dict[str, Any]] = [
    {"id": "T3-01", "case": "C3_cu111_r95", "smoke": False, "desc": "Stereo + GPU_POST=1 + P3 + K5 on C3"},
    {"id": "T3-02", "case": "C1_cu111_r45", "smoke": True, "desc": "Stereo GPU_POST=1 vs GPU_POST=0 parity on C1 & C5"},
    {"id": "T3-03", "case": "C2_cu111_r75", "smoke": True, "desc": "Multi-energy single run_spec (JE=1..3) + true_ke DEF & EXP"},
    {"id": "T3-04", "case": "C2_cu111_r75", "smoke": False, "desc": "Energy scan + GPU_POST=1 + WARMSTART=1"},
    {"id": "T3-05", "case": "C1_cu111_r45", "smoke": True, "desc": "Sequential scans & cluster-change invalidation (C1->C2) in 1 process"},
    {"id": "T3-06", "case": "C1_cu111_r45", "smoke": False, "desc": "BLOCK=1 + GRAPH=1 + tree_gpu/block_3d/poly_near on C1 & C5"},
    {"id": "T3-07", "case": "C3_cu111_r95", "smoke": True, "desc": "PHAGEN cache miss vs hit + GPU_POST=1 parity & speedup"},
    {"id": "T3-08", "case": "C1_cu111_r45", "smoke": False, "desc": "Debye-Waller (debye_waller & averaged_tl) + GPU_POST=1 + P3"},
    {"id": "T3-09", "case": "C3_cu111_r95", "smoke": False, "desc": "Source compression (IMOD=0) + GPU_POST=1 + Stereo"},
    {"id": "T3-10", "case": "S4_cu111_rattled", "smoke": False, "desc": "Disorder S4 + BLOCK=1 + P2_core8 + K5"},
]


def _run_test(tid: str, refs: _RefCache) -> dict[str, Any]:
    wd = _TIER3_WORK / tid
    passed = True
    details: dict[str, Any] = {}

    if tid == "T3-01":
        sc = _scan_spec_for_case("C3_cu111_r95", "stereo")
        ref = refs.get_ref("lu_C3_stereo", "C3_cu111_r95", algorithm="inversion", default_mode=False, scan_cfg=sc)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C3_cu111_r95"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "scan": sc},
                               env_extra=_EXP_K5_P3_POST, work_dir=wd)
        ok, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, is_polar=False, expected_len=5269, check_one_minus_r=1e-5)
        has_gp = bool(res["parsed"]["gpu_post"])
        details["has_gpu_post"] = has_gp
        passed = ok and has_gp
    elif tid == "T3-02":
        sub = {}
        ok_all = True
        for cid in ("C1_cu111_r45", "C5_w110_r65"):
            sc = _scan_spec_for_case(cid, "stereo")
            env0 = {**_EXP_K3_P1_POST, "MSSPEC_GPU_POST": "0"}
            env1 = {**_EXP_K3_P1_POST, "MSSPEC_GPU_POST": "1"}
            r0 = run_isolated_job(f"{tid}_{cid}_gp0", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": cid},
                                                        "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                        "scan": sc},
                                  env_extra=env0, work_dir=wd / f"{cid}_gp0")
            r1 = run_isolated_job(f"{tid}_{cid}_gp1", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": cid},
                                                        "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                        "scan": sc},
                                  env_extra=env1, work_dir=wd / f"{cid}_gp1")
            ok, d = _check_res_vs_ref(r1, r0, eps2_limit=5e-3, is_polar=False, expected_len=5269)
            ok = ok and bool(r1["parsed"]["gpu_post"])
            ok_all = ok_all and ok
            sub[cid] = d
        passed, details = ok_all, sub
    elif tid == "T3-03":
        sc = {"scan_kind": "polar", "level": "3p", "ke": [100.0, 200.0, 3], "theta_linspace": [-90.0, 89.0, 180], "phi": 0.0}
        ref = refs.get_ref("lu_C2_me3", "C2_cu111_r75", algorithm="inversion", default_mode=True, scan_cfg=sc)
        r_def = run_isolated_job(f"{tid}_def", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C2_cu111_r75"},
                                                "algorithm": "gmres", "default_mode": True, "scan": sc},
                                 work_dir=wd / "def")
        env_exp = {**_EXP_K3_P1_POST, "MSSPEC_GPU_GMRES_WARMSTART": "1", "MSSPEC_GPU_GMRES_GRAPH": "1"}
        r_exp = run_isolated_job(f"{tid}_exp", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C2_cu111_r75"},
                                                "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                "scan": sc},
                                 env_extra=env_exp, work_dir=wd / "exp")
        ok1, d1 = _check_res_vs_ref(r_def, ref, eps2_limit=0.10, is_polar=False, expected_len=3 * 180)
        ok2, d2 = _check_res_vs_ref(r_exp, ref, eps2_limit=5e-3, is_polar=False, expected_len=3 * 180)
        per_e_ok = True
        if ok1 and ok2 and ref["data"] is not None:
            ref_cs = ref["data"]["cs"].reshape(3, 180)
            def_cs = r_def["data"]["cs"].reshape(3, 180)
            exp_cs = r_exp["data"]["cs"].reshape(3, 180)
            for ei in range(3):
                e_def = compute_5_metrics(def_cs[ei], ref_cs[ei], is_polar=False)["eps_2"]
                e_exp = compute_5_metrics(exp_cs[ei], ref_cs[ei], is_polar=False)["eps_2"]
                if not (e_def < 0.10 and e_exp < 5e-3):
                    per_e_ok = False
        passed, details = ok1 and ok2 and per_e_ok, {"def": d1, "exp": d2, "per_energy_ok": per_e_ok}
    elif tid == "T3-04":
        sc = {"scan_kind": "energy", "level": "3p", "ke": [120.0, 180.0, 5], "theta": 0.0, "phi": 0.0}
        ref = refs.get_ref("lu_C2_e5", "C2_cu111_r75", algorithm="inversion", default_mode=False, scan_cfg=sc)
        env = {**_EXP_K3_P1_POST, "MSSPEC_GPU_GMRES_WARMSTART": "1"}
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C2_cu111_r75"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "scan": sc},
                               env_extra=env, work_dir=wd)
        ok, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, is_polar=False, expected_len=5)
        ws_flags = [int(g.get("ws_used", 0)) for g in res["parsed"]["gpu_gmres"]]
        details["ws_used_flags"] = ws_flags
        ws_ok = len(ws_flags) >= 2 and all(w == 1 for w in ws_flags[1:])
        passed = ok and ws_ok
    elif tid == "T3-05":
        ref_c1_p = refs.get_ref("def_C1_polar", "C1_cu111_r45", algorithm="inversion", default_mode=True)
        ref_c1_s = refs.get_ref("def_C1_stereo", "C1_cu111_r45", algorithm="inversion", default_mode=True,
                                scan_cfg=_scan_spec_for_case("C1_cu111_r45", "stereo"))
        ref_c2_p = refs.get_ref("def_C2_polar", "C2_cu111_r75", algorithm="inversion", default_mode=True)

        r_def = run_isolated_job(f"{tid}_def", {"mode": "sequential_suite", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                "algorithm": "gmres", "default_mode": True},
                                 work_dir=wd / "def")
        r_exp = run_isolated_job(f"{tid}_exp", {"mode": "sequential_suite", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6},
                                 env_extra=_EXP_K5_P3_POST, work_dir=wd / "exp")

        def _chk_seq(run_r: dict[str, Any], lim: float) -> tuple[bool, dict[str, Any]]:
            if run_r["rc"] != 0 or run_r["data"] is None or not run_r["vram_ok"]:
                return False, {"rc": run_r["rc"], "vram_ok": run_r["vram_ok"]}
            e0 = compute_5_metrics(run_r["data"]["cs_0"], ref_c1_p["data"]["cs"], is_polar=False)["eps_2"]
            e1 = compute_5_metrics(run_r["data"]["cs_1"], ref_c1_s["data"]["cs"], is_polar=False)["eps_2"]
            e2 = compute_5_metrics(run_r["data"]["cs_2"], ref_c2_p["data"]["cs"], is_polar=False)["eps_2"]
            return (e0 < lim and e1 < lim and e2 < lim), {"eps2_c1_polar": e0, "eps2_c1_stereo": e1, "eps2_c2_polar": e2}

        ok_def, d_def = _chk_seq(r_def, 0.10)
        ok_exp, d_exp = _chk_seq(r_exp, 5e-3)
        passed, details = ok_def and ok_exp, {"def": d_def, "exp": d_exp}
    elif tid == "T3-06":
        ref_c1 = refs.get_ref("def_C1_polar", "C1_cu111_r45", algorithm="inversion", default_mode=True)
        ref_c5 = refs.get_ref("def_C5_polar", "C5_w110_r65", algorithm="inversion", default_mode=True)
        sub = {}
        ok_all = True
        for cid, ref in (("C1_cu111_r45", ref_c1), ("C5_w110_r65", ref_c5)):
            for precond in ("tree_gpu", "block_3d", "poly_near"):
                env = {
                    "MSSPEC_GPU_GMRES": "1",
                    "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                    "MSSPEC_GPU_GMRES_PREC": "mp32",
                    "MSSPEC_GPU_GMRES_PRECOND": precond,
                    "MSSPEC_GPU_GMRES_BLOCK": "1",
                    "MSSPEC_GPU_GMRES_GRAPH": "1",
                    "MSSPEC_GPU_POST": "1",
                    "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
                }
                if precond == "block_3d":
                    env.update({"MSSPEC_GPU_GMRES_P2_K": "4", "MSSPEC_GPU_GMRES_P2_CORE": "8"})
                elif precond == "poly_near":
                    env["MSSPEC_GPU_GMRES_P3_ORDER"] = "2"
                r = run_isolated_job(f"{tid}_{cid}_{precond}",
                                     {"mode": "scan", "cluster": {"kind": "baseline", "case_id": cid},
                                      "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                      "scan": _scan_spec_for_case(cid)},
                                     env_extra=env, work_dir=wd / f"{cid}_{precond}")
                ok, d = _check_res_vs_ref(r, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
                gm = r["parsed"]["gpu_gmres"][0] if r["parsed"]["gpu_gmres"] else {}
                flags_ok = int(gm.get("block", 0)) == 1 and int(gm.get("graph", 0)) == 1
                d["block"] = gm.get("block")
                d["graph"] = gm.get("graph")
                ok_all = ok_all and ok and flags_ok
                sub[f"{cid}_{precond}"] = d
        passed, details = ok_all, sub
    elif tid == "T3-07":
        cache_dir = PHAGEN_CACHE_DIR / "tier3_t3_07"
        shutil.rmtree(cache_dir, ignore_errors=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        sc = _scan_spec_for_case("C3_cu111_r95", "polar")
        r_unc = run_isolated_job(f"{tid}_uncached", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C3_cu111_r95"},
                                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                     "phagen_cache": False, "scan": sc},
                                 env_extra=_EXP_K5_P3_POST, work_dir=wd / "uncached")
        r_miss = run_isolated_job(f"{tid}_miss", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C3_cu111_r95"},
                                                  "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                  "phagen_cache": True, "phagen_cache_dir": str(cache_dir), "scan": sc},
                                  env_extra=_EXP_K5_P3_POST, work_dir=wd / "miss")
        r_hit = run_isolated_job(f"{tid}_hit", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C3_cu111_r95"},
                                                "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                "phagen_cache": True, "phagen_cache_dir": str(cache_dir), "scan": sc},
                                 env_extra=_EXP_K5_P3_POST, work_dir=wd / "hit")
        ok1, d1 = _check_res_vs_ref(r_miss, r_unc, eps2_limit=1e-12, expected_len=180)
        ok2, d2 = _check_res_vs_ref(r_hit, r_unc, eps2_limit=1e-12, expected_len=180)
        ph_miss_s = float(r_miss["parsed"]["py_done"].get("phagen_s", 0.0))
        ph_hit_s = float(r_hit["parsed"]["py_done"].get("phagen_s", 999.0))
        hit_flag = int(r_hit["parsed"]["py_done"].get("phagen_hit", 0))
        faster = ph_hit_s < ph_miss_s
        passed = ok1 and ok2 and hit_flag == 1 and faster
        details = {"miss": d1, "hit": d2, "phagen_miss_s": ph_miss_s, "phagen_hit_s": ph_hit_s, "phagen_hit": hit_flag}
    elif tid == "T3-08":
        sub = {}
        ok_all = True
        for damp_mode, p_dict in (
            ("debye_waller", {"calculation": {"vibrational_damping": "debye_waller", "use_debye_model": True,
                                              "temperature": 300.0, "debye_temperature": 343.0}}),
            ("averaged_tl", {"calculation": {"vibrational_damping": "averaged_tl", "use_debye_model": True,
                                             "temperature": 300.0, "debye_temperature": 343.0}}),
        ):
            ref = refs.get_ref(f"lu_C1_{damp_mode}", "C1_cu111_r45", algorithm="inversion", default_mode=False, params=p_dict)
            r = run_isolated_job(f"{tid}_{damp_mode}",
                                 {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                  "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                  "params": p_dict, "scan": _scan_spec_for_case("C1_cu111_r45")},
                                 env_extra=_EXP_K5_P3_POST, work_dir=wd / damp_mode)
            ok, d = _check_res_vs_ref(r, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
            ok_all = ok_all and ok
            sub[damp_mode] = d
        passed, details = ok_all, sub
    elif tid == "T3-09":
        sc = _scan_spec_for_case("C3_cu111_r95", "stereo")
        params = {"detector": {"rotate": True}, "source": {"theta": 45.0}}
        ref = refs.get_ref("lu_C3_stereo_imod0", "C3_cu111_r95", algorithm="inversion", default_mode=False, scan_cfg=sc, params=params)
        env = {**_EXP_K5_P3_POST, "MSSPEC_SOURCE_COMPRESSION": "1"}
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C3_cu111_r95"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "params": params, "scan": sc},
                               env_extra=env, work_dir=wd)
        ok, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, is_polar=False, expected_len=5269)
        has_sc = bool(res["parsed"]["source_compression"])
        has_gp = bool(res["parsed"]["gpu_post"])
        details["source_compression"] = res["parsed"]["source_compression"]
        details["has_gpu_post"] = has_gp
        passed = ok and has_sc and has_gp
    elif tid == "T3-10":
        ref = refs.get_ref("def_S4_polar", "S4_cu111_rattled", algorithm="inversion", default_mode=True)
        env = {
            "MSSPEC_GPU_GMRES": "1",
            "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned",
            "MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3",
            "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2",
            "MSSPEC_GPU_GMRES_PREC": "mp32",
            "MSSPEC_GPU_GMRES_PRECOND": "block_3d",
            "MSSPEC_GPU_GMRES_P2_K": "4",
            "MSSPEC_GPU_GMRES_P2_CORE": "8",
            "MSSPEC_GPU_GMRES_BLOCK": "1",
            "MSSPEC_GPU_POST": "1",
            "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
        }
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "S4_cu111_rattled"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "scan": _scan_spec_for_case("S4_cu111_rattled")},
                               env_extra=env, work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
    else:
        raise ValueError(f"Unknown Tier 3 test ID: {tid}")

    return {"id": tid, "passed": bool(passed), "details": details}


def run_tier3(
    *,
    smoke: bool = False,
    dry_run: bool = False,
    shared_refs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    selected = [t for t in TIER3_CATALOG if (not smoke or t["smoke"])]
    if dry_run:
        cluster_checks = {}
        for t in selected:
            cid = t["case"]
            if cid not in cluster_checks:
                cl = build_cluster_by_spec({"kind": "baseline", "case_id": cid})
                assert cl is not None and len(cl) == BASELINE_CASES[cid]["expected_na"]
                cluster_checks[cid] = len(cl)
        return {
            "tier": "tier3",
            "dry_run": True,
            "smoke": smoke,
            "total_catalog": len(TIER3_CATALOG),
            "selected_count": len(selected),
            "test_ids": [t["id"] for t in selected],
            "cluster_na_verified": cluster_checks,
            "passed": True,
        }

    refs = _RefCache(_TIER3_WORK / "refs", shared_cache=shared_refs)
    results: list[dict[str, Any]] = []
    for t in selected:
        r = _run_test(t["id"], refs)
        results.append(r)
        print(f"[TIER3 {t['id']}] passed={r['passed']} details={r['details']}", flush=True)

    passed_count = sum(1 for r in results if r["passed"])
    return {
        "tier": "tier3",
        "dry_run": False,
        "smoke": smoke,
        "total_executed": len(results),
        "passed_count": passed_count,
        "failed_count": len(results) - passed_count,
        "passed": passed_count == len(results),
        "results": results,
    }
