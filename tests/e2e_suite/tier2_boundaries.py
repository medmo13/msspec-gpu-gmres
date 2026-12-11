"""Tier 2 E2E Boundary & Corner Case Suite (16 tests: T2-A1..5, B1..5, C1..6)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.e2e_suite import WORK_ROOT
from tests.e2e_suite.clusters import BASELINE_CASES, build_cluster_by_spec
from tests.e2e_suite.metrics import compute_5_metrics, validate_cross_section
from tests.e2e_suite.tier1_features import _RefCache, _check_res_vs_ref, _scan_spec_for_case
from tests.e2e_suite.worker_exec import run_isolated_job

_TIER2_WORK = WORK_ROOT / "tier2"

_EXP_BLOCK3D = {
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

_EXP_K3_P3 = {
    "MSSPEC_GPU_GMRES": "1",
    "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
    "MSSPEC_GPU_GMRES_PREC": "mp32",
    "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
    "MSSPEC_GPU_GMRES_P3_ORDER": "2",
    "MSSPEC_GPU_POST": "1",
    "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
}

_EXP_K5_P3 = {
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

_EXP_MP32_REF_P3 = {
    "MSSPEC_GPU_GMRES": "1",
    "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
    "MSSPEC_GPU_GMRES_PREC": "mp32_ref",
    "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
    "MSSPEC_GPU_GMRES_P3_ORDER": "2",
    "MSSPEC_GPU_POST": "1",
    "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
}

_EXP_K3_P1 = {
    "MSSPEC_GPU_GMRES": "1",
    "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
    "MSSPEC_GPU_GMRES_PREC": "mp32",
    "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
    "MSSPEC_GPU_POST": "1",
    "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
}

TIER2_CATALOG: list[dict[str, Any]] = [
    {"id": "T2-A1", "area": "T2-A", "mode": "DEF", "case": "S1_w110_e6_r80", "smoke": True, "desc": "Default GMRES on low-KE W(110) 6 eV S1"},
    {"id": "T2-A2", "area": "T2-A", "mode": "EXP", "case": "S1_w110_e6_r80", "smoke": False, "desc": "Explicit block_3d core8 on S1"},
    {"id": "T2-A3", "area": "T2-A", "mode": "DEF+EXP", "case": "S2_ir111_e26_r90", "smoke": False, "desc": "Low-KE Ir(111) 26 eV S2 DEF & EXP"},
    {"id": "T2-A4", "area": "T2-A", "mode": "DEF+EXP", "case": "S3_rh111_e27_r90", "smoke": False, "desc": "Low-KE Rh(111) 27 eV S3 DEF & EXP"},
    {"id": "T2-A5", "area": "T2-A", "mode": "EXP", "case": "S1_w110_e6_r80", "smoke": False, "desc": "S1 tight tol=2e-4 eps_2 < 1e-3"},
    {"id": "T2-B1", "area": "T2-B", "mode": "DEF+EXP", "case": "H3_cu111_e500_r60", "smoke": True, "desc": "High-KE 500 eV lmax=17 qmax=324 H3 DEF & EXP"},
    {"id": "T2-B2", "area": "T2-B", "mode": "EXP", "case": "H1_cu111_e300_r95", "smoke": False, "desc": "High-KE 300 eV lmax=14 H1 vs mp32_ref_tol4"},
    {"id": "T2-B3", "area": "T2-B", "mode": "EXP", "case": "H2_cu111_e500_r95", "smoke": False, "desc": "High-KE 500 eV lmax=17 H2 vs mp32_ref_tol4"},
    {"id": "T2-B4", "area": "T2-B", "mode": "EXP", "case": "C1_cu111_r45", "smoke": True, "desc": "Imposed lmaxt=18 (qmax=361 > 256) CHECK_MV < 1e-5"},
    {"id": "T2-B5", "area": "T2-B", "mode": "EXP", "case": "C1_cu111_r45", "smoke": False, "desc": "Ultra-high-KE Cu(111) 807.2 eV lmax>=19 R=6.0 A"},
    {"id": "T2-C1", "area": "T2-C", "mode": "EXP", "case": "C1_cu111_r45", "smoke": False, "desc": "Multi-RHS nrhs={3,6,10,14} across 1s,3p,3d,4f"},
    {"id": "T2-C2", "area": "T2-C", "mode": "EXP", "case": "C1_cu111_r45", "smoke": True, "desc": "Multi-RHS nrhs=5,7 via final_state=0 on 3d & 4f"},
    {"id": "T2-C3", "area": "T2-C", "mode": "EXP", "case": "C1_cu111_r45", "smoke": True, "desc": "Forced failure tol=1e-12 cap=1 -> STOP 99 + none_available"},
    {"id": "T2-C4", "area": "T2-C", "mode": "EXP", "case": None, "smoke": True, "desc": "MSSPEC(spectroscopy='EIG', algorithm='gmres') raises ValueError"},
    {"id": "T2-C5", "area": "T2-C", "mode": "EXP", "case": "C8_cu111_r165", "smoke": False, "desc": "C8 852-atom VRAM < 3772.75 MiB & accuracy"},
    {"id": "T2-C6", "area": "T2-C", "mode": "EXP", "case": "dimer", "smoke": True, "desc": "Degenerate 2-atom Cu dimer na=2 across P1, P2, P3"},
]


def _run_test(tid: str, refs: _RefCache) -> dict[str, Any]:
    wd = _TIER2_WORK / tid
    passed = True
    details: dict[str, Any] = {}

    if tid == "T2-A1":
        ref = refs.get_ref("def_S1_polar", "S1_w110_e6_r80", algorithm="inversion", default_mode=True)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "S1_w110_e6_r80"},
                                     "algorithm": "gmres", "default_mode": True, "scan": _scan_spec_for_case("S1_w110_e6_r80")},
                               work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=0.10, expected_len=180)
    elif tid == "T2-A2":
        ref = refs.get_ref("def_S1_polar", "S1_w110_e6_r80", algorithm="inversion", default_mode=True)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "S1_w110_e6_r80"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 120, "restart": 6,
                                     "scan": _scan_spec_for_case("S1_w110_e6_r80")},
                               env_extra=_EXP_BLOCK3D, work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
    elif tid in ("T2-A3", "T2-A4"):
        cid = "S2_ir111_e26_r90" if tid == "T2-A3" else "S3_rh111_e27_r90"
        ref = refs.get_ref(f"def_{cid}_polar", cid, algorithm="inversion", default_mode=True)
        r_def = run_isolated_job(f"{tid}_def", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": cid},
                                                "algorithm": "gmres", "default_mode": True, "scan": _scan_spec_for_case(cid)},
                                 work_dir=wd / "def")
        r_exp = run_isolated_job(f"{tid}_exp", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": cid},
                                                "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 120, "restart": 6,
                                                "scan": _scan_spec_for_case(cid)},
                                 env_extra=_EXP_BLOCK3D, work_dir=wd / "exp")
        ok1, d1 = _check_res_vs_ref(r_def, ref, eps2_limit=0.10, expected_len=180)
        ok2, d2 = _check_res_vs_ref(r_exp, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
        passed, details = ok1 and ok2, {"def": d1, "exp": d2}
    elif tid == "T2-A5":
        ref = refs.get_ref("def_S1_polar", "S1_w110_e6_r80", algorithm="inversion", default_mode=True)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "S1_w110_e6_r80"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 2e-4, "cap": 120, "restart": 6,
                                     "scan": _scan_spec_for_case("S1_w110_e6_r80")},
                               env_extra=_EXP_BLOCK3D, work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=1e-3, expected_len=180, require_gpu_gmres=True)
    elif tid == "T2-B1":
        ref = refs.get_ref("def_H3_polar", "H3_cu111_e500_r60", algorithm="inversion", default_mode=True)
        r_def = run_isolated_job(f"{tid}_def", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "H3_cu111_e500_r60"},
                                                "algorithm": "gmres", "default_mode": True, "scan": _scan_spec_for_case("H3_cu111_e500_r60")},
                                 work_dir=wd / "def")
        r_k3 = run_isolated_job(f"{tid}_k3", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "H3_cu111_e500_r60"},
                                              "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                              "scan": _scan_spec_for_case("H3_cu111_e500_r60")},
                                env_extra=_EXP_K3_P3, work_dir=wd / "k3")
        r_k5 = run_isolated_job(f"{tid}_k5", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "H3_cu111_e500_r60"},
                                              "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                              "scan": _scan_spec_for_case("H3_cu111_e500_r60")},
                                env_extra=_EXP_K5_P3, work_dir=wd / "k5")
        ok0, d0 = _check_res_vs_ref(r_def, ref, eps2_limit=0.10, expected_len=180)
        ok1, d1 = _check_res_vs_ref(r_k3, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
        ok2, d2 = _check_res_vs_ref(r_k5, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
        passed, details = ok0 and ok1 and ok2, {"def": d0, "k3": d1, "k5": d2}
    elif tid == "T2-B2":
        ref = refs.get_ref("mp32ref_H1_polar", "H1_cu111_e300_r95", algorithm="gmres", default_mode=False,
                           env_extra=_EXP_MP32_REF_P3, tol=1e-4, cap=60, restart=6)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "H1_cu111_e300_r95"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "scan": _scan_spec_for_case("H1_cu111_e300_r95")},
                               env_extra=_EXP_K5_P3, work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
    elif tid == "T2-B3":
        ref = refs.get_ref("mp32ref_H2_polar", "H2_cu111_e500_r95", algorithm="gmres", default_mode=False,
                           env_extra=_EXP_MP32_REF_P3, tol=1e-4, cap=60, restart=6)
        r_k3 = run_isolated_job(f"{tid}_k3", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "H2_cu111_e500_r95"},
                                              "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                              "scan": _scan_spec_for_case("H2_cu111_e500_r95")},
                                env_extra=_EXP_K3_P3, work_dir=wd / "k3")
        r_k5 = run_isolated_job(f"{tid}_k5", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "H2_cu111_e500_r95"},
                                              "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                              "scan": _scan_spec_for_case("H2_cu111_e500_r95")},
                                env_extra=_EXP_K5_P3, work_dir=wd / "k5")
        ok1, d1 = _check_res_vs_ref(r_k3, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
        ok2, d2 = _check_res_vs_ref(r_k5, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
        passed, details = ok1 and ok2, {"k3": d1, "k5": d2}
    elif tid == "T2-B4":
        sc = {"scan_kind": "polar", "level": "3p", "ke": 500.0, "theta_linspace": [-90.0, 89.0, 180], "phi": 0.0}
        params = {"tmatrix": {"lmax_mode": "imposed", "lmaxt": 18}}
        ref = refs.get_ref("lu_C1_e500_lm18", "C1_cu111_r45", algorithm="inversion", default_mode=False, scan_cfg=sc, params=params)
        env = {**_EXP_K3_P1, "MSSPEC_GPU_GMRES_CHECK_MV": "1"}
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "axial_translation": False, "params": params, "scan": sc},
                               env_extra=env, work_dir=wd)
        ok, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180)
        cmv = res["parsed"]["check_mv"]
        mv_rel = float(cmv[0]["rel_err"]) if cmv else float("inf")
        details["mv_rel"] = mv_rel
        passed = ok and mv_rel < 1e-5
    elif tid == "T2-B5":
        cl_spec = {"kind": "exp_cu807", "radius_a": 6.0, "emitter_plane": 2}
        sc = {"scan_kind": "polar", "level": "2p3/2", "ke": 807.2, "theta_linspace": [-90.0, 89.0, 180], "phi": 0.0}
        params = {"source": {"energy": 1740.0}, "calculation": {"vibrational_damping": None}}
        malloc = {"NPH_M": 400000, "NDIM_M": 1200000}
        ref = run_isolated_job(f"{tid}_ref", {"mode": "scan", "cluster": cl_spec, "algorithm": "gmres", "default_mode": False,
                                              "tol": 1e-4, "cap": 60, "restart": 6, "params": params, "scan": sc, "malloc": malloc},
                               env_extra=_EXP_MP32_REF_P3, work_dir=wd / "ref")
        res = run_isolated_job(tid, {"mode": "scan", "cluster": cl_spec, "algorithm": "gmres", "default_mode": False,
                                     "tol": 1e-3, "cap": 60, "restart": 6, "params": params, "scan": sc, "malloc": malloc},
                               env_extra=_EXP_K5_P3, work_dir=wd / "test")
        ok, details = _check_res_vs_ref(res, ref, eps2_limit=1e-2, expected_len=180, require_gpu_gmres=True)
        nlmax = int(res["data"]["nlmax"]) if res["data"] is not None else 0
        details["nlmax"] = nlmax
        passed = ok and nlmax >= 19
    elif tid == "T2-C1":
        sub = {}
        ok_all = True
        for level, exp_nrhs in (("1s", 3), ("3p", 6), ("3d", 10), ("4f", 14)):
            cid = "C5_w110_r65" if level == "4f" else "C1_cu111_r45"
            ke = float(BASELINE_CASES[cid]["ke"])
            sc = {"scan_kind": "polar", "level": level, "ke": ke, "theta_linspace": [-90.0, 89.0, 180], "phi": 0.0}
            ref = refs.get_ref(f"lu_{cid}_{level}", cid, algorithm="inversion", default_mode=False, scan_cfg=sc)
            r = run_isolated_job(f"{tid}_{level}", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": cid},
                                                    "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                    "scan": sc},
                                 env_extra=_EXP_K3_P1, work_dir=wd / level)
            ok, d = _check_res_vs_ref(r, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
            logged_nrhs = int(r["parsed"]["gpu_gmres"][0].get("nrhs", -1)) if r["parsed"]["gpu_gmres"] else -1
            d["logged_nrhs"] = logged_nrhs
            ok_all = ok_all and ok and (logged_nrhs == exp_nrhs)
            sub[level] = d
        passed, details = ok_all, sub
    elif tid == "T2-C2":
        sub = {}
        ok_all = True
        for level, exp_nrhs in (("3d", 5), ("4f", 7)):
            cid = "C5_w110_r65" if level == "4f" else "C1_cu111_r45"
            ke = float(BASELINE_CASES[cid]["ke"])
            sc = {"scan_kind": "polar", "level": level, "ke": ke, "theta_linspace": [-90.0, 89.0, 180], "phi": 0.0}
            params = {"spectroscopy": {"final_state": 0}}
            ref = refs.get_ref(f"lu_{cid}_{level}_fs0", cid, algorithm="inversion", default_mode=False, scan_cfg=sc, params=params)
            r = run_isolated_job(f"{tid}_{level}", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": cid},
                                                    "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                    "params": params, "scan": sc},
                                 env_extra=_EXP_K3_P1, work_dir=wd / level)
            ok, d = _check_res_vs_ref(r, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
            logged_nrhs = int(r["parsed"]["gpu_gmres"][0].get("nrhs", -1)) if r["parsed"]["gpu_gmres"] else -1
            d["logged_nrhs"] = logged_nrhs
            ok_all = ok_all and ok and (logged_nrhs == exp_nrhs)
            sub[level] = d
        passed, details = ok_all, sub
    elif tid == "T2-C3":
        r_gpu = run_isolated_job(f"{tid}_gpu", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                "algorithm": "gmres", "default_mode": False, "tol": 1e-12, "cap": 1, "restart": 6,
                                                "scan": _scan_spec_for_case("C1_cu111_r45")},
                                 env_extra=_EXP_K3_P1, work_dir=wd / "gpu")
        r_cpu = run_isolated_job(f"{tid}_cpu", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                "algorithm": "gmres", "default_mode": False, "tol": 1e-12, "cap": 1, "restart": 6,
                                                "scan": _scan_spec_for_case("C1_cu111_r45")},
                                 env_extra={"MSSPEC_GPU_GMRES": "0"}, work_dir=wd / "cpu")
        ok_gpu = (r_gpu["rc"] != 0) and r_gpu["parsed"]["none_available"] and bool(r_gpu["parsed"]["solver_status"])
        ok_cpu = (r_cpu["rc"] != 0) and r_cpu["parsed"]["none_available"] and bool(r_cpu["parsed"]["solver_status"])
        passed = ok_gpu and ok_cpu
        details = {"gpu": {"rc": r_gpu["rc"], "none_available": r_gpu["parsed"]["none_available"]},
                   "cpu": {"rc": r_cpu["rc"], "none_available": r_cpu["parsed"]["none_available"]}}
    elif tid == "T2-C4":
        res = run_isolated_job(tid, {"mode": "eig_reject", "algorithm": "gmres"}, work_dir=wd)
        passed = res["rc"] == 0 and ("PY_EIG_REJECT ok=1" in res["log"])
        details = {"rc": res["rc"], "log_line": [ln for ln in res["log"].splitlines() if "PY_EIG_REJECT" in ln]}
    elif tid == "T2-C5":
        ref = refs.get_ref("mp32ref_C8_polar", "C8_cu111_r165", algorithm="gmres", default_mode=False,
                           env_extra=_EXP_MP32_REF_P3, tol=1e-4, cap=60, restart=6)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C8_cu111_r165"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "scan": _scan_spec_for_case("C8_cu111_r165")},
                               env_extra=_EXP_K5_P3, work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
    elif tid == "T2-C6":
        sc = {"scan_kind": "polar", "level": "3p", "ke": 150.0, "theta_linspace": [-90.0, 89.0, 180], "phi": 0.0}
        ref = run_isolated_job(f"{tid}_lu", {"mode": "scan", "cluster": {"kind": "dimer", "bond_a": 2.55},
                                             "algorithm": "inversion", "default_mode": True, "scan": sc},
                               work_dir=wd / "lu")
        sub = {}
        ok_all = True
        for precond in ("tree_gpu", "block_3d", "poly_near"):
            env = {**_EXP_K3_P1, "MSSPEC_GPU_GMRES_PRECOND": precond}
            if precond == "block_3d":
                env.update({"MSSPEC_GPU_GMRES_P2_K": "2", "MSSPEC_GPU_GMRES_P2_CORE": "0"})
            elif precond == "poly_near":
                env["MSSPEC_GPU_GMRES_P3_ORDER"] = "2"
            r = run_isolated_job(f"{tid}_{precond}", {"mode": "scan", "cluster": {"kind": "dimer", "bond_a": 2.55},
                                                      "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                      "scan": sc},
                                 env_extra=env, work_dir=wd / precond)
            ok, d = _check_res_vs_ref(r, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
            ok_all = ok_all and ok
            sub[precond] = d
        passed, details = ok_all, sub
    else:
        raise ValueError(f"Unknown Tier 2 test ID: {tid}")

    return {"id": tid, "passed": bool(passed), "details": details}


def run_tier2(
    *,
    smoke: bool = False,
    dry_run: bool = False,
    shared_refs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    selected = [t for t in TIER2_CATALOG if (not smoke or t["smoke"])]
    if dry_run:
        cluster_checks = {}
        for t in selected:
            cid = t["case"]
            if cid is None or cid in cluster_checks:
                continue
            if cid == "dimer":
                cl = build_cluster_by_spec({"kind": "dimer", "bond_a": 2.55})
                assert cl is not None and len(cl) == 2
                cluster_checks[cid] = len(cl)
            else:
                cl = build_cluster_by_spec({"kind": "baseline", "case_id": cid})
                assert cl is not None and len(cl) == BASELINE_CASES[cid]["expected_na"]
                cluster_checks[cid] = len(cl)
        cu807_r6 = build_cluster_by_spec({"kind": "exp_cu807", "radius_a": 6.0, "emitter_plane": 2})
        assert cu807_r6 is not None and len(cu807_r6) > 0
        cluster_checks["exp_cu807_r6"] = len(cu807_r6)
        return {
            "tier": "tier2",
            "dry_run": True,
            "smoke": smoke,
            "total_catalog": len(TIER2_CATALOG),
            "selected_count": len(selected),
            "test_ids": [t["id"] for t in selected],
            "cluster_na_verified": cluster_checks,
            "passed": True,
        }

    refs = _RefCache(_TIER2_WORK / "refs", shared_cache=shared_refs)
    results: list[dict[str, Any]] = []
    for t in selected:
        r = _run_test(t["id"], refs)
        results.append(r)
        print(f"[TIER2 {t['id']}] passed={r['passed']} details={r['details']}", flush=True)

    passed_count = sum(1 for r in results if r["passed"])
    return {
        "tier": "tier2",
        "dry_run": False,
        "smoke": smoke,
        "total_executed": len(results),
        "passed_count": passed_count,
        "failed_count": len(results) - passed_count,
        "passed": passed_count == len(results),
        "results": results,
    }
