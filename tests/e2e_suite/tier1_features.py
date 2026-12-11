"""Tier 1 E2E Feature Coverage Suite (27 tests: T1-A1..6, B1..5, C1..6, D1..5, E1..5)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from tests.e2e_suite import WORK_ROOT
from tests.e2e_suite.clusters import BASELINE_CASES, build_cluster_by_spec
from tests.e2e_suite.metrics import (
    compute_5_metrics,
    validate_coordinate_parity,
    validate_cross_section,
)
from tests.e2e_suite.worker_exec import run_isolated_job

_TIER1_WORK = WORK_ROOT / "tier1"

_EXP_K3_TREE = {
    "MSSPEC_GPU_GMRES": "1",
    "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
    "MSSPEC_GPU_GMRES_PREC": "mp32",
    "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
    "MSSPEC_GPU_POST": "1",
    "MSSPEC_FALLBACK_DENSE_MAX_MIB": "0",
}

_EXP_K5_POLY2 = {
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


def _scan_spec_for_case(case_id: str, scan_kind: str = "polar") -> dict[str, Any]:
    c = BASELINE_CASES[case_id]
    if scan_kind == "polar":
        return {"scan_kind": "polar", "level": c["level"], "ke": float(c["ke"]), "theta_linspace": [-90.0, 89.0, 180], "phi": 0.0}
    if scan_kind == "azimuthal":
        return {"scan_kind": "azimuthal", "level": c["level"], "ke": float(c["ke"]), "theta": 40.0, "phi_linspace": [0.0, 358.0, 180]}
    if scan_kind == "stereo":
        return {"scan_kind": "stereo", "level": c["level"], "ke": float(c["ke"]), "theta_linspace": [0.0, 90.0, 46], "phi_linspace": [0.0, 360.0, 181]}
    raise ValueError(scan_kind)


TIER1_CATALOG: list[dict[str, Any]] = [
    {"id": "T1-A1", "area": "T1-A", "mode": "DEF", "case": "C1_cu111_r45", "smoke": True, "desc": "Default GMRES vs default LU on C1 polar"},
    {"id": "T1-A2", "area": "T1-A", "mode": "DEF", "case": "C3_cu111_r95", "smoke": False, "desc": "Default GMRES vs default LU on C3 polar"},
    {"id": "T1-A3", "area": "T1-A", "mode": "DEF", "case": "C5_w110_r65", "smoke": False, "desc": "Default GMRES vs default LU on C5 W(110) 4f"},
    {"id": "T1-A4", "area": "T1-A", "mode": "EXP", "case": "C1_cu111_r45", "smoke": True, "desc": "Explicit K3+tree_gpu vs LU on C1 polar"},
    {"id": "T1-A5", "area": "T1-A", "mode": "EXP", "case": "C3_cu111_r95", "smoke": False, "desc": "Explicit K5+poly_near vs LU on C3 polar"},
    {"id": "T1-A6", "area": "T1-A", "mode": "EXP", "case": "C6_cu111_r120", "smoke": False, "desc": "Explicit K5+poly_near vs mp32_ref_tol4 on C6 polar"},
    {"id": "T1-B1", "area": "T1-B", "mode": "DEF", "case": "M1_mgo001_r95", "smoke": False, "desc": "Default GMRES vs LU on MgO(001)"},
    {"id": "T1-B2", "area": "T1-B", "mode": "EXP", "case": "M1_mgo001_r95", "smoke": False, "desc": "Explicit K5+poly_near vs LU on MgO(001)"},
    {"id": "T1-B3", "area": "T1-B", "mode": "EXP", "case": "M2_gaas110_r95", "smoke": False, "desc": "Explicit K5+poly_near vs LU on GaAs(110)"},
    {"id": "T1-B4", "area": "T1-B", "mode": "EXP", "case": "M3_srtio3_001_r90", "smoke": False, "desc": "Explicit K5+poly_near vs LU on SrTiO3(001)"},
    {"id": "T1-B5", "area": "T1-B", "mode": "DEF+EXP", "case": "S4_cu111_rattled", "smoke": True, "desc": "Disordered S4 rattled Cu(111) DEF & EXP vs LU"},
    {"id": "T1-C1", "area": "T1-C", "mode": "EXP", "case": "C1_cu111_r45", "smoke": True, "desc": "K0 fp64 axial CHECK_MV & CHECK_TREE < 1e-12"},
    {"id": "T1-C2", "area": "T1-C", "mode": "EXP", "case": "C1_cu111_r45", "smoke": False, "desc": "K1 tiled gaunt CHECK_MV < 1e-5"},
    {"id": "T1-C3", "area": "T1-C", "mode": "EXP", "case": "C1_cu111_r45", "smoke": False, "desc": "K2 axial onthefly ordered C1 + rattled S4 CHECK_MV < 1e-5"},
    {"id": "T1-C4", "area": "T1-C", "mode": "EXP", "case": "C2_cu111_r75", "smoke": False, "desc": "K4 disp_fp32 and disp_tf32 on C2"},
    {"id": "T1-C5", "area": "T1-C", "mode": "EXP", "case": "C2_cu111_r75", "smoke": False, "desc": "P2 block_3d K=4 CORE=8 CHECK_TREE < 1e-5"},
    {"id": "T1-C6", "area": "T1-C", "mode": "EXP", "case": "C2_cu111_r75", "smoke": False, "desc": "P3 poly_near ord2 vs P0 none iteration reduction"},
    {"id": "T1-D1", "area": "T1-D", "mode": "DEF+EXP", "case": "C1_cu111_r45", "smoke": False, "desc": "Polar theta scan grid & accuracy"},
    {"id": "T1-D2", "area": "T1-D", "mode": "DEF+EXP", "case": "C1_cu111_r45", "smoke": False, "desc": "Azimuthal phi scan grid & accuracy"},
    {"id": "T1-D3", "area": "T1-D", "mode": "DEF+EXP", "case": "C1_cu111_r45", "smoke": True, "desc": "Stereographic 5269-pt scan grid & accuracy"},
    {"id": "T1-D4", "area": "T1-D", "mode": "DEF+EXP", "case": "C1_cu111_r45", "smoke": False, "desc": "Energy scan [100, 200, 3] grid & accuracy"},
    {"id": "T1-D5", "area": "T1-D", "mode": "EXP", "case": "C1_cu111_r45", "smoke": True, "desc": "Data HDF5 save/load round-trip & shutdown cleanup"},
    {"id": "T1-E1", "area": "T1-E", "mode": "EXP", "case": "C1_cu111_r45", "smoke": False, "desc": "linear_solver_fixed_steps 0 & 2"},
    {"id": "T1-E2", "area": "T1-E", "mode": "EXP", "case": "C1_cu111_r45", "smoke": False, "desc": "linear_solver_tolerance tightening 1e-2..1e-4"},
    {"id": "T1-E3", "area": "T1-E", "mode": "EXP", "case": "C1_cu111_r45", "smoke": False, "desc": "linear_solver_restart boundary 2 & 12"},
    {"id": "T1-E4", "area": "T1-E", "mode": "EXP", "case": "C1_cu111_r45", "smoke": False, "desc": "Debye-Waller damping parity & distinction vs rigid"},
    {"id": "T1-E5", "area": "T1-E", "mode": "EXP", "case": "C1_cu111_r45", "smoke": True, "desc": "detector_parameters.rotate=True (IMOD=0) + SOURCE_COMPRESSION=1"},
]


def make_canonical_ref_key(cfg: dict[str, Any], env_extra: dict[str, Any] | None = None) -> str:
    """Canonical per-session reference signature over all effective worker inputs."""
    alg = cfg["algorithm"]
    canon: dict[str, Any] = {
        "mode": cfg.get("mode", "scan"),
        "cluster": cfg["cluster"],
        "algorithm": alg,
        "spectroscopy": cfg.get("spectroscopy", "PED"),
        "polarization": cfg.get("polarization"),
        "params": cfg.get("params") or {},
        "malloc": cfg.get("malloc"),
        "scans": cfg.get("scans") or [cfg["scan"]],
        "env_extra": dict(sorted((str(k), str(v)) for k, v in (env_extra or {}).items())),
    }
    if alg == "gmres":
        dm = bool(cfg.get("default_mode", False))
        canon["default_mode"] = dm
        if not dm:
            for k in (
                "tol",
                "cap",
                "restart",
                "fixed_steps",
                "axial_translation",
                "threads",
                "verify",
                "diagnostics",
                "iterate_dump",
            ):
                canon[k] = cfg.get(k)
    return json.dumps(canon, sort_keys=True)


class _RefCache:
    """Per-session reference cache avoiding redundant CPU LU solves within Tier 1."""

    def __init__(self, work_dir: Path, shared_cache: dict[str, dict[str, Any]] | None = None) -> None:
        self.work_dir = work_dir
        self._cache: dict[str, dict[str, Any]] = {}
        self._shared = shared_cache

    def get_ref(
        self,
        key: str,
        case_id: str,
        *,
        algorithm: str = "inversion",
        default_mode: bool = True,
        scan_cfg: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        env_extra: dict[str, Any] | None = None,
        tol: float = 1e-4,
        cap: int = 60,
        restart: int = 6,
        timeout: int = 1800,
    ) -> dict[str, Any]:
        cfg = {
            "mode": "scan",
            "cluster": {"kind": "baseline", "case_id": case_id},
            "algorithm": algorithm,
            "default_mode": default_mode,
            "scan": scan_cfg or _scan_spec_for_case(case_id, "polar"),
            "params": params or {},
            "tol": tol,
            "cap": cap,
            "restart": restart,
        }
        ckey = make_canonical_ref_key(cfg, env_extra)
        if key in self._cache:
            return self._cache[key]
        if self._shared is not None and ckey in self._shared:
            self._cache[key] = self._shared[ckey]
            return self._cache[key]
        res = run_isolated_job(
            f"ref_{key}",
            cfg,
            env_extra=env_extra,
            work_dir=self.work_dir / f"ref_{key}",
            timeout=timeout,
            openblas_threads=8 if algorithm == "inversion" else 1,
        )
        self._cache[key] = res
        if self._shared is not None and res["rc"] == 0 and res["data"] is not None:
            self._shared[ckey] = res
        return res


def _check_res_vs_ref(
    test_res: dict[str, Any],
    ref_res: dict[str, Any],
    *,
    eps2_limit: float,
    is_polar: bool = True,
    expected_len: int | None = None,
    require_gpu_gmres: bool = False,
    check_one_minus_r: float | None = None,
) -> tuple[bool, dict[str, Any]]:
    details: dict[str, Any] = {
        "rc": test_res["rc"],
        "ref_rc": ref_res["rc"],
        "vram_mb": round(test_res["effective_vram_mb"], 2),
        "vram_ok": test_res["vram_ok"],
    }
    if test_res["rc"] != 0 or test_res["data"] is None:
        details["reason"] = f"solver_failed rc={test_res['rc']}"
        return False, details
    if ref_res["rc"] != 0 or ref_res["data"] is None:
        details["reason"] = f"ref_failed rc={ref_res['rc']}"
        return False, details
    if not test_res["vram_ok"]:
        details["reason"] = f"vram_exceeded {test_res['effective_vram_mb']:.2f} MiB"
        return False, details

    if require_gpu_gmres and not test_res["parsed"]["gpu_gmres"]:
        details["reason"] = "missing GPU_GMRES log line"
        return False, details

    cs = test_res["data"]["cs"]
    ref = ref_res["data"]["cs"]
    ok_cs, msg_cs = validate_cross_section(cs, expected_len=expected_len)
    if not ok_cs:
        details["reason"] = msg_cs
        return False, details

    theta = test_res["data"].get("theta")
    ref_theta = ref_res["data"].get("theta")
    if theta is not None and ref_theta is not None:
        ok_th, msg_th = validate_coordinate_parity(theta, ref_theta, "theta")
        if not ok_th:
            details["reason"] = msg_th
            return False, details

    met = compute_5_metrics(cs, ref, theta=theta if is_polar else None, is_polar=is_polar)
    details.update(met)
    if not (met["eps_2"] < eps2_limit):
        details["reason"] = f"eps_2={met['eps_2']:.4e} >= {eps2_limit:.4e}"
        return False, details
    if check_one_minus_r is not None and not (met["one_minus_r"] < check_one_minus_r):
        details["reason"] = f"one_minus_r={met['one_minus_r']:.4e} >= {check_one_minus_r:.4e}"
        return False, details
    return True, details


def _run_test(tid: str, refs: _RefCache) -> dict[str, Any]:
    wd = _TIER1_WORK / tid
    passed = True
    details: dict[str, Any] = {}

    if tid == "T1-A1":
        ref = refs.get_ref("def_C1_polar", "C1_cu111_r45", algorithm="inversion", default_mode=True)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                     "algorithm": "gmres", "default_mode": True, "scan": _scan_spec_for_case("C1_cu111_r45")},
                               work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=0.10, expected_len=180)
    elif tid == "T1-A2":
        ref = refs.get_ref("def_C3_polar", "C3_cu111_r95", algorithm="inversion", default_mode=True)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C3_cu111_r95"},
                                     "algorithm": "gmres", "default_mode": True, "scan": _scan_spec_for_case("C3_cu111_r95")},
                               work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=0.10, expected_len=180)
    elif tid == "T1-A3":
        ref = refs.get_ref("def_C5_polar", "C5_w110_r65", algorithm="inversion", default_mode=True)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C5_w110_r65"},
                                     "algorithm": "gmres", "default_mode": True, "scan": _scan_spec_for_case("C5_w110_r65")},
                               work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=0.10, expected_len=180)
    elif tid == "T1-A4":
        ref = refs.get_ref("def_C1_polar", "C1_cu111_r45", algorithm="inversion", default_mode=True)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "scan": _scan_spec_for_case("C1_cu111_r45")},
                               env_extra=_EXP_K3_TREE, work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
    elif tid == "T1-A5":
        ref = refs.get_ref("def_C3_polar", "C3_cu111_r95", algorithm="inversion", default_mode=True)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C3_cu111_r95"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "scan": _scan_spec_for_case("C3_cu111_r95")},
                               env_extra=_EXP_K5_POLY2, work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
    elif tid == "T1-A6":
        ref = refs.get_ref("mp32ref_C6_polar", "C6_cu111_r120", algorithm="gmres", default_mode=False,
                           env_extra=_EXP_MP32_REF_P3, tol=1e-4, cap=60, restart=6)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C6_cu111_r120"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "scan": _scan_spec_for_case("C6_cu111_r120")},
                               env_extra=_EXP_K5_POLY2, work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
    elif tid == "T1-B1":
        ref = refs.get_ref("def_M1_polar", "M1_mgo001_r95", algorithm="inversion", default_mode=True)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "M1_mgo001_r95"},
                                     "algorithm": "gmres", "default_mode": True, "scan": _scan_spec_for_case("M1_mgo001_r95")},
                               work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=0.10, expected_len=180)
    elif tid == "T1-B2":
        ref = refs.get_ref("def_M1_polar", "M1_mgo001_r95", algorithm="inversion", default_mode=True)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "M1_mgo001_r95"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "scan": _scan_spec_for_case("M1_mgo001_r95")},
                               env_extra=_EXP_K5_POLY2, work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
    elif tid == "T1-B3":
        ref = refs.get_ref("def_M2_polar", "M2_gaas110_r95", algorithm="inversion", default_mode=True)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "M2_gaas110_r95"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "scan": _scan_spec_for_case("M2_gaas110_r95")},
                               env_extra=_EXP_K5_POLY2, work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
    elif tid == "T1-B4":
        ref = refs.get_ref("def_M3_polar", "M3_srtio3_001_r90", algorithm="inversion", default_mode=True)
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "M3_srtio3_001_r90"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "scan": _scan_spec_for_case("M3_srtio3_001_r90")},
                               env_extra=_EXP_K5_POLY2, work_dir=wd)
        passed, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
    elif tid == "T1-B5":
        ref = refs.get_ref("def_S4_polar", "S4_cu111_rattled", algorithm="inversion", default_mode=True)
        r_def = run_isolated_job(f"{tid}_def", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "S4_cu111_rattled"},
                                                "algorithm": "gmres", "default_mode": True, "scan": _scan_spec_for_case("S4_cu111_rattled")},
                                 work_dir=wd / "def")
        r_p3 = run_isolated_job(f"{tid}_p3", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "S4_cu111_rattled"},
                                              "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                              "scan": _scan_spec_for_case("S4_cu111_rattled")},
                                env_extra=_EXP_K5_POLY2, work_dir=wd / "p3")
        r_p1 = run_isolated_job(f"{tid}_p1", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "S4_cu111_rattled"},
                                              "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                              "scan": _scan_spec_for_case("S4_cu111_rattled")},
                                env_extra=_EXP_K3_TREE, work_dir=wd / "p1")
        ok0, d0 = _check_res_vs_ref(r_def, ref, eps2_limit=0.10, expected_len=180)
        ok1, d1 = _check_res_vs_ref(r_p3, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
        ok2, d2 = _check_res_vs_ref(r_p1, ref, eps2_limit=5e-3, expected_len=180, require_gpu_gmres=True)
        passed = ok0 and ok1 and ok2
        details = {"def": d0, "exp_p3": d1, "exp_p1": d2}
    elif tid == "T1-C1":
        ref = refs.get_ref("def_C1_polar", "C1_cu111_r45", algorithm="inversion", default_mode=True)
        env = {"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k0_fp64_axial", "MSSPEC_GPU_GMRES_PREC": "fp64",
               "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_CHECK_MV": "1", "MSSPEC_GPU_GMRES_CHECK_TREE": "1"}
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "axial_translation": False, "scan": _scan_spec_for_case("C1_cu111_r45")},
                               env_extra=env, work_dir=wd)
        ok, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180)
        cmv = res["parsed"]["check_mv"]
        ctr = res["parsed"]["check_tree"]
        mv_rel = float(cmv[0]["rel_err"]) if cmv else float("inf")
        tr_rel = float(ctr[0]["rel_err"]) if ctr else float("inf")
        details["mv_rel"] = mv_rel
        details["tree_rel"] = tr_rel
        passed = ok and mv_rel < 1e-12 and tr_rel < 1e-12
    elif tid == "T1-C2":
        ref = refs.get_ref("def_C1_polar", "C1_cu111_r45", algorithm="inversion", default_mode=True)
        env = {"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k1_tiled_gaunt", "MSSPEC_GPU_GMRES_PREC": "mp32",
               "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_CHECK_MV": "1"}
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "axial_translation": False, "scan": _scan_spec_for_case("C1_cu111_r45")},
                               env_extra=env, work_dir=wd)
        ok, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180)
        cmv = res["parsed"]["check_mv"]
        mv_rel = float(cmv[0]["rel_err"]) if cmv else float("inf")
        details["mv_rel"] = mv_rel
        passed = ok and mv_rel < 1e-5
    elif tid == "T1-C3":
        ref_c1 = refs.get_ref("def_C1_polar", "C1_cu111_r45", algorithm="inversion", default_mode=True)
        ref_s4 = refs.get_ref("def_S4_polar", "S4_cu111_rattled", algorithm="inversion", default_mode=True)
        env = {"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k2_axial_onthefly", "MSSPEC_GPU_GMRES_PREC": "mp32",
               "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_CHECK_MV": "1"}
        r_c1 = run_isolated_job(f"{tid}_c1", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                              "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                              "axial_translation": False, "scan": _scan_spec_for_case("C1_cu111_r45")},
                                env_extra=env, work_dir=wd / "c1")
        r_s4 = run_isolated_job(f"{tid}_s4", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "S4_cu111_rattled"},
                                              "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                              "axial_translation": False, "scan": _scan_spec_for_case("S4_cu111_rattled")},
                                env_extra=env, work_dir=wd / "s4")
        ok1, d1 = _check_res_vs_ref(r_c1, ref_c1, eps2_limit=5e-3, expected_len=180)
        ok2, d2 = _check_res_vs_ref(r_s4, ref_s4, eps2_limit=5e-3, expected_len=180)
        mv1 = float(r_c1["parsed"]["check_mv"][0]["rel_err"]) if r_c1["parsed"]["check_mv"] else float("inf")
        mv2 = float(r_s4["parsed"]["check_mv"][0]["rel_err"]) if r_s4["parsed"]["check_mv"] else float("inf")
        passed = ok1 and ok2 and mv1 < 1e-5 and mv2 < 1e-5
        details = {"c1": {**d1, "mv_rel": mv1}, "s4": {**d2, "mv_rel": mv2}}
    elif tid == "T1-C4":
        ref = refs.get_ref("def_C2_polar", "C2_cu111_r75", algorithm="inversion", default_mode=True)
        sub = {}
        ok_all = True
        for kern in ("k4_disp_fp32", "k4_disp_tf32"):
            env = {"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": kern, "MSSPEC_GPU_GMRES_PREC": "mp32",
                   "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu"}
            r = run_isolated_job(f"{tid}_{kern}", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C2_cu111_r75"},
                                                   "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                   "scan": _scan_spec_for_case("C2_cu111_r75")},
                                 env_extra=env, work_dir=wd / kern)
            ok, d = _check_res_vs_ref(r, ref, eps2_limit=5e-3, expected_len=180)
            ok_all = ok_all and ok
            sub[kern] = d
        passed, details = ok_all, sub
    elif tid == "T1-C5":
        ref = refs.get_ref("def_C2_polar", "C2_cu111_r75", algorithm="inversion", default_mode=True)
        env = {"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached", "MSSPEC_GPU_GMRES_PREC": "mp32",
               "MSSPEC_GPU_GMRES_PRECOND": "block_3d", "MSSPEC_GPU_GMRES_P2_K": "4", "MSSPEC_GPU_GMRES_P2_CORE": "8",
               "MSSPEC_GPU_GMRES_CHECK_TREE": "1"}
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C2_cu111_r75"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "scan": _scan_spec_for_case("C2_cu111_r75")},
                               env_extra=env, work_dir=wd)
        ok, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180)
        ctr = res["parsed"]["check_tree"]
        tr_rel = float(ctr[0]["rel_err"]) if ctr else float("inf")
        details["tree_rel"] = tr_rel
        passed = ok and tr_rel < 1e-5
    elif tid == "T1-C6":
        ref = refs.get_ref("def_C2_polar", "C2_cu111_r75", algorithm="inversion", default_mode=True)
        r_p3 = run_isolated_job(f"{tid}_p3", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C2_cu111_r75"},
                                              "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                              "scan": _scan_spec_for_case("C2_cu111_r75")},
                                env_extra={"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                                           "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "poly_near",
                                           "MSSPEC_GPU_GMRES_P3_ORDER": "2"},
                                work_dir=wd / "p3")
        r_p0 = run_isolated_job(f"{tid}_p0", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C2_cu111_r75"},
                                              "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                              "scan": _scan_spec_for_case("C2_cu111_r75")},
                                env_extra={"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                                           "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "none"},
                                work_dir=wd / "p0")
        ok1, d1 = _check_res_vs_ref(r_p3, ref, eps2_limit=5e-3, expected_len=180)
        ok2, d2 = _check_res_vs_ref(r_p0, ref, eps2_limit=5e-3, expected_len=180)
        it_p3 = int(r_p3["parsed"]["gpu_gmres"][0].get("iters_max", 999)) if r_p3["parsed"]["gpu_gmres"] else 999
        it_p0 = int(r_p0["parsed"]["gpu_gmres"][0].get("iters_max", 0)) if r_p0["parsed"]["gpu_gmres"] else 0
        passed = ok1 and ok2 and (it_p3 < it_p0)
        details = {"poly_near": {**d1, "iters_max": it_p3}, "none": {**d2, "iters_max": it_p0}}
    elif tid == "T1-D1":
        ref = refs.get_ref("def_C1_polar", "C1_cu111_r45", algorithm="inversion", default_mode=True)
        r_def = run_isolated_job(f"{tid}_def", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                "algorithm": "gmres", "default_mode": True, "scan": _scan_spec_for_case("C1_cu111_r45", "polar")},
                                 work_dir=wd / "def")
        r_exp = run_isolated_job(f"{tid}_exp", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                "scan": _scan_spec_for_case("C1_cu111_r45", "polar")},
                                 env_extra=_EXP_K3_TREE, work_dir=wd / "exp")
        ok1, d1 = _check_res_vs_ref(r_def, ref, eps2_limit=0.10, expected_len=180)
        ok2, d2 = _check_res_vs_ref(r_exp, ref, eps2_limit=5e-3, expected_len=180)
        passed, details = ok1 and ok2, {"def": d1, "exp": d2}
    elif tid == "T1-D2":
        sc = _scan_spec_for_case("C1_cu111_r45", "azimuthal")
        ref = refs.get_ref("def_C1_azim", "C1_cu111_r45", algorithm="inversion", default_mode=True, scan_cfg=sc)
        r_def = run_isolated_job(f"{tid}_def", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                "algorithm": "gmres", "default_mode": True, "scan": sc},
                                 work_dir=wd / "def")
        r_exp = run_isolated_job(f"{tid}_exp", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                "scan": sc},
                                 env_extra=_EXP_K3_TREE, work_dir=wd / "exp")
        ok1, d1 = _check_res_vs_ref(r_def, ref, eps2_limit=0.10, is_polar=False, expected_len=180)
        ok2, d2 = _check_res_vs_ref(r_exp, ref, eps2_limit=5e-3, is_polar=False, expected_len=180)
        phi_ok = (r_def["data"] is not None and ref["data"] is not None and np.array_equal(r_def["data"]["phi"], ref["data"]["phi"]))
        passed, details = ok1 and ok2 and phi_ok, {"def": d1, "exp": d2, "phi_exact": phi_ok}
    elif tid == "T1-D3":
        sc = _scan_spec_for_case("C1_cu111_r45", "stereo")
        ref = refs.get_ref("def_C1_stereo", "C1_cu111_r45", algorithm="inversion", default_mode=True, scan_cfg=sc)
        r_def = run_isolated_job(f"{tid}_def", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                "algorithm": "gmres", "default_mode": True, "scan": sc},
                                 work_dir=wd / "def")
        r_exp = run_isolated_job(f"{tid}_exp", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                "scan": sc},
                                 env_extra=_EXP_K5_POLY2, work_dir=wd / "exp")
        ok1, d1 = _check_res_vs_ref(r_def, ref, eps2_limit=0.10, is_polar=False, expected_len=5269)
        ok2, d2 = _check_res_vs_ref(r_exp, ref, eps2_limit=5e-3, is_polar=False, expected_len=5269, check_one_minus_r=1e-4)
        phi_ok = (r_exp["data"] is not None and ref["data"] is not None and np.array_equal(r_exp["data"]["phi"], ref["data"]["phi"]))
        passed, details = ok1 and ok2 and phi_ok, {"def": d1, "exp": d2, "phi_exact": phi_ok}
    elif tid == "T1-D4":
        sc = {"scan_kind": "energy", "level": "3p", "ke": [100.0, 200.0, 3], "theta": 0.0, "phi": 0.0}
        ref = refs.get_ref("def_C1_energy", "C1_cu111_r45", algorithm="inversion", default_mode=True, scan_cfg=sc)
        r_def = run_isolated_job(f"{tid}_def", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                "algorithm": "gmres", "default_mode": True, "scan": sc},
                                 work_dir=wd / "def")
        r_exp = run_isolated_job(f"{tid}_exp", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                                "scan": sc},
                                 env_extra=_EXP_K3_TREE, work_dir=wd / "exp")
        ok1, d1 = _check_res_vs_ref(r_def, ref, eps2_limit=0.10, is_polar=False, expected_len=3)
        ok2, d2 = _check_res_vs_ref(r_exp, ref, eps2_limit=5e-3, is_polar=False, expected_len=3)
        e_ok = (r_exp["data"] is not None and np.allclose(r_exp["data"]["energy"], [100.0, 150.0, 200.0]))
        passed, details = ok1 and ok2 and e_ok, {"def": d1, "exp": d2, "energy_exact": e_ok}
    elif tid == "T1-D5":
        res = run_isolated_job(tid, {"mode": "hdf5_roundtrip", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "scan": _scan_spec_for_case("C1_cu111_r45")},
                               env_extra=_EXP_K3_TREE, work_dir=wd)
        h5_ok = res["rc"] == 0 and res["data"] is not None and int(res["data"].get("h5_bit_exact", [0])[0]) == 1
        shutdown_ok = "PY_SHUTDOWN folder_exists=0" in res["log"]
        passed = h5_ok and shutdown_ok
        details = {"rc": res["rc"], "h5_bit_exact": h5_ok, "shutdown_cleaned": shutdown_ok}
    elif tid == "T1-E1":
        r0 = run_isolated_job(f"{tid}_s0", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                            "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                            "fixed_steps": 0, "scan": _scan_spec_for_case("C1_cu111_r45")},
                              env_extra={"MSSPEC_GPU_GMRES": "0"}, work_dir=wd / "s0")
        r2 = run_isolated_job(f"{tid}_s2", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                            "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                            "fixed_steps": 2, "scan": _scan_spec_for_case("C1_cu111_r45")},
                              env_extra={"MSSPEC_GPU_GMRES": "0"}, work_dir=wd / "s2")
        stops0 = [t.get("stop_after") for t in r0["parsed"]["tree_gmres"] if "stop_after" in t]
        stops2 = [t.get("stop_after") for t in r2["parsed"]["tree_gmres"] if "stop_after" in t]
        ok0 = r0["rc"] == 0 and r0["data"] is not None and validate_cross_section(r0["data"]["cs"], 180)[0] and (0 in stops0)
        ok2 = r2["rc"] == 0 and r2["data"] is not None and validate_cross_section(r2["data"]["cs"], 180)[0] and (2 in stops2)
        passed = ok0 and ok2
        details = {"stop0": stops0, "stop2": stops2, "rc0": r0["rc"], "rc2": r2["rc"]}
    elif tid == "T1-E2":
        ref = refs.get_ref("def_C1_polar", "C1_cu111_r45", algorithm="inversion", default_mode=True)
        eps_by_tol = {}
        ok_all = True
        for tol_v in (1e-2, 1e-3, 1e-4):
            r = run_isolated_job(f"{tid}_{tol_v:.0e}", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                        "algorithm": "gmres", "default_mode": False, "tol": tol_v, "cap": 60, "restart": 6,
                                                        "scan": _scan_spec_for_case("C1_cu111_r45")},
                                 env_extra=_EXP_K3_TREE, work_dir=wd / f"tol_{tol_v:.0e}")
            ok, d = _check_res_vs_ref(r, ref, eps2_limit=0.05, expected_len=180)
            ok_all = ok_all and ok
            eps_by_tol[f"{tol_v:.0e}"] = d.get("eps_2", float("inf"))
        mono = eps_by_tol["1e-04"] <= eps_by_tol["1e-02"]
        passed = ok_all and mono
        details = {"eps_2_by_tol": eps_by_tol, "monotonic_1e4_le_1e2": mono}
    elif tid == "T1-E3":
        ref = refs.get_ref("def_C1_polar", "C1_cu111_r45", algorithm="inversion", default_mode=True)
        sub = {}
        ok_all = True
        for rst in (2, 12):
            r = run_isolated_job(f"{tid}_r{rst}", {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                                   "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": rst,
                                                   "scan": _scan_spec_for_case("C1_cu111_r45")},
                                 env_extra=_EXP_K3_TREE, work_dir=wd / f"r{rst}")
            ok, d = _check_res_vs_ref(r, ref, eps2_limit=5e-3, expected_len=180)
            ok_all = ok_all and ok
            sub[f"restart_{rst}"] = d
        passed, details = ok_all, sub
    elif tid == "T1-E4":
        dw_params = {"calculation": {"vibrational_damping": "debye_waller", "use_debye_model": True,
                                     "temperature": 300.0, "debye_temperature": 343.0}}
        rigid_params = {"calculation": {"vibrational_damping": None}}
        ref_dw = refs.get_ref("dw_C1_polar", "C1_cu111_r45", algorithm="inversion", default_mode=False, params=dw_params)
        ref_rig = refs.get_ref("rigid_C1_polar", "C1_cu111_r45", algorithm="inversion", default_mode=False, params=rigid_params)
        r_dw = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                      "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                      "params": dw_params, "scan": _scan_spec_for_case("C1_cu111_r45")},
                                env_extra=_EXP_K3_TREE, work_dir=wd)
        ok, details = _check_res_vs_ref(r_dw, ref_dw, eps2_limit=5e-3, expected_len=180)
        diff_rig = float("nan")
        if r_dw["data"] is not None and ref_rig["data"] is not None:
            diff_rig = compute_5_metrics(r_dw["data"]["cs"], ref_rig["data"]["cs"], is_polar=False)["eps_2"]
        details["eps_2_vs_rigid"] = diff_rig
        passed = ok and (diff_rig > 1e-3)
    elif tid == "T1-E5":
        imod0_params = {"detector": {"rotate": True}, "source": {"theta": 45.0}}
        ref = refs.get_ref("imod0_C1_polar", "C1_cu111_r45", algorithm="inversion", default_mode=False, params=imod0_params)
        env = {**_EXP_K3_TREE, "MSSPEC_SOURCE_COMPRESSION": "1"}
        res = run_isolated_job(tid, {"mode": "scan", "cluster": {"kind": "baseline", "case_id": "C1_cu111_r45"},
                                     "algorithm": "gmres", "default_mode": False, "tol": 1e-3, "cap": 60, "restart": 6,
                                     "params": imod0_params, "scan": _scan_spec_for_case("C1_cu111_r45")},
                               env_extra=env, work_dir=wd)
        ok, details = _check_res_vs_ref(res, ref, eps2_limit=5e-3, expected_len=180)
        sc_lines = res["parsed"]["source_compression"]
        details["source_compression"] = sc_lines
        passed = ok and len(sc_lines) > 0
    else:
        raise ValueError(f"Unknown Tier 1 test ID: {tid}")

    return {"id": tid, "passed": bool(passed), "details": details}


def run_tier1(
    *,
    smoke: bool = False,
    dry_run: bool = False,
    shared_refs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    selected = [t for t in TIER1_CATALOG if (not smoke or t["smoke"])]
    if dry_run:
        cluster_checks = {}
        for t in selected:
            cid = t["case"]
            if cid not in cluster_checks:
                cl = build_cluster_by_spec({"kind": "baseline", "case_id": cid})
                assert cl is not None and len(cl) == BASELINE_CASES[cid]["expected_na"]
                cluster_checks[cid] = len(cl)
        return {
            "tier": "tier1",
            "dry_run": True,
            "smoke": smoke,
            "total_catalog": len(TIER1_CATALOG),
            "selected_count": len(selected),
            "test_ids": [t["id"] for t in selected],
            "cluster_na_verified": cluster_checks,
            "passed": True,
        }

    refs = _RefCache(_TIER1_WORK / "refs", shared_cache=shared_refs)
    results: list[dict[str, Any]] = []
    for t in selected:
        r = _run_test(t["id"], refs)
        results.append(r)
        print(f"[TIER1 {t['id']}] passed={r['passed']} details={r['details']}", flush=True)

    passed_count = sum(1 for r in results if r["passed"])
    return {
        "tier": "tier1",
        "dry_run": False,
        "smoke": smoke,
        "total_executed": len(results),
        "passed_count": passed_count,
        "failed_count": len(results) - passed_count,
        "passed": passed_count == len(results),
        "results": results,
    }
