"""Comprehensive Milestone 2 verification suite for GPU GMRES accelerators.

Tests (each in its own isolated subprocess):
  1. K2 (k2_axial_onthefly): C1 ordered + C1 rattled (sigma=0.08 A) CHECK_MV & eps_2.
  2. K4 (k4_disp_fp32/tf32/fp16): C1 exact +-dr parity (K4_TOL=1e-6) + default + C2 eps_2.
  3. K5 (k5_att_pruned): PRUNE_TAU / LTRUNC_TAU / combo on C3 -> pruning, l_eff, eps_2.
  4. P2 (block_3d): K=2, K=4, K=4 + CORE=8 on C1 & C2 -> CHECK_TREE & eps_2.
  5. P3 (poly_near): order=1, order=2 on C1 & C2 -> eps_2.
  6. Block GMRES (MSSPEC_GPU_GMRES_BLOCK=1): C1 (3p, 3 RHS) & C5 (4f, 7 RHS).
  7. CUDA Graphs (MSSPEC_GPU_GMRES_GRAPH=1): C1 & C2 exact parity vs GRAPH=0.
  8. Energy-scan warm-start (MSSPEC_GPU_GMRES_WARMSTART=1): C2 3-energy sweep (150, 155, 160 eV).
"""
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "msspec_src"
BENCH = ROOT / "benchmarks"
WORK = ROOT / ".work" / "calc"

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
from pilot_bench import CASES, build_cluster

case = next(c for c in CASES if c['id'] == cfg['case_id'])
cluster = build_cluster(case)
if cfg.get('rattle_sigma', 0.0) > 0.0:
    rng = np.random.default_rng(cfg.get('seed', 42))
    pos = cluster.positions.copy()
    ab = int(cluster.absorber)
    disp = rng.normal(0.0, cfg['rattle_sigma'], size=pos.shape)
    disp[ab] = 0.0
    cluster.positions = pos + disp

if cfg['alg'] == 'gmres':
    calc = MSSPEC(spectroscopy='PED', algorithm='gmres', folder=cfg['folder'], txt=None)
    calc.calculation_parameters.set_parameter('linear_solver_tolerance', cfg['tol'])
    calc.calculation_parameters.set_parameter('linear_solver_max_iterations', cfg['cap'])
    calc.calculation_parameters.set_parameter('linear_solver_restart', cfg['restart'])
else:
    calc = MSSPEC(spectroscopy='PED', algorithm='inversion', folder=cfg['folder'], txt=None)
calc.set_atoms(cluster)
energies = cfg.get('energies', [float(case['energy_eV'])])
try:
    results = {}
    for idx, ke in enumerate(energies):
        data = calc.get_theta_scan(level=case['level'], theta=np.linspace(-90, 89, 180),
                                   phi=0.0, kinetic_energy=float(ke))
        ds = data.get_last_dset()
        results[f"cs_{idx}"] = np.asarray(ds.cross_section)
    results["theta"] = np.asarray(ds.theta)
    np.savez(cfg['out'], **results)
finally:
    calc.shutdown()
"""


def run_case(name, case_id, alg, wd, env_extra=None, tol=1e-3, cap=60, restart=6,
             rattle_sigma=0.0, energies=None):
    out = os.path.join(wd, f"{name}.npz")
    folder = os.path.join(wd, f"calc_{name}")
    cfg = {
        "src": str(SRC),
        "bench": str(BENCH),
        "case_id": case_id,
        "alg": alg,
        "folder": folder,
        "out": out,
        "tol": tol,
        "cap": cap,
        "restart": restart,
        "rattle_sigma": rattle_sigma,
        "seed": 42,
    }
    if energies is not None:
        cfg["energies"] = [float(e) for e in energies]

    env = dict(os.environ)
    for k in list(env.keys()):
        if k.startswith("MSSPEC_GPU_GMRES") or k.startswith("MSSPEC_TREE_"):
            env.pop(k)
    env["TMPDIR"] = str(ROOT / ".work" / "tmp")
    env["MPLCONFIGDIR"] = str(ROOT / ".work" / "mpl")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env.update(env_extra or {})
    proc = subprocess.run([sys.executable, "-W", "ignore", "-c", WORKER, json.dumps(cfg)],
                          env=env, capture_output=True, text=True)
    txt = proc.stdout + proc.stderr
    npz = np.load(out) if proc.returncode == 0 and os.path.exists(out) else None
    gm_list = re.findall(
        r"GPU_GMRES kernel=(\S+) .*?setup_s=(\S+) solve_s=(\S+) matvec_s=(\S+) precond_s=(\S+) "
        r"ortho_s=(\S+) n_matvec=(\d+) iters_max=(\d+) vram_mb=(\S+) "
        r"pairs_kept=(\d+) pairs_tot=(\d+) mean_leff=(\S+) k4_grps=(\d+) k4_cov=(\S+) "
        r"block=(\d+) graph=(\d+) ws_used=(\d+)",
        txt,
    )
    mv = re.search(r"GPU_GMRES_CHECK_MV.*?rel_err=([0-9eE.+\-]+)", txt)
    tr = re.search(r"GPU_GMRES_CHECK_TREE.*?rel_err=([0-9eE.+\-]+)", txt)
    return {
        "rc": proc.returncode,
        "txt": txt,
        "npz": npz,
        "gm": gm_list,
        "mv_err": float(mv.group(1)) if mv else None,
        "tr_err": float(tr.group(1)) if tr else None,
    }


def eps2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="test_m2_", dir=WORK) as wd:
        # References via CPU LU (C1, C2, C5) and K0/K3 tol4 (C3, C1 rattled)
        r_c1_lu = run_case("ref_c1_lu", "C1_cu111_r45", "inversion", wd)
        assert r_c1_lu["rc"] == 0, r_c1_lu["txt"]
        ref_c1 = r_c1_lu["npz"]["cs_0"]

        r_c2_lu = run_case("ref_c2_lu", "C2_cu111_r75", "inversion", wd, energies=[150.0, 155.0, 160.0])
        assert r_c2_lu["rc"] == 0, r_c2_lu["txt"]
        ref_c2_150 = r_c2_lu["npz"]["cs_0"]
        ref_c2_155 = r_c2_lu["npz"]["cs_1"]
        ref_c2_160 = r_c2_lu["npz"]["cs_2"]

        r_c5_lu = run_case("ref_c5_lu", "C5_w110_r65", "inversion", wd)
        assert r_c5_lu["rc"] == 0, r_c5_lu["txt"]
        ref_c5 = r_c5_lu["npz"]["cs_0"]

        r_c1_rat_ref = run_case("ref_c1_rat", "C1_cu111_r45", "gmres", wd, {
            "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k0_fp64_axial",
            "MSSPEC_GPU_GMRES_PREC": "fp64", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
        }, tol=1e-4, rattle_sigma=0.08)
        assert r_c1_rat_ref["rc"] == 0, r_c1_rat_ref["txt"]
        ref_c1_rat = r_c1_rat_ref["npz"]["cs_0"]

        r_c3_ref = run_case("ref_c3", "C3_cu111_r95", "gmres", wd, {
            "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
            "MSSPEC_GPU_GMRES_PREC": "mp32_ref", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
        }, tol=1e-4)
        assert r_c3_ref["rc"] == 0, r_c3_ref["txt"]
        ref_c3 = r_c3_ref["npz"]["cs_0"]

        # 1. K2 ordered + rattled
        for lbl, sig, rf in [("K2_c1_ord", 0.0, ref_c1), ("K2_c1_rat", 0.08, ref_c1_rat)]:
            r = run_case(lbl, "C1_cu111_r45", "gmres", wd, {
                "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k2_axial_onthefly",
                "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
                "MSSPEC_GPU_GMRES_CHECK_MV": "1", "MSSPEC_TREE_AXIAL_TRANSLATION": "0",
            }, tol=1e-3, rattle_sigma=sig)
            assert r["rc"] == 0, r["txt"]
            e2 = eps2(r["npz"]["cs_0"], rf)
            print(f"[{lbl:16s}] mv_err={r['mv_err']:.3e} eps2={e2:.3e}")
            assert r["mv_err"] < 1e-6 and e2 < 1e-3

        # 2. K4 (exact parity + default + tf32 + fp16 on C1 & C2)
        r_ex = run_case("K4_c1_ex", "C1_cu111_r45", "gmres", wd, {
            "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k4_disp_fp32",
            "MSSPEC_GPU_GMRES_K4_TOL": "1e-6", "MSSPEC_GPU_GMRES_CHECK_MV": "1",
            "MSSPEC_TREE_AXIAL_TRANSLATION": "0",
        }, tol=1e-3)
        assert r_ex["rc"] == 0, r_ex["txt"]
        assert r_ex["mv_err"] < 2e-6 and eps2(r_ex["npz"]["cs_0"], ref_c1) < 1e-3
        print(f"[{'K4_c1_exact':16s}] mv_err={r_ex['mv_err']:.3e} eps2={eps2(r_ex['npz']['cs_0'], ref_c1):.3e}")

        for kern in ["k4_disp_fp32", "k4_disp_tf32", "k4_disp_fp16"]:
            for cid, rf in [("C1_cu111_r45", ref_c1), ("C2_cu111_r75", ref_c2_150)]:
                r = run_case(f"{kern}_{cid}", cid, "gmres", wd, {
                    "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": kern,
                    "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
                }, tol=1e-3)
                assert r["rc"] == 0, r["txt"]
                e2 = eps2(r["npz"]["cs_0"], rf)
                print(f"[{kern:16s}] {cid}: eps2={e2:.3e} solve={r['gm'][0][2]}")
                assert e2 < 1e-3

        # 3. K5 (prune / ltrunc / combo on C3)
        for lbl, extra, chk_p, chk_l in [
            ("K5_drop_5e3", {"MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "0"}, True, False),
            ("K5_drop_1e2", {"MSSPEC_GPU_GMRES_PRUNE_TAU": "1e-2", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "0"}, True, False),
            ("K5_ltrunc_1e2", {"MSSPEC_GPU_GMRES_PRUNE_TAU": "0", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2"}, False, True),
            ("K5_combo", {"MSSPEC_GPU_GMRES_PRUNE_TAU": "5e-3", "MSSPEC_GPU_GMRES_LTRUNC_TAU": "1e-2"}, True, True),
        ]:
            env = {"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k5_att_pruned"}
            env.update(extra)
            r = run_case(f"c3_{lbl}", "C3_cu111_r95", "gmres", wd, env, tol=1e-3)
            assert r["rc"] == 0, r["txt"]
            g = r["gm"][0]
            e2 = eps2(r["npz"]["cs_0"], ref_c3)
            print(f"[{lbl:16s}] C3: kept={g[9]}/{g[10]} leff={g[11]} solve={g[2]} eps2={e2:.3e}")
            assert e2 < 1e-3
            if chk_p:
                assert int(g[9]) < int(g[10])
            if chk_l:
                assert float(g[11]) < 10.0

        # 4. P2 (block_3d: K=2, K=4, K=4+CORE=8 on C1 & C2)
        for lbl, pk, pc in [("P2_K2", "2", "0"), ("P2_K4", "4", "0"), ("P2_core8", "4", "8")]:
            for cid, rf in [("C1_cu111_r45", ref_c1), ("C2_cu111_r75", ref_c2_150)]:
                r = run_case(f"{lbl}_{cid}", cid, "gmres", wd, {
                    "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                    "MSSPEC_GPU_GMRES_PRECOND": "block_3d", "MSSPEC_GPU_GMRES_P2_K": pk,
                    "MSSPEC_GPU_GMRES_P2_CORE": pc, "MSSPEC_GPU_GMRES_CHECK_TREE": "1",
                }, tol=1e-3)
                assert r["rc"] == 0, r["txt"]
                e2 = eps2(r["npz"]["cs_0"], rf)
                print(f"[{lbl:16s}] {cid}: blk_rel={r['tr_err']:.3e} it={r['gm'][0][7]} eps2={e2:.3e}")
                assert r["tr_err"] < 1e-5 and e2 < 1e-3

        # 5. P3 (poly_near: order=1, 2 on C1 & C2)
        for ord_s in ["1", "2"]:
            for cid, rf in [("C1_cu111_r45", ref_c1), ("C2_cu111_r75", ref_c2_150)]:
                r = run_case(f"P3_o{ord_s}_{cid}", cid, "gmres", wd, {
                    "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                    "MSSPEC_GPU_GMRES_PRECOND": "poly_near", "MSSPEC_GPU_GMRES_P3_ORDER": ord_s,
                }, tol=1e-3)
                assert r["rc"] == 0, r["txt"]
                e2 = eps2(r["npz"]["cs_0"], rf)
                print(f"[P3_ord{ord_s:10s}] {cid}: it={r['gm'][0][7]} solve={r['gm'][0][2]} eps2={e2:.3e}")
                assert e2 < 1e-3

        # 6. Block GMRES vs Independent on C1 (3p) & C5 (4f)
        for cid, rf in [("C1_cu111_r45", ref_c1), ("C5_w110_r65", ref_c5)]:
            r0 = run_case(f"indep_{cid}", cid, "gmres", wd, {
                "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_BLOCK": "0",
            }, tol=1e-3)
            r1 = run_case(f"block_{cid}", cid, "gmres", wd, {
                "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_BLOCK": "1",
            }, tol=1e-3)
            assert r0["rc"] == 0 and r1["rc"] == 0, r1["txt"]
            e2 = eps2(r1["npz"]["cs_0"], rf)
            print(f"[Block_{cid:10s}] indep=(nmv={r0['gm'][0][6]}, s={r0['gm'][0][2]}) "
                  f"block=(nmv={r1['gm'][0][6]}, s={r1['gm'][0][2]}, used={r1['gm'][0][14]}) eps2={e2:.3e}")
            assert r1["gm"][0][14] == "1" and e2 < 1e-3

        # 7. CUDA Graphs bit-exact / machine-exact parity on C1 & C2 (plus with P2 & P3)
        for cid, pc in [("C1_cu111_r45", "tree_gpu"), ("C2_cu111_r75", "tree_gpu"), ("C2_cu111_r75", "block_3d")]:
            rn = run_case(f"ng_{cid}_{pc}", cid, "gmres", wd, {
                "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                "MSSPEC_GPU_GMRES_PRECOND": pc, "MSSPEC_GPU_GMRES_GRAPH": "0",
            }, tol=1e-3)
            rg = run_case(f"gr_{cid}_{pc}", cid, "gmres", wd, {
                "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                "MSSPEC_GPU_GMRES_PRECOND": pc, "MSSPEC_GPU_GMRES_GRAPH": "1",
            }, tol=1e-3)
            assert rn["rc"] == 0 and rg["rc"] == 0, rg["txt"]
            diff = float(np.max(np.abs(rg["npz"]["cs_0"] - rn["npz"]["cs_0"])) / np.max(np.abs(rn["npz"]["cs_0"])))
            print(f"[Graph {cid:12s}] pc={pc:8s}: max_rel_diff={diff:.3e} graph_flag={rg['gm'][0][15]}")
            assert rg["gm"][0][15] == "1" and diff < 1e-10

        # 8. Energy-scan warm-start on C2 (150, 155, 160 eV in one process)
        r_cold = run_case("ws_cold", "C2_cu111_r75", "gmres", wd, {
            "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
            "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_WARMSTART": "0",
        }, tol=1e-3, energies=[150.0, 155.0, 160.0])
        r_warm = run_case("ws_warm", "C2_cu111_r75", "gmres", wd, {
            "MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
            "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu", "MSSPEC_GPU_GMRES_WARMSTART": "1",
        }, tol=1e-3, energies=[150.0, 155.0, 160.0])
        assert r_cold["rc"] == 0 and r_warm["rc"] == 0, r_warm["txt"]
        cold_its = [int(g[7]) for g in r_cold["gm"]]
        warm_its = [int(g[7]) for g in r_warm["gm"]]
        ws_flags = [int(g[16]) for g in r_warm["gm"]]
        ws_e2 = [eps2(r_warm["npz"][f"cs_{k}"], rf) for k, rf in enumerate([ref_c2_150, ref_c2_155, ref_c2_160])]
        print(f"[WarmStart C2   ] cold_iters={cold_its} warm_iters={warm_its} ws_used={ws_flags} eps2={[f'{v:.2e}' for v in ws_e2]}")
        assert ws_flags == [0, 1, 1]
        assert warm_its[1] < cold_its[1] and warm_its[2] < cold_its[2]
        assert all(v < 1e-3 for v in ws_e2)

        print("\nALL MILESTONE 2 ACCELERATOR TESTS PASSED!")


if __name__ == "__main__":
    main()
