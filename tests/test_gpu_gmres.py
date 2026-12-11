"""Verification suite for GPU matrix-free restarted GMRES in MsSpec."""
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
WORK = ROOT / ".work" / "calc"

WORKER = r"""
import json, resource, sys
import numpy as np
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))

cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg['src'])

from ase import Atoms
from ase.build import bulk
from msspec.calculator import MSSPEC
from msspec.utils import center_cluster, cut_sphere, cut_plane, get_atom_index

if cfg['case'] == 'cu_small_polar':
    a0 = 3.61
    cluster = bulk('Cu', a=a0, cubic=True).repeat((2, 2, 2))
    center_cluster(cluster)
    cluster = cut_sphere(cluster, radius=a0 + 0.01)
    cluster = cut_plane(cluster, z=0.1)
    cluster.absorber = get_atom_index(cluster, 0, 0, -a0)
    level, ke = '2p3/2', 300.0
elif cfg['case'] == 'cu111_r45_stereo':
    a = 3.615
    cell = bulk('Cu', crystalstructure='fcc', a=a, cubic=True)
    cell.set_tags([0 for _ in cell])
    normal = np.asarray([1, 1, 1], float) @ cell.cell.reciprocal()
    normal /= np.linalg.norm(normal)
    block = cell.repeat((7, 7, 7))
    block.positions -= block.positions.mean(axis=0)
    block.rotate(normal, (0, 0, 1), center=(0, 0, 0))
    z = block.positions[:, 2]
    window = np.hypot(block.positions[:, 0], block.positions[:, 1]) < 6.0
    levels = np.unique(np.round(z[window & (np.abs(z) < 2 * a)], 2))[::-1]
    surface = levels[np.argmin(np.abs(levels))]
    emitter_level = [lv for lv in levels if lv <= surface + 1e-6][0]
    cands = np.where(np.abs(z - emitter_level) < 0.02)[0]
    emitter = cands[int(np.argmin(np.hypot(block.positions[cands, 0], block.positions[cands, 1])))]
    block.positions -= block.positions[emitter]
    r = np.linalg.norm(block.positions, axis=1)
    cluster = block[(r <= 4.5) & (block.positions[:, 2] <= (surface - emitter_level) + 0.02)]
    cluster.absorber = int(np.where(np.linalg.norm(cluster.positions, axis=1) < 1e-6)[0][0])
    cluster.set_pbc(False)
    level, ke = '3p', 150.0
else:
    raise ValueError(cfg['case'])

if cfg['algorithm'] == 'gmres':
    calc = MSSPEC(spectroscopy='PED', algorithm='gmres', folder=cfg['folder'], txt=None)
    calc.calculation_parameters.set_parameter('linear_solver_tolerance', cfg['tol'])
    calc.calculation_parameters.set_parameter('linear_solver_max_iterations', cfg['cap'])
    calc.calculation_parameters.set_parameter('linear_solver_restart', cfg['restart'])
else:
    calc = MSSPEC(spectroscopy='PED', algorithm='inversion', folder=cfg['folder'], txt=None)

calc.set_atoms(cluster)
try:
    if cfg['scan'] == 'polar':
        data = calc.get_theta_scan(level=level, theta=np.linspace(-90, 89, 180), phi=0.0, kinetic_energy=ke)
        ds = data.get_last_dset()
        np.savez(cfg['out'], theta=np.asarray(ds.theta), cross_section=np.asarray(ds.cross_section))
    else:
        data = calc.get_theta_phi_scan(level=level, theta=np.linspace(0, 90, 46),
                                       phi=np.linspace(0, 360, 181), kinetic_energy=ke,
                                       malloc={'NPH_M': 200000, 'NDIM_M': 400000})
        ds = data.get_last_dset()
        np.savez(cfg['out'], theta=np.asarray(ds.theta), phi=np.asarray(ds.phi),
                 cross_section=np.asarray(ds.cross_section))
finally:
    calc.shutdown()
"""


def run_case(name, case, scan, algorithm, workdir, env_extra=None, tol=1e-3, cap=30, restart=6):
    out = os.path.join(workdir, f"{name}.npz")
    folder = os.path.join(workdir, f"calc_{name}")
    cfg = {
        "src": str(SRC),
        "case": case,
        "scan": scan,
        "algorithm": algorithm,
        "folder": folder,
        "out": out,
        "tol": tol,
        "cap": cap,
        "restart": restart,
    }
    env = dict(os.environ)
    for k in list(env.keys()):
        if k.startswith("MSSPEC_GPU_GMRES") or k.startswith("MSSPEC_TREE_"):
            env.pop(k)
    env["TMPDIR"] = str(ROOT / ".work" / "tmp")
    env["MPLCONFIGDIR"] = str(ROOT / ".work" / "mpl")
    env.update(env_extra or {})
    proc = subprocess.run([sys.executable, "-c", WORKER, json.dumps(cfg)],
                          env=env, capture_output=True, text=True)
    stdout = proc.stdout + proc.stderr
    data = np.load(out) if proc.returncode == 0 and os.path.exists(out) else None
    return proc.returncode, stdout, data


def eps2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def extract_metric(text, tag):
    m = re.search(rf"{tag}.*?rel_err=([0-9eE.+\-]+)", text)
    if not m:
        raise AssertionError(f"Missing {tag} in output:\n{text}")
    return float(m.group(1))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="test_gpu_gmres_", dir=WORK) as wd:
        # 1. Reference CPU LU + CPU GMRES (polar)
        rc, out, lu = run_case("cpu_lu_polar", "cu_small_polar", "polar", "inversion", wd)
        assert rc == 0, out
        lu_cs = lu["cross_section"]

        rc, out, cpu_gm = run_case("cpu_gmres_polar", "cu_small_polar", "polar", "gmres", wd, tol=1e-3)
        assert rc == 0, out
        cpu_gm_cs = cpu_gm["cross_section"]
        assert eps2(cpu_gm_cs, lu_cs) < 2e-3

        # 2. Check MV & Check Tree exactness (against direct Gaunt reference + CPU MS_TREE_SOLVE)
        for kern, prec, mv_thr, tr_thr in [
            ("k0_fp64_axial", "fp64", 1e-12, 1e-12),
            ("k3_axial_cached", "mp32", 1e-5, 1e-5),
            ("k1_tiled_gaunt", "mp32", 1e-5, 1e-5),
        ]:
            env = {
                "MSSPEC_GPU_GMRES": "1",
                "MSSPEC_GPU_GMRES_KERNEL": kern,
                "MSSPEC_GPU_GMRES_PREC": prec,
                "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
                "MSSPEC_GPU_GMRES_CHECK_MV": "1",
                "MSSPEC_GPU_GMRES_CHECK_TREE": "1",
                "MSSPEC_TREE_AXIAL_TRANSLATION": "0",
            }
            rc, out, res = run_case(f"chk_{kern}", "cu_small_polar", "polar", "gmres", wd, env_extra=env, tol=1e-3)
            assert rc == 0, out
            mv_err = extract_metric(out, "GPU_GMRES_CHECK_MV")
            tr_err = extract_metric(out, "GPU_GMRES_CHECK_TREE")
            err_lu = eps2(res["cross_section"], lu_cs)
            print(f"[CHECK] {kern:16s} ({prec:4s}): mv_rel={mv_err:.3e} tree_rel={tr_err:.3e} eps2_vs_lu={err_lu:.3e}")
            assert mv_err < mv_thr, f"{kern} mv_err={mv_err} >= {mv_thr}"
            assert tr_err < tr_thr, f"{kern} tr_err={tr_err} >= {tr_thr}"
            assert err_lu < 5e-3, f"{kern} eps2_vs_lu={err_lu}"

        # 2b. Host-imported tree_gpu_host parity check against Fortran MS_TREE_SOLVE and CPU GMRES
        for label_h, kern_h, prec_h, tr_thr_h in [
            ("chk_host_fp64", "k0_fp64_axial", "fp64", 1e-12),
            ("chk_host_mp32", "k3_axial_cached", "mp32", 5e-7),
        ]:
            env_h = {
                "MSSPEC_GPU_GMRES": "1",
                "MSSPEC_GPU_GMRES_KERNEL": kern_h,
                "MSSPEC_GPU_GMRES_PREC": prec_h,
                "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu_host",
                "MSSPEC_GPU_GMRES_CHECK_TREE": "1",
            }
            rc, out, res_h = run_case(label_h, "cu_small_polar", "polar", "gmres", wd, env_extra=env_h, tol=1e-3)
            assert rc == 0, out
            tr_h = extract_metric(out, "GPU_GMRES_CHECK_TREE")
            print(f"[HOST]  {kern_h:16s} ({prec_h:4s}): tree_rel_vs_f77={tr_h:.3e}")
            assert tr_h < tr_thr_h, f"{label_h} tr_err={tr_h} >= {tr_thr_h}"
            if kern_h == "k0_fp64_axial":
                err_cpu_gm = eps2(res_h["cross_section"], cpu_gm_cs)
                print(f"[CHECK] k0_fp64_axial (tree_gpu_host) vs cpu_gmres rel={err_cpu_gm:.3e}")
                assert err_cpu_gm < 1e-5

        # 3. Preconditioner, Ortho, split_j variants
        for label, env in [
            ("k3_mgs", {"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                        "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
                        "MSSPEC_GPU_GMRES_ORTHO": "mgs"}),
            ("k3_notree", {"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                           "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "none",
                           "MSSPEC_GPU_GMRES_ORTHO": "reorth_classical"}),
            ("k3_splitj1", {"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                            "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
                            "MSSPEC_GPU_GMRES_SPLITJ": "1"}),
            ("k3_splitj4", {"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                            "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu",
                            "MSSPEC_GPU_GMRES_SPLITJ": "4"}),
            ("k3_mp32_ref", {"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                             "MSSPEC_GPU_GMRES_PREC": "mp32_ref", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu"}),
        ]:
            rc, out, res = run_case(label, "cu_small_polar", "polar", "gmres", wd, env_extra=env, tol=1e-3)
            assert rc == 0, out
            err_lu = eps2(res["cross_section"], lu_cs)
            assert "GPU_GMRES kernel=" in out, out
            print(f"[VAR]   {label:16s}: eps2_vs_lu={err_lu:.3e}")
            assert err_lu < 5e-3, f"{label} eps2_vs_lu={err_lu}"

        s1 = np.load(os.path.join(wd, "k3_splitj1.npz"))["cross_section"]
        s4 = np.load(os.path.join(wd, "k3_splitj4.npz"))["cross_section"]
        sj_diff = eps2(s1, s4)
        print(f"[CHECK] splitj1 vs splitj4 diff={sj_diff:.3e}")
        assert sj_diff < 1e-5

        # 4. Forced failure on GPU GMRES (no silent fallback)
        rc, out, _ = run_case("gpu_forced_fail", "cu_small_polar", "polar", "gmres", wd,
                              env_extra={"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached"},
                              tol=1e-12, cap=1)
        assert rc != 0 and "none_available" in out, f"Expected failure, rc={rc}, out=\n{out}"
        print(f"[FAIL]  forced_fail exited rc={rc} with none_available")

        # 5. Stereographic map test (0..90 deg, 5269 native points)
        rc, out, lu_st = run_case("cu111_lu_st", "cu111_r45_stereo", "stereo", "inversion", wd)
        assert rc == 0, out
        rc, out, gm_st = run_case("cu111_gpu_st", "cu111_r45_stereo", "stereo", "gmres", wd,
                                  env_extra={"MSSPEC_GPU_GMRES": "1", "MSSPEC_GPU_GMRES_KERNEL": "k3_axial_cached",
                                             "MSSPEC_GPU_GMRES_PREC": "mp32", "MSSPEC_GPU_GMRES_PRECOND": "tree_gpu"},
                                  tol=1e-3, cap=30)
        assert rc == 0, out
        assert np.array_equal(lu_st["theta"], gm_st["theta"]) and np.array_equal(lu_st["phi"], gm_st["phi"])
        npts = len(lu_st["cross_section"])
        st_err = eps2(gm_st["cross_section"], lu_st["cross_section"])
        one_minus_r = 1.0 - float(np.corrcoef(gm_st["cross_section"], lu_st["cross_section"])[0, 1])
        print(f"[STEREO] Cu(111) R=4.5A 150eV: npts={npts} eps2={st_err:.3e} 1-r={one_minus_r:.3e}")
        assert npts == 5269, f"Expected 5269 native directions, got {npts}"
        assert st_err < 3e-3 and one_minus_r < 1e-5
        print("ALL GPU GMRES TESTS PASSED")


if __name__ == "__main__":
    main()
