"""Verify MSSPEC_GPU_POST=1 (GPU far-field projection) vs CPU reference (eps_2 < 1e-5)."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "msspec_src"
WORK = ROOT / ".work" / "test_gpu_post"
WORK.mkdir(parents=True, exist_ok=True)

WORKER = r"""
import json, math, resource, sys, time
import numpy as np
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
from ase.build import bulk

cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg['src'])
from msspec.calculator import MSSPEC

def build_cluster(formula, structure, a, emitter, hkl, radius):
    cell = bulk(formula, crystalstructure=structure, a=a, cubic=True)
    cell.set_tags([0 if s == emitter else 1 for s in cell.get_chemical_symbols()])
    normal = np.asarray(hkl, float) @ cell.cell.reciprocal()
    normal /= np.linalg.norm(normal)
    heights = [abs(np.dot(cell.cell[i], np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3])))
               / np.linalg.norm(np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3])) for i in range(3)]
    reach = radius + 3 * max(cell.cell.lengths()) + 3.0
    reps = int(math.ceil(2 * reach / min(heights))) + 1
    block = cell.repeat((reps, reps, reps))
    block.positions -= block.positions.mean(axis=0)
    block.rotate(normal, (0, 0, 1), center=(0, 0, 0))
    z = block.positions[:, 2]
    tags = block.get_tags()
    window = np.hypot(block.positions[:, 0], block.positions[:, 1]) < reach * 0.5
    levels = np.unique(np.round(z[window & (np.abs(z) < 2 * max(cell.cell.lengths()))], 2))[::-1]
    surface = levels[np.argmin(np.abs(levels))]
    below = [lv for lv in levels if lv <= surface + 1e-6]
    holding = [lv for lv in below if np.any((np.abs(z - lv) < 0.02) & (tags == 0) & window)]
    emitter_level = holding[0]
    cands = np.where((np.abs(z - emitter_level) < 0.02) & (tags == 0))[0]
    emitter_idx = cands[int(np.argmin(np.hypot(block.positions[cands, 0], block.positions[cands, 1])))]
    block.positions -= block.positions[emitter_idx]
    r = np.linalg.norm(block.positions, axis=1)
    keep = (r <= radius) & (block.positions[:, 2] <= (surface - emitter_level) + 0.02)
    cluster = block[keep]
    cluster.absorber = int(np.where(np.linalg.norm(cluster.positions, axis=1) < 1e-6)[0][0])
    cluster.set_pbc(False)
    return cluster

cluster = build_cluster(cfg['formula'], cfg['structure'], cfg['a'], cfg['emitter'], cfg['hkl'], cfg['radius'])
calc = MSSPEC(spectroscopy='PED', algorithm='gmres', folder=cfg['folder'], txt=None)
calc.calculation_parameters.set_parameter('linear_solver_tolerance', 1e-3)
calc.calculation_parameters.set_parameter('linear_solver_max_iterations', 60)
calc.calculation_parameters.set_parameter('linear_solver_restart', 6)
if cfg.get('use_dw', False):
    calc.calculation_parameters.use_debye_model = True
    calc.calculation_parameters.vibrational_damping = 'debye_waller'
    calc.calculation_parameters.temperature = 300.0
    calc.calculation_parameters.debye_temperature = 343.0
calc.set_atoms(cluster)

t_ph = [0.0]
orig_ph = calc.run_phagen
def wrap_ph():
    t0 = time.perf_counter()
    res = orig_ph()
    t_ph[0] += time.perf_counter() - t0
    return res
calc.run_phagen = wrap_ph

malloc = {'NPH_M': 200000, 'NDIM_M': 400000}
t0 = time.perf_counter()
try:
    if cfg['scan'] == 'stereo':
        data = calc.get_theta_phi_scan(level=cfg['level'], theta=np.linspace(0, 90, 46),
                                       phi=np.linspace(0, 360, 181),
                                       kinetic_energy=float(cfg['ke']), malloc=malloc)
    else:
        data = calc.get_theta_scan(level=cfg['level'], theta=np.linspace(-90, 89, 180),
                                   phi=0.0, kinetic_energy=float(cfg['ke']), malloc=malloc)
    ds = data.get_last_dset()
    wall = time.perf_counter() - t0
    np.savez(cfg['out'], cs=np.asarray(ds.cross_section), wall=wall, phagen=t_ph[0],
             spec=float(calc.resources.get('spec_time', 0.0)))
finally:
    calc.shutdown()
"""


def run_one(name, spec, scan, use_dw, gpu_post):
    folder = WORK / f"{name}_gp{gpu_post}"
    shutil.rmtree(folder, ignore_errors=True)
    out = WORK / f"{name}_gp{gpu_post}.npz"
    cfg = dict(spec)
    cfg.update({"src": str(SRC), "folder": str(folder), "out": str(out), "scan": scan, "use_dw": use_dw})
    env = os.environ.copy()
    env["TMPDIR"] = str(ROOT / ".work" / "tmp")
    env["MPLCONFIGDIR"] = str(ROOT / ".work" / "mpl")
    env["MSSPEC_GPU_GMRES"] = "1"
    env["MSSPEC_GPU_GMRES_KERNEL"] = "k3_axial_cached"
    env["MSSPEC_GPU_GMRES_PRECOND"] = "tree_gpu"
    env["MSSPEC_GPU_POST"] = str(gpu_post)
    p = subprocess.run([sys.executable, "-c", WORKER, json.dumps(cfg)],
                       env=env, capture_output=True, text=True, timeout=180)
    assert p.returncode == 0, f"{name} gp={gpu_post} failed rc={p.returncode}\n{p.stderr[-1500:]}"
    d = np.load(out)
    txt = p.stdout + "\n" + p.stderr
    gp_line = [l for l in txt.splitlines() if "GPU_POST " in l]
    ms_line = [l for l in txt.splitlines() if "MSSPEC_TIMING" in l]
    tree_s, solve_s = 0.0, 0.0
    if ms_line:
        parts = ms_line[-1].split("=", 1)[1].split()
        tree_s, solve_s = float(parts[1]), float(parts[2])
    post_cpu_eq = max(0.0, float(d["spec"]) - tree_s - solve_s)
    gp_s = 0.0
    if gp_line:
        m = re.search(r"post_gpu_s=([0-9.]+)", gp_line[-1])
        if m:
            gp_s = float(m.group(1))
    return {"cs": d["cs"], "wall": float(d["wall"]), "spec": float(d["spec"]),
            "post_eq": post_cpu_eq, "gp_s": gp_s, "gp_line": gp_line}


CASES = [
    ("C1_polar",   {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1,1,1], "radius": 4.5, "level": "3p", "ke": 150.0}, "polar", False),
    ("C3_stereo",  {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1,1,1], "radius": 9.5, "level": "3p", "ke": 150.0}, "stereo", False),
    ("C5_w4f_pol", {"formula": "W",  "structure": "bcc", "a": 3.165, "emitter": "W",  "hkl": [1,1,0], "radius": 6.5, "level": "4f", "ke": 100.0}, "polar", False),
    ("C1_dw_pol",  {"formula": "Cu", "structure": "fcc", "a": 3.615, "emitter": "Cu", "hkl": [1,1,1], "radius": 4.5, "level": "3p", "ke": 150.0}, "polar", True),
]

for cname, spec, sc, dw in CASES:
    r0 = run_one(cname, spec, sc, dw, 0)
    r1 = run_one(cname, spec, sc, dw, 1)
    eps2 = float(np.linalg.norm(r1["cs"] - r0["cs"]) / np.linalg.norm(r0["cs"]))
    maxd = float(np.max(np.abs(r1["cs"] - r0["cs"])) / np.max(np.abs(r0["cs"])))
    speed = r0["post_eq"] / max(r1["gp_s"], 1e-6)
    print(f"[{cname:10s}] npts={len(r0['cs']):4d} eps2={eps2:.3e} maxd={maxd:.3e} "
          f"cpu_post={r0['post_eq']:.4f}s gpu_post_kernel={r1['gp_s']:.5f}s gpu_post_loop={r1['post_eq']:.4f}s "
          f"wall={r0['wall']:.3f}s->{r1['wall']:.3f}s kernel_speedup={speed:.1f}x")
    assert eps2 < 1e-5, f"{cname} eps2={eps2} >= 1e-5!"
    assert r1["gp_line"], f"{cname} missing GPU_POST line!"

print("ALL GPU_POST TESTS PASSED!")
