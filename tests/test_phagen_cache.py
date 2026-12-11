"""Verify benchmarks/phagen_cache.py produces bit-exact results (eps_2 = 0.0) and fast cache hits."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "msspec_src"
WORK = ROOT / ".work" / "test_phagen_cache"
shutil.rmtree(WORK, ignore_errors=True)
WORK.mkdir(parents=True, exist_ok=True)
CACHE_DIR = WORK / "cache"

WORKER = r"""
import json, math, resource, sys, time
import numpy as np
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
if soft != hard:
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
from ase.build import bulk

cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg['src'])
sys.path.insert(0, cfg['bench'])
from msspec.calculator import MSSPEC
from phagen_cache import wrap_calc_phagen

cell = bulk('Cu', crystalstructure='fcc', a=3.615, cubic=True)
cell.set_tags([0] * len(cell))
normal = np.asarray([1, 1, 1], float) @ cell.cell.reciprocal()
normal /= np.linalg.norm(normal)
heights = [abs(np.dot(cell.cell[i], np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3])))
           / np.linalg.norm(np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3])) for i in range(3)]
radius = 4.5
reach = radius + 3 * max(cell.cell.lengths()) + 3.0
reps = int(math.ceil(2 * reach / min(heights))) + 1
block = cell.repeat((reps, reps, reps))
block.positions -= block.positions.mean(axis=0)
block.rotate(normal, (0, 0, 1), center=(0, 0, 0))
z = block.positions[:, 2]
window = np.hypot(block.positions[:, 0], block.positions[:, 1]) < reach * 0.5
levels = np.unique(np.round(z[window & (np.abs(z) < 2 * max(cell.cell.lengths()))], 2))[::-1]
surface = levels[np.argmin(np.abs(levels))]
below = [lv for lv in levels if lv <= surface + 1e-6]
emitter_level = below[0]
cands = np.where(np.abs(z - emitter_level) < 0.02)[0]
emitter_idx = cands[int(np.argmin(np.hypot(block.positions[cands, 0], block.positions[cands, 1])))]
block.positions -= block.positions[emitter_idx]
r = np.linalg.norm(block.positions, axis=1)
keep = (r <= radius) & (block.positions[:, 2] <= (surface - emitter_level) + 0.02)
cluster = block[keep]
cluster.absorber = int(np.where(np.linalg.norm(cluster.positions, axis=1) < 1e-6)[0][0])
cluster.set_pbc(False)

calc = MSSPEC(spectroscopy='PED', algorithm='gmres', folder=cfg['folder'], txt=None)
calc.calculation_parameters.set_parameter('linear_solver_tolerance', 1e-3)
calc.calculation_parameters.set_parameter('linear_solver_max_iterations', 60)
calc.calculation_parameters.set_parameter('linear_solver_restart', 6)
calc.set_atoms(cluster)

ph_times = []
hits = []
if cfg['use_cache']:
    wrap_calc_phagen(calc, cfg['cache_dir'], phagen_calls_list=ph_times, hit_flags_list=hits)
else:
    orig_ph = calc.run_phagen
    def wrap_ph():
        t0 = time.perf_counter()
        res = orig_ph()
        ph_times.append(time.perf_counter() - t0)
        return res
    calc.run_phagen = wrap_ph

t0 = time.perf_counter()
try:
    data = calc.get_theta_scan(level='3p', theta=np.linspace(-90, 89, 180), phi=0.0,
                               kinetic_energy=150.0, malloc={'NPH_M': 200000, 'NDIM_M': 400000})
    ds = data.get_last_dset()
    wall = time.perf_counter() - t0
    np.savez(cfg['out'], cs=np.asarray(ds.cross_section), wall=wall,
             phagen_s=float(sum(ph_times)), hits=np.asarray(hits, dtype=int))
finally:
    calc.shutdown()
"""


def run_case(tag, use_cache):
    folder = WORK / f"run_{tag}"
    shutil.rmtree(folder, ignore_errors=True)
    out = WORK / f"run_{tag}.npz"
    cfg = {
        "src": str(SRC),
        "bench": str(ROOT / "benchmarks"),
        "folder": str(folder),
        "out": str(out),
        "use_cache": use_cache,
        "cache_dir": str(CACHE_DIR),
    }
    env = os.environ.copy()
    env["TMPDIR"] = str(ROOT / ".work" / "tmp")
    env["MPLCONFIGDIR"] = str(ROOT / ".work" / "mpl")
    env["MSSPEC_GPU_GMRES"] = "1"
    env["MSSPEC_GPU_GMRES_KERNEL"] = "k3_axial_cached"
    env["MSSPEC_GPU_GMRES_PRECOND"] = "tree_gpu"
    env["MSSPEC_GPU_POST"] = "1"
    p = subprocess.run([sys.executable, "-c", WORKER, json.dumps(cfg)],
                       env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, f"{tag} failed rc={p.returncode}\n{p.stderr[-1500:]}"
    return np.load(out)


r_uncached = run_case("uncached", False)
r_miss = run_case("cached_miss", True)
r_hit = run_case("cached_hit", True)

eps_miss = float(np.linalg.norm(r_miss["cs"] - r_uncached["cs"]) / np.linalg.norm(r_uncached["cs"]))
eps_hit = float(np.linalg.norm(r_hit["cs"] - r_uncached["cs"]) / np.linalg.norm(r_uncached["cs"]))

print(f"[uncached]    phagen={float(r_uncached['phagen_s']):.4f}s wall={float(r_uncached['wall']):.4f}s")
print(f"[cached_miss] phagen={float(r_miss['phagen_s']):.4f}s wall={float(r_miss['wall']):.4f}s "
      f"hits={r_miss['hits'].tolist()} eps2={eps_miss:.3e}")
print(f"[cached_hit]  phagen={float(r_hit['phagen_s']):.4f}s wall={float(r_hit['wall']):.4f}s "
      f"hits={r_hit['hits'].tolist()} eps2={eps_hit:.3e}")

assert r_miss["hits"].tolist() == [0], f"Expected miss [0], got {r_miss['hits'].tolist()}"
assert r_hit["hits"].tolist() == [1], f"Expected hit [1], got {r_hit['hits'].tolist()}"
assert eps_miss == 0.0, f"Cache miss eps2={eps_miss} != 0.0"
assert eps_hit == 0.0, f"Cache hit eps2={eps_hit} != 0.0"
assert float(r_hit["phagen_s"]) < 0.1, f"Cache hit too slow: {float(r_hit['phagen_s']):.4f}s"

print("ALL PHAGEN CACHE TESTS PASSED!")
