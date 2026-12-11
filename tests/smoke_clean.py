"""Smoke test for the copied CPU MsSpec build (LU + CPU Tree-GMRES)."""
import json
import os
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
from ase.build import bulk
from msspec.calculator import MSSPEC
from msspec.utils import center_cluster, cut_sphere, cut_plane, get_atom_index

a0 = 3.61
cluster = bulk('Cu', a=a0, cubic=True).repeat((2, 2, 2))
center_cluster(cluster)
cluster = cut_sphere(cluster, radius=a0 + 0.01)
cluster = cut_plane(cluster, z=0.1)
cluster.absorber = get_atom_index(cluster, 0, 0, -a0)

if cfg['algorithm'] == 'gmres':
    calc = MSSPEC(spectroscopy='PED', algorithm='gmres', folder=cfg['folder'], txt=None)
    calc.calculation_parameters.set_parameter('linear_solver_tolerance', 1e-3)
    calc.calculation_parameters.set_parameter('linear_solver_max_iterations', 20)
    calc.calculation_parameters.set_parameter('linear_solver_restart', 6)
else:
    calc = MSSPEC(spectroscopy='PED', algorithm='inversion', folder=cfg['folder'], txt=None)
calc.set_atoms(cluster)
try:
    data = calc.get_theta_scan(level='2p3/2', theta=np.linspace(-90, 89, 180), phi=0, kinetic_energy=300.0)
    np.save(cfg['out'], np.asarray(data[-1].cross_section))
finally:
    calc.shutdown()
"""


def run_one(name, algorithm, workdir):
    out = os.path.join(workdir, f"{name}.npy")
    folder = os.path.join(workdir, f"calc_{name}")
    cfg = {"src": str(SRC), "algorithm": algorithm, "folder": folder, "out": out}
    env = dict(os.environ)
    env["TMPDIR"] = str(ROOT / ".work" / "tmp")
    env["MPLCONFIGDIR"] = str(ROOT / ".work" / "mpl")
    proc = subprocess.run([sys.executable, "-c", WORKER, json.dumps(cfg)],
                          env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{name} failed rc={proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
    return np.load(out), proc.stdout + proc.stderr


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="smoke_clean_", dir=WORK) as wd:
        lu, _ = run_one("lu", "inversion", wd)
        gm, gm_out = run_one("gmres", "gmres", wd)
        rel = np.linalg.norm(gm - lu) / np.linalg.norm(lu)
        print(f"SMOKE_CLEAN lu.shape={lu.shape} rel_l2={rel:.3e}")
        assert rel < 2e-3, f"Unexpected rel_l2={rel}"
        print("SMOKE_CLEAN PASS")


if __name__ == "__main__":
    main()
