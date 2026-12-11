# MsSpec GPU Matrix-Free Restarted GMRES (`msspec-gpu-gmres`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25089438.svg)](https://doi.org/10.5281/zenodo.25089438)

GPU-accelerated, matrix-free defect-corrected restarted GMRES formulation for real-space multiple-scattering photoelectron diffraction (PED, XPD, and LEPD) inside `MsSpec`.

This formulation solves the real-space Lippmann--Schwinger system $(\mathbf{I} - \mathbf{G}_0\mathbf{T})\mathbf{X} = \mathbf{B}$ without storing the $16N^2$ dense matrix, combining:

- Rotated $z$-axis Rehr--Albers pair propagation on CUDA GPUs with singularity-free double-precision Risbo $\mathrm{SU}(2)$ Wigner tables;
- First-order $\mathrm{SU}(2)$ Taylor displacement clustering for thermally disordered crystals and alloy interfaces;
- Analytical optical and curved-wave Born angular-momentum pruning inside an unpruned outer residual loop;
- GPU spanning-tree, nearest-neighbor polynomial, and coupled eight-atom core block-Jacobi preconditioners to stabilize strongly backscattering regimes where perturbative expansions diverge ($\rho(\mathbf{K}) \ge 1$).

Repository: https://github.com/medmo13/msspec-gpu-gmres  
Zenodo Archive (v1.0.0): https://doi.org/10.5281/zenodo.25089438 (all versions: https://doi.org/10.5281/zenodo.25089437)

## Repository Layout

- `msspec_src/`: Local `MsSpec` Python and Fortran source tree with GPU GMRES integration (`phd_gm_noso_nosp_nosym`), vectorized cluster loading, and SHA-256 `PHAGEN` disk caching.
- `gpu_solver/`: CUDA/C++ solver kernels, matrix-free axial operators, GPU preconditioners (`gmres_gpu.cu`, `kernels_matvec.cuh`, `precond_gpu.cuh`, `post_gpu.cuh`, `gmres_common.cuh`), and GPU hardware probe (`device_probe.cu`).
- `benchmarks/`: Automated benchmark drivers and analysis/plotting scripts across structural models, experimental XPD/LEPD comparisons (`Sb/Ag(111)`, `Au2Sn/Au(111)`, `Ag(001)`, `Cu(111)`), spectral diagnostics, and cluster-size scaling ceilings.
- `tests/`: Unit/integration tests (`smoke_clean.py`, `test_gpu_gmres.py`, `test_gpu_post.py`, `test_milestone2.py`, `test_phagen_cache.py`) and the opaque-box end-to-end verification suite (`tests/e2e_suite/`).
- `results/`: Saved probe outputs, CSV/JSON/NPZ benchmark summary archives, experimental raw inputs (`results/exp_ag001/raw/`, `results/exp_au2sn/raw/`), and generated figures.
- `rebuild.sh`: Build helper for the `phagen` and `spec` Fortran/CUDA shared libraries.

## Build and Verification

Update `VENV_BIN` in `rebuild.sh` (or use an active Python environment with `numpy`, `scipy`, `ase`, `gfortran`, and `nvcc`), build the bindings, and run the verification tests:

```bash
./rebuild.sh --all
python tests/smoke_clean.py
python tests/test_gpu_gmres.py
python tests/test_gpu_post.py
python tests/test_milestone2.py
```

For end-to-end naming hygiene and validation across tiers:

```bash
python tests/e2e_suite/run_e2e.py --hygiene-only --output-dir .work/e2e_suite/hygiene_check
```

## License

This software is distributed under the GNU General Public License v3.0 or later (`GPL-3.0-or-later`), see `LICENSE`, consistent with upstream `MsSpec`.
