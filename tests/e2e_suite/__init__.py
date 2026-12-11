"""Opaque-box E2E verification and 39-regime benchmark suite for Conv_EYE."""
from __future__ import annotations

from pathlib import Path

CONV_EYE_ROOT: Path = Path(__file__).resolve().parents[2]
MSSPEC_SRC: Path = CONV_EYE_ROOT / "msspec_src"
BENCHMARKS_DIR: Path = CONV_EYE_ROOT / "benchmarks"
RESULTS_DIR: Path = CONV_EYE_ROOT / "results"
TESTS_DIR: Path = CONV_EYE_ROOT / "tests"
E2E_SUITE_DIR: Path = Path(__file__).resolve().parent

WORK_ROOT: Path = CONV_EYE_ROOT / ".work" / "e2e_suite"
WORK_TMP: Path = CONV_EYE_ROOT / ".work" / "tmp"
WORK_MPL: Path = CONV_EYE_ROOT / ".work" / "mpl"
PHAGEN_CACHE_DIR: Path = CONV_EYE_ROOT / ".work" / "e2e_phagen_cache"
DEFAULT_REPORT_DIR: Path = WORK_ROOT / "reports"

SIBLING_REPOS: tuple[Path, ...] = (
    Path("/home/mohammed/Desktop/REAL-WORK/MsSpec_GRMES"),
    Path("/home/mohammed/Desktop/REAL-WORK/MsSpec_SE_fast"),
)
PROTECTED_DIRS: tuple[str, ...] = (
    "gpu_solver",
    "msspec_src",
    "benchmarks",
    "results",
)

VRAM_LIMIT_MIB: float = 3772.75  # 3.68 GiB RTX A500 Laptop GPU ceiling
HOST_LOAD_MAX: float = 1.5
VENV_PYTHON: str = "/home/mohammed/Desktop/REAL-WORK/MsSpec_GRMES/code/_venv/bin/python"
