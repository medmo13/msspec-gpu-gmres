#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$ROOT/msspec_src"
VENV_BIN="/home/mohammed/Desktop/REAL-WORK/MsSpec_GRMES/code/_venv/bin"

export PATH="$VENV_BIN:$PATH"
export TMPDIR="$ROOT/.work/tmp"
export MPLCONFIGDIR="$ROOT/.work/mpl"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"

ALL=0
TARGETS=()
for arg in "$@"; do
  if [ "$arg" = "--all" ]; then
    ALL=1
  else
    TARGETS+=("$arg")
  fi
done

PY="$VENV_BIN/python"
F2PY_CMD="$VENV_BIN/f2py --f77exec=gfortran --f90exec=gfortran"

PHAGEN_DIR="$SRC/msspec/phagen/fortran"
SPEC_DIR="$SRC/msspec/spec/fortran"

if [ "$ALL" -eq 1 ] || [ ! -f "$PHAGEN_DIR/libphagen.so" ]; then
  echo "[phagen] building libphagen.so..."
  make -C "$PHAGEN_DIR" all NO_VENV=1 PYTHON="$PY" F2PY="$F2PY_CMD" BUILDDIR="$PHAGEN_DIR/build" VERBOSE=1
else
  echo "[phagen] libphagen.so exists, skipping (pass --all to rebuild)."
fi

if [ ${#TARGETS[@]} -eq 0 ]; then
  if [ "$ALL" -eq 1 ]; then
    TARGETS=(all)
  else
    TARGETS=(phd_mi phd_gm phd_se)
  fi
fi

for tgt in "${TARGETS[@]}"; do
  echo "[spec] building $tgt..."
  make -C "$SPEC_DIR" "$tgt" NO_VENV=1 PYTHON="$PY" F2PY="$F2PY_CMD" BUILDDIR="$SPEC_DIR/build" VERBOSE=1
done

echo "Build complete."
