#!/usr/bin/env bash
# Build the environments of the stochtree family under envs/, see ../../README.md.
# Run from this directory on the benchmark machine. Needs: build-essential
# (the system gcc compiles the C++ of all releases), cmake, uv, micromamba.
set -euxo pipefail
cd "$(dirname "$0")"
export MAKEFLAGS=-j2 CMAKE_BUILD_PARALLEL_LEVEL=2
mkdir -p envs

# --- xbart 0.1 and 0.1.8, PyPI ------------------------------------------------
# Only macOS/Windows wheels on PyPI: build the sdist (SWIG wrapper included,
# setup.py imports numpy) without build isolation, in a conda-forge Python of
# the time, with numpy of the time.
micromamba create -y -p "$PWD/envs/xbart-0.1" --override-channels -c conda-forge \
    python=3.7 numpy=1.16 pip setuptools
envs/xbart-0.1/bin/python -m pip install --no-build-isolation --no-deps \
    --no-binary :all: --no-cache-dir xbart==0.1

micromamba create -y -p "$PWD/envs/xbart-0.1.8" --override-channels -c conda-forge \
    python=3.8 numpy=1.18 pip setuptools
envs/xbart-0.1.8/bin/python -m pip install --no-build-isolation --no-deps \
    --no-binary :all: --no-cache-dir xbart==0.1.8

# --- stochtree 0.0.1, PyPI ------------------------------------------------------
# Only a macOS wheel: build the sdist (CMake, Release). The sdist declares no
# runtime dependencies, so install those explicitly, as of the release date.
uv venv --managed-python --python 3.12 envs/stochtree-0.0.1
uv pip install --python envs/stochtree-0.0.1/bin/python --exclude-newer 2024-07-10 \
    stochtree==0.0.1 numpy pandas scipy scikit-learn

# --- stochtree 0.4.5, PyPI (Linux wheel) ------------------------------------------
uv venv --python 3.13 envs/stochtree-0.4.5
uv pip install --python envs/stochtree-0.4.5/bin/python --exclude-newer 2026-06-30 \
    stochtree==0.4.5
