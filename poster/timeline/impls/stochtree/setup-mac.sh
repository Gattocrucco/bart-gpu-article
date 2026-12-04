#!/usr/bin/env bash
# macOS (arm64) counterpart of setup.sh, for the releases built on macOS.
# Run from this directory. Needs: Apple clang, uv, micromamba, curl.
# usage: setup-mac.sh [release ...]   (default: stochtree-0.4.5 xbart-0.1)
set -euxo pipefail
cd "$(dirname "$0")"
scratch=${TL_SCRATCH:-/tmp/tl-mac/stochtree}
export CONDA_PKGS_DIRS=$scratch/pkgs  # keep micromamba's cache off the user's
export UV_NO_CONFIG=1
mkdir -p envs "$scratch"

build() {
    case "$1" in
    xbart-0.1)
        # The sdist (SWIG wrapper included, so no swig needed), built with
        # Apple clang (conda-forge's Python sets CC=clang, CXX=clang++; flags
        # -O2 from that Python, -std=gnu++11 -g from setup.py). conda-forge has
        # no Python 3.7 for osx-arm64: Python 3.8 with the oldest numpy it
        # offers there, 1.19 (1.16 on Linux). setuptools < 70 for the
        # pkg_resources the driver uses.
        rm -rf envs/xbart-0.1
        micromamba create -y -p "$PWD/envs/xbart-0.1" --override-channels -c conda-forge \
            python=3.8 numpy=1.19 pip "setuptools<70"
        envs/xbart-0.1/bin/python -m pip install --no-build-isolation --no-deps \
            --no-binary :all: --no-cache-dir xbart==0.1
        ;;
    stochtree-0.4.5)
        # PyPI wheel (macosx arm64), as on Linux; it bundles its own libomp
        rm -rf envs/stochtree-0.4.5
        uv venv --python 3.13 envs/stochtree-0.4.5
        uv pip install --python envs/stochtree-0.4.5/bin/python --exclude-newer 2026-06-30 \
            stochtree==0.4.5
        ;;
    *)
        echo "no macOS recipe for $1" >&2
        return 1
        ;;
    esac
}

if [ $# -eq 0 ]; then set -- stochtree-0.4.5 xbart-0.1; fi
for release in "$@"; do build "$release"; done
