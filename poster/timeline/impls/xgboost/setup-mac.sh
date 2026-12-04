#!/usr/bin/env bash
# macOS (arm64) counterpart of setup.sh, cpu configs only, for the releases
# built on macOS. Needs Apple clang, git, uv, micromamba.
# usage: setup-mac.sh [release ...]   (default: 0.1 3.4.1)
set -euxo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
scratch=${TL_SCRATCH:-/tmp/tl-mac/xgboost}
export CONDA_PKGS_DIRS=$scratch/pkgs  # keep micromamba's cache off the user's
export UV_NO_CONFIG=1
mkdir -p envs "$scratch"

build_0.1() {
    # The command-line program, built with its own Makefile but Apple clang:
    # -msse2 dropped (x86 only, and the code has no SSE intrinsics), OpenMP
    # through -Xpreprocessor -fopenmp and the llvm-openmp runtime of the env,
    # linked by full path with an rpath. The env is a conda one, so that it
    # carries libomp next to the python the driver needs.
    local env=$here/envs/xgboost-0.1 src=$scratch/xgboost-v0.1
    rm -rf "$env" "$src"
    micromamba create -y -p "$env" --override-channels -c conda-forge \
        python=3.12 numpy llvm-openmp
    git clone --depth 1 --branch v0.1 https://github.com/dmlc/xgboost.git "$src"
    mkdir -p "$env/src"
    git -C "$src" archive v0.1 | tar -x -C "$env/src"
    make -C "$env/src" CXX=/usr/bin/clang++ \
        "CFLAGS=-Wall -O3 -Wno-unknown-pragmas -Xpreprocessor -fopenmp -I$env/include" \
        "LDFLAGS=-pthread -lm $env/lib/libomp.dylib -Wl,-rpath,$env/lib"
    cp "$env/src/xgboost" "$env/bin/xgboost"
    echo "0.1 $(git -C "$src" rev-parse 'v0.1^{commit}')" > "$env/VERSION"
}

build_3.4.1() {
    # PyPI wheel (macosx arm64), as on Linux
    rm -rf envs/xgboost-3.4.1
    uv venv --python 3.12 envs/xgboost-3.4.1
    uv pip install --python envs/xgboost-3.4.1/bin/python --exclude-newer 2026-08-16 \
        xgboost==3.4.1 numpy
}

if [ $# -eq 0 ]; then set -- 0.1 3.4.1; fi
for release in "$@"; do "build_$release"; done
