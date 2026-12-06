#!/usr/bin/env bash
# macOS (arm64) counterpart of setup.sh, cpu configs only, for the releases
# built on macOS. Needs Apple clang, git, uv, micromamba.
# usage: setup-mac.sh [release ...]   (default: 0.1 0.32 0.40 0.47 0.60 3.4.1)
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

# 0.32 to 0.60: the library of the python interface and the command-line
# program, built with their own Makefiles but Apple clang, as for 0.1: -msse2
# dropped (none of them has SSE intrinsics), OpenMP through -Xpreprocessor
# -fopenmp and the llvm-openmp of the env, otherwise the flags of each
# Makefile. Python 3.9, because 0.40 to 0.60 use collections.Mapping, gone in
# 3.10. The python interfaces stay in the source tree, where bench_old.py
# finds them; it reports the tag written to VERSION.
old_env() {  # old_env <release> <tag>: a fresh env with the source of the tag
    local env=$here/envs/xgboost-$1 git=$scratch/xgboost-git
    [ -d "$git" ] || git clone https://github.com/dmlc/xgboost.git "$git"
    rm -rf "$env"
    micromamba create -y -p "$env" --override-channels -c conda-forge \
        python=3.9 numpy scipy llvm-openmp
    mkdir -p "$env/src"
    # through a file: with pipefail, a pipe into bsdtar can fail on SIGPIPE
    git -C "$git" archive -o "$scratch/xgboost-$1.tar" "$2"
    tar -xf "$scratch/xgboost-$1.tar" -C "$env/src"
    echo "$1 $(git -C "$git" rev-parse "$2^{commit}")" > "$env/VERSION"
}

old_make() {  # old_make <release> <cflags> <target ...>
    local env=$here/envs/xgboost-$1 flags=$2
    shift 2
    make -j4 -C "$env/src" CC=/usr/bin/clang CXX=/usr/bin/clang++ \
        "CFLAGS=$flags -Xpreprocessor -fopenmp -I$env/include" \
        "LDFLAGS=-pthread -lm $env/lib/libomp.dylib -Wl,-rpath,$env/lib" "$@"
}

build_0.32() {
    old_env 0.32 v0.32
    old_make 0.32 "-Wall -O3 -Wno-unknown-pragmas -fPIC -pedantic" \
        xgboost wrapper/libxgboostwrapper.so
}

build_0.40() {
    # -Wno-c++11-narrowing: clang's default C++17 rejects the 32-bit magic
    # numbers given as int template arguments (gcc's C++98 then wrapped them)
    old_env 0.40 v0.40
    old_make 0.40 "-Wall -O3 -Wno-unknown-pragmas -Wno-c++11-narrowing -fPIC" \
        xgboost wrapper/libxgboostwrapper.so
}

build_0.47() {
    old_env 0.47 0.47
    old_make 0.47 "-Wall -O3 -Wno-unknown-pragmas -Wno-c++11-narrowing -funroll-loops -fPIC" \
        xgboost wrapper/libxgboostwrapper.so
}

build_0.60() {
    # with its two submodules at the commits the tag records. The command-line
    # CFLAGS reach the submodules' Makefiles too, hence the absolute -I
    local src=$here/envs/xgboost-0.60/src sub
    old_env 0.60 v0.60
    for sub in dmlc-core rabit; do
        [ -d "$scratch/$sub-git" ] || git clone "https://github.com/dmlc/$sub.git" "$scratch/$sub-git"
        git -C "$scratch/$sub-git" archive -o "$scratch/$sub-0.60.tar" \
            "$(git -C "$scratch/xgboost-git" rev-parse "v0.60:$sub")"
        tar -xf "$scratch/$sub-0.60.tar" -C "$src/$sub"
    done
    old_make 0.60 "-std=c++0x -Wall -O3 -Wno-unknown-pragmas -funroll-loops -I$src/include -I$src/dmlc-core/include -I$src/rabit/include -fPIC" \
        xgboost lib/libxgboost.so
}

build_3.4.1() {
    # PyPI wheel (macosx arm64), as on Linux
    rm -rf envs/xgboost-3.4.1
    uv venv --python 3.12 envs/xgboost-3.4.1
    uv pip install --python envs/xgboost-3.4.1/bin/python --exclude-newer 2026-08-16 \
        xgboost==3.4.1 numpy
}

if [ $# -eq 0 ]; then set -- 0.1 0.32 0.40 0.47 0.60 3.4.1; fi
for release in "$@"; do "build_$release"; done
