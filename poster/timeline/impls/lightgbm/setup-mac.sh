#!/usr/bin/env bash
# macOS (arm64) counterpart of setup.sh, cpu configs only.
#
# usage: setup-mac.sh [release ...]     e.g. `setup-mac.sh 1 4.7.0`
#
# Needs git, cmake, Apple clang, uv, micromamba. Apple clang has no OpenMP
# runtime: v1 gets one (llvm-openmp) from conda-forge, in its own env.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
envs=$here/envs
scratch=${TL_SCRATCH:-/tmp/tl-mac/lightgbm}
export CONDA_PKGS_DIRS=$scratch/pkgs  # keep micromamba's cache off the user's
export UV_NO_CONFIG=1
mkdir -p "$envs" "$scratch"

# tag v1, as in setup.sh, but: conda-forge Python 3.8 (there is no Python 3.6
# for osx-arm64), and Apple clang with llvm-openmp from the same env. CMake 4
# refuses cmake_minimum_required(VERSION 2.8) without the policy override, and
# its FindOpenMP needs to be told how Apple clang does OpenMP. The project's
# CMakeLists only adds OpenMP_CXX_FLAGS to the compile flags, so libomp is
# linked explicitly (by full path, so that -L does not also pick the env's
# libc++), with an rpath to the env.
build_1() {
    local env=$envs/lightgbm-1 src=$scratch/LightGBM-v1
    rm -rf "$env" "$src"
    micromamba create -y -p "$env" --override-channels -c conda-forge \
        python=3.8 numpy scipy llvm-openmp
    git clone --depth 1 --branch v1 https://github.com/microsoft/LightGBM.git "$src"
    for patch in "$here"/patches/v1-*.patch; do
        [ -e "$patch" ] && git -C "$src" apply "$patch"
    done
    local omp="-Xpreprocessor -fopenmp -I$env/include"
    local link="$env/lib/libomp.dylib -Wl,-rpath,$env/lib"
    cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
        "-DOpenMP_C_FLAGS=$omp" -DOpenMP_C_LIB_NAMES=omp \
        "-DOpenMP_CXX_FLAGS=$omp" -DOpenMP_CXX_LIB_NAMES=omp \
        "-DOpenMP_omp_LIBRARY=$env/lib/libomp.dylib" \
        "-DCMAKE_SHARED_LINKER_FLAGS=$link" "-DCMAKE_EXE_LINKER_FLAGS=$link"
    make -C "$src/build" -j4
    # on macOS too the build names the library lib_lightgbm.so (unless
    # APPLE_OUTPUT_DYLIB), which is what python-package/setup.py looks for
    (cd "$src/python-package" && "$env/bin/python" setup.py install)
    {
        echo 1
        git -C "$src" rev-parse HEAD
    } > "$env/TL_VERSION"
}

# PyPI wheel. The macOS wheels do not bundle an OpenMP runtime: the library
# loads @rpath/libomp.dylib with rpaths /opt/homebrew/opt/libomp/lib and
# /opt/local/lib/libomp, so this needs Homebrew's libomp (present here).
build_4.7.0() {
    local env=$envs/lightgbm-4.7.0
    rm -rf "$env"
    uv venv --python 3.12 "$env"
    uv pip install --python "$env/bin/python" lightgbm==4.7.0 numpy scipy
    [ -e /opt/homebrew/opt/libomp/lib/libomp.dylib ] ||
        echo "warning: no Homebrew libomp, lightgbm will not load" >&2
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(1 4.7.0)
for release in "${releases[@]}"; do
    echo "=== lightgbm $release"
    "build_$release"
done
