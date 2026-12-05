#!/usr/bin/env bash
# Build the environments of the lightgbm releases, see ../../README.md.
#
# usage: setup.sh [release ...]     e.g. `setup.sh 1 4.7.0 4.7.0-cuda 4.0.0-cuda`
#
# One environment per release under envs/. Sources and build trees go to a
# scratch directory. Needs git, cmake, a C++ compiler, uv, micromamba, and for
# the CUDA build of 4.7.0 nvcc in /usr/local/cuda (the older CUDA builds bring
# their own CUDA 12.8, which needs curl and dpkg-deb). 4.0.0-cuda, 4.3.0-cuda
# and 4.6.0-cuda were replayed into a fresh envs/ on an RTX 5060 Ti box (driver
# 580). TL_NO_WARM=1 skips filling the cache of GPU code (see warm_jit_cache).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
envs=$here/envs
scratch=${TL_SCRATCH:-/tmp/lightgbm}
# parallel compile jobs (TL_JOBS, default 8)
export MAKEFLAGS=-j${TL_JOBS:-8} CMAKE_BUILD_PARALLEL_LEVEL=${TL_JOBS:-8}
# keep uv from picking up the settings of the enclosing repo (exclude-newer...)
export UV_NO_CONFIG=1
mkdir -p "$envs" "$scratch"

# tag v1 (2017-04-24), the first tagged release, CPU only. Built from source
# with the gcc of the system; the Python package at that tag calls itself
# 0.1, so the tag is recorded in TL_VERSION for the driver to report.
build_1() {
    local env=$envs/lightgbm-1 src=$scratch/LightGBM-v1
    rm -rf "$env" "$src"
    micromamba create -y -p "$env" --override-channels -c conda-forge \
        python=3.6 numpy scipy
    git clone --depth 1 --branch v1 https://github.com/microsoft/LightGBM.git "$src"
    for patch in "$here"/patches/v1-*.patch; do
        [ -e "$patch" ] && git -C "$src" apply "$patch"
    done
    cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release
    make -C "$src/build"
    # the build drops lib_lightgbm.so in the root of the source tree, where
    # python-package/setup.py looks for it and installs it as a data file
    (cd "$src/python-package" && "$env/bin/python" setup.py install)
    {
        echo 1
        git -C "$src" rev-parse HEAD
    } > "$env/TL_VERSION"
}

# latest release, PyPI wheel: CPU and the OpenCL learner (`device_type="gpu"`,
# compiled into the Linux wheels since 4.0)
build_4.7.0() {
    local env=$envs/lightgbm-4.7.0
    rm -rf "$env"
    uv venv --python 3.12 "$env"
    uv pip install --python "$env/bin/python" lightgbm==4.7.0 numpy scipy
}

# the same release built from the sdist with the CUDA learner
# (`device_type="cuda"`), against the CUDA toolkit of the machine (13.2 on the
# RTX 3060 box, 13.4 on the Blackwell ones), only for the architecture of its
# GPU (sm_86 on the RTX 3060, sm_120 on the RTX 5060 Ti / RTX PRO 5000), read
# from nvidia-smi; TL_CUDA_ARCH overrides it, e.g. to build without a GPU,
# but the binary then runs only on that architecture. With USE_CUDA the
# build also requires NCCL (multi-GPU training, unused here): it comes from
# NVIDIA's pip wheel, which has only the shared library, without the
# unversioned symlink that the linker looks for, and whose header the C++
# sources only find on the default include path, hence the -I. `run` puts the
# library on LD_LIBRARY_PATH.
build_4.7.0-cuda() {
    local env=$envs/lightgbm-4.7.0-cuda nccl arch
    arch=${TL_CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d .)}
    rm -rf "$env"
    uv venv --python 3.12 "$env"
    uv pip install --python "$env/bin/python" nvidia-nccl-cu13==2.32.7
    nccl=$env/lib/python3.12/site-packages/nvidia/nccl
    ln -sf libnccl.so.2 "$nccl/lib/libnccl.so"
    PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc \
        NCCL_ROOT=$nccl \
        uv pip install --python "$env/bin/python" --no-binary lightgbm \
        --config-settings=cmake.define.USE_CUDA=ON \
        --config-settings=cmake.define.BUILD_WITH_SHARED_NCCL=ON \
        --config-settings=cmake.define.CMAKE_CXX_FLAGS="-I$nccl/include" \
        --config-settings=cmake.define.CMAKE_CUDA_FLAGS="-I$nccl/include" \
        --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES="$arch" \
        --config-settings=build.verbose=true \
        lightgbm==4.7.0 numpy scipy
}

# CUDA 12.8 (nvcc, runtime, CCCL), unpacked from NVIDIA's Ubuntu 24.04 apt
# repository under envs/ without installing it, for the older releases: their
# stock CUDA flags target sm_60 to sm_70, which CUDA 13 no longer accepts.
# 12.8 is the first CUDA that knows Blackwell (sm_120) and supports gcc 13.
cuda_12.8() {
    local root=$envs/cuda-12.8-root p
    local repo=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
    [ -x "$root/usr/local/cuda-12.8/bin/nvcc" ] && return 0
    mkdir -p "$scratch/debs" "$root"
    for p in cuda-nvcc-12-8_12.8.93 cuda-crt-12-8_12.8.93 cuda-nvvm-12-8_12.8.93 \
        cuda-cudart-12-8_12.8.90 cuda-cudart-dev-12-8_12.8.90 \
        cuda-cccl-12-8_12.8.90 cuda-driver-dev-12-8_12.8.90; do
        curl -sSfo "$scratch/debs/${p}-1_amd64.deb" "$repo/${p}-1_amd64.deb"
        dpkg-deb -x "$scratch/debs/${p}-1_amd64.deb" "$root"
    done
}

# Releases with the new CUDA learner (`device_type="cuda"`, 4.0.0 on), from
# the PyPI sdist with USE_CUDA=ON, against CUDA 12.8 with the release's own
# architecture flags (CUDA runtime linked statically). Up to 4.5 those stop
# at sm_86 / sm_90 plus PTX, which the driver compiles on the fly for a
# Blackwell card: warm_jit_cache does it once. Dependencies as of the day
# after the release.
build_cuda_sdist() {  # release, python, date for --exclude-newer
    local env=$envs/lightgbm-$1-cuda cuda=$envs/cuda-12.8-root/usr/local/cuda-12.8
    cuda_12.8
    rm -rf "$env"
    uv venv --python "$2" "$env"
    PATH=$cuda/bin:$PATH CUDACXX=$cuda/bin/nvcc CUDA_PATH=$cuda CUDA_HOME=$cuda \
        uv pip install --python "$env/bin/python" --exclude-newer "$3" \
        --no-binary lightgbm --no-cache \
        --config-settings=cmake.define.USE_CUDA=ON \
        --config-settings=cmake.define.CUDA_TOOLKIT_ROOT_DIR="$cuda" \
        --config-settings=cmake.define.CUDAToolkit_ROOT="$cuda" \
        --config-settings=cmake.define.CMAKE_CUDA_COMPILER="$cuda/bin/nvcc" \
        "lightgbm==$1" numpy scipy
    warm_jit_cache "$1"
}
build_4.0.0-cuda() { build_cuda_sdist 4.0.0 3.11 2023-07-14; }
build_4.3.0-cuda() { build_cuda_sdist 4.3.0 3.12 2024-01-27; }
build_4.6.0-cuda() { build_cuda_sdist 4.6.0 3.12 2025-02-16; }

# Fill the driver's cache of GPU code compiled on the fly (see
# ../xgboost/setup.sh), with the cache size the harness sets. Skipped without
# a GPU, or with TL_NO_WARM=1 (then run the same command before timing).
warm_jit_cache() {
    nvidia-smi -L > /dev/null 2>&1 || return 0
    [ "${TL_NO_WARM:-}" != 1 ] || return 0
    CUDA_CACHE_MAXSIZE=4294967296 CUDA_MODULE_LOADING=EAGER "$here/run" lightgbm "$1" cuda \
        --data "$here/../../data/n10000_p100" --work 2 --threads 1
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(1 4.7.0 4.7.0-cuda)
for release in "${releases[@]}"; do
    echo "=== lightgbm $release"
    "build_$release"
done
