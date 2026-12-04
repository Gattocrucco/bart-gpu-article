#!/usr/bin/env bash
# Build the environments of the lightgbm releases, see ../../README.md.
#
# usage: setup.sh [release ...]     e.g. `setup.sh 1 4.7.0 4.7.0-cuda`
#
# One environment per release under envs/. Sources and build trees go to a
# scratch directory. Needs git, cmake, a C++ compiler, uv, micromamba, and for
# the CUDA build nvcc in /usr/local/cuda.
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

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(1 4.7.0 4.7.0-cuda)
for release in "${releases[@]}"; do
    echo "=== lightgbm $release"
    "build_$release"
done
