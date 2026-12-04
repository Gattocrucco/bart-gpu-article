#!/usr/bin/env bash
# Build the environments of the xgboost releases, see ../../README.md.
#
# usage: setup.sh [release ...]     e.g. `setup.sh 0.7 0.80 3.4.1`
#
# One environment per release under envs/ (plus the gcc 7 toolchain and the
# CUDA 9.2 compiler that 0.7 is built with). Sources and downloads go to a
# scratch directory. Needs git, cmake, make, a C++ compiler, curl, dpkg-deb,
# uv and micromamba (Ubuntu 24.04: gcc 13, cmake 3.28). Replayed as a script
# on a fresh Blackwell box (RTX 5060 Ti, driver 615) for 0.7, 0.80 and 3.4.1.
set -euxo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
envs=$here/envs
scratch=${TL_SCRATCH:-/tmp/xgboost}
# parallel compile jobs (TL_JOBS, default 8)
export MAKEFLAGS=-j${TL_JOBS:-8}
# keep uv from picking up the settings of the enclosing repo (exclude-newer...)
export UV_NO_CONFIG=1
mkdir -p "$envs" "$scratch"

# The GPU code of 0.7 and 0.80 is PTX only (compute_61), which the driver
# JIT-compiles for the GPU of the machine on first use (6-45 s) and caches in
# ~/.nv/ComputeCache: fill that cache now, so that timed runs never pay for it.
# Nothing to do without a GPU.
warm_jit_cache() {
    nvidia-smi -L > /dev/null 2>&1 || return 0
    CUDA_MODULE_LOADING=EAGER "$here/run" xgboost "$1" gpu_hist \
        --data "$here/../../data/n10000_p100" --work 2 --threads 1
}

# ---------------------------------------------------------------- 0.1
# A command-line program only, built with its own Makefile and the system gcc
# 13 (no patches needed). The driver python only writes the input buffers and
# reads the predictions, so any python with numpy does. The tag is taken from
# a full clone of the repository.
build_0.1() {
    local env=$envs/xgboost-0.1 git=$scratch/xgboost-git
    [ -d "$git" ] || git clone https://github.com/dmlc/xgboost.git "$git"
    rm -rf "$env"
    uv venv --python 3.12 "$env"
    uv pip install --python "$env/bin/python" numpy
    mkdir -p "$env/src"
    git -C "$git" archive v0.1 | tar -x -C "$env/src"
    make -C "$env/src"
    cp "$env/src/xgboost" "$env/bin/xgboost"
    # the release has no version string: record the tag and commit it was built from
    echo "0.1 $(git -C "$git" rev-parse 'v0.1^{commit}')" > "$env/VERSION"
}

# ---------------------------------------------------------------- 0.7
# Not on PyPI as a wheel (only 0.7.post3/4 sdists): build tag v0.7 from source,
# with CUDA, using a toolchain of the time: conda-forge gcc 7.3 and the CUDA 9.2
# compiler (the first CUDA that accepts gcc 7), unpacked from NVIDIA's Ubuntu
# 16.04 apt repository without installing it.
# (numpy 1.13 needs libgfortran.so.3 but does not depend on a package that has it)
build_0.7() {
    local env=$envs/xgboost-0.7 src=$envs/xgboost-0.7-src
    local cuda=$envs/cuda-9.2-root/usr/local/cuda-9.2
    local tc=$envs/gcc7/bin/x86_64-conda_cos6-linux-gnu-
    local repo=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1604/x86_64
    local p
    rm -rf "$env" "$envs/gcc7" "$envs/cuda-9.2-root" "$src"
    micromamba create -y -p "$env" -c conda-forge --override-channels \
        python=3.6 numpy=1.13 scipy=1.0 pip setuptools libgfortran=3.0.0
    micromamba create -y -p "$envs/gcc7" -c conda-forge --override-channels \
        gcc_linux-64=7.3 gxx_linux-64=7.3
    mkdir -p "$scratch/debs" "$envs/cuda-9.2-root"
    for p in cuda-nvcc-9-2 cuda-misc-headers-9-2 cuda-license-9-2 cuda-cudart-9-2 \
        cuda-cudart-dev-9-2 cuda-driver-dev-9-2 cuda-cuobjdump-9-2 cuda-nvprune-9-2; do
        curl -sSfo "$scratch/debs/${p}_9.2.148-1_amd64.deb" "$repo/${p}_9.2.148-1_amd64.deb"
        dpkg-deb -x "$scratch/debs/${p}_9.2.148-1_amd64.deb" "$envs/cuda-9.2-root"
    done
    git clone --depth 1 --branch v0.7 https://github.com/dmlc/xgboost.git "$src"
    git -C "$src" submodule update --init --recursive
    mkdir -p "$src/build"
    (
        cd "$src/build"
        # The stock flags embed only SASS for sm_35..sm_61 (+ sm_70 with CUDA
        # 9), nothing the RTX 3060 (sm_86) or a Blackwell card (sm_120) can
        # run: add PTX for compute_61, which the driver JIT-compiles.
        # compute_61 and not compute_70, because the kernels use the pre-Volta
        # warp vote __ballot(), which nvcc says needs a pre-Volta virtual
        # architecture to keep working on sm_70 and later.
        cmake .. -DCMAKE_C_COMPILER="${tc}gcc" -DCMAKE_CXX_COMPILER="${tc}g++" \
            -DUSE_CUDA=ON -DCUDA_TOOLKIT_ROOT_DIR="$cuda" -DCUDA_HOST_COMPILER="${tc}g++" \
            -DGPU_COMPUTE_VER="" -DCUDA_NVCC_FLAGS="-gencode;arch=compute_61,code=compute_61"
        make
    )
    (cd "$src/python-package" && "$env/bin/python" setup.py install)
    warm_jit_cache 0.7
}

# ---------------------------------------------------------------- 0.80
# The PyPI wheel (built with CUDA 8.0, gpu_hist included, PTX up to compute_61)
# targets python <= 3.7.
build_0.80() {
    local env=$envs/xgboost-0.80
    rm -rf "$env"
    micromamba create -y -p "$env" -c conda-forge --override-channels \
        python=3.7 numpy=1.15 scipy=1.1 pip
    "$env/bin/pip" install xgboost==0.80
    warm_jit_cache 0.80
}

# ---------------------------------------------------------------- 3.4.1
build_3.4.1() {
    local env=$envs/xgboost-3.4.1
    rm -rf "$env"
    uv venv --python 3.12 "$env"
    uv pip install --python "$env/bin/python" --exclude-newer 2026-08-16 \
        xgboost==3.4.1 numpy
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(0.1 0.7 0.80 3.4.1)
for release in "${releases[@]}"; do
    echo "=== xgboost $release"
    "build_$release"
done
