#!/usr/bin/env bash
# Build the environments of the catboost releases, see ../../README.md.
#
# usage: setup.sh [release ...]     e.g. `setup.sh 0.1.1.3 0.6.1 1.2.10`
#
# One environment per release under envs/, all from the PyPI wheels. Old
# wheels exist only for Python 2.7 / 3.4-3.7, so those get a micromamba Python.
# Needs curl, dpkg-deb, uv and micromamba. 0.6.3-1.2.8 were replayed into a
# fresh envs/ on an RTX 5060 Ti box (driver 580). TL_NO_WARM=1 skips filling
# the cache of GPU code (see warm_jit_cache).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
envs=$here/envs
scratch=${TL_SCRATCH:-/tmp/catboost}
# keep uv from picking up the settings of the enclosing repo (exclude-newer...)
export UV_NO_CONFIG=1
mkdir -p "$envs" "$scratch"

# install a wheel of PyPI by exact file name, with the pip of the environment
# (pip would otherwise also consider e.g. the stray catboost-0.1.1.4 wheel
# uploaded under release 0.1.1.3)
install_wheel() {
    local env=$1 version=$2 file=$3 url
    url=$(curl -sSf "https://pypi.org/pypi/catboost/$version/json" | python3 -c "
import json, sys
print(next(u['url'] for u in json.load(sys.stdin)['urls'] if u['filename'] == '$file'))")
    curl -sSfL -o "$scratch/$file" "$url"
    "$env/bin/python" -m pip install --no-deps "$scratch/$file"
}

# first release with a Linux wheel, CPU only. Its cp35 Linux wheel is broken
# (built against a UCS4 Python 2-style ABI: undefined symbol
# PyUnicodeUCS4_Decode; a rebuild was uploaded the same day under the file
# name catboost-0.1.1.4-cp35), so use the cp27 one with Python 2.7
build_0.1.1.3() {
    local env=$envs/catboost-0.1.1.3
    rm -rf "$env"
    micromamba create -y -p "$env" --override-channels -c conda-forge \
        python=2.7 numpy six pip
    install_wheel "$env" 0.1.1.3 catboost-0.1.1.3-cp27-none-manylinux1_x86_64.whl
}

# first PyPI release after GPU training appeared (0.3). The wheel ships two
# extension modules: catboost/_catboost.so (CPU) and catboost/gpu/_catboost.so
# (CPU + CUDA, compute_30/50/61 PTX), which core.py imports first and which
# is linked dynamically against the CUDA 8.0 runtime, cuBLAS, cuRAND and
# cuSPARSE. Without those libraries the import fails and catboost silently
# falls back to the CPU-only module, so they are put into the environment from
# Anaconda's archived `free` channel (the only conda package of CUDA 8.0).
build_0.6.1() {
    local env=$envs/catboost-0.6.1
    rm -rf "$env"
    micromamba create -y -p "$env" --override-channels -c conda-forge \
        python=3.6 numpy six pip
    micromamba install -y -p "$env" --override-channels \
        -c https://repo.anaconda.com/pkgs/free cudatoolkit=8.0
    install_wheel "$env" 0.6.1 catboost-0.6.1-cp36-none-manylinux1_x86_64.whl
    warm_jit_cache 0.6.1
}

# The PyPI wheels up to 0.8.1.1 are built like 0.6.1 (GPU module linked
# against CUDA 8.0, which comes the same way); from 0.7 on the modules also
# link libpython3.6m.so, which the conda-forge Python has.
build_cuda8_wheel() {  # release
    local env=$envs/catboost-$1
    rm -rf "$env"
    micromamba create -y -p "$env" --override-channels -c conda-forge \
        python=3.6 numpy six pip
    micromamba install -y -p "$env" --override-channels \
        -c https://repo.anaconda.com/pkgs/free cudatoolkit=8.0
    install_wheel "$env" "$1" "catboost-$1-cp36-none-manylinux1_x86_64.whl"
    warm_jit_cache "$1"
}
build_0.6.3() { build_cuda8_wheel 0.6.3; }
build_0.7() { build_cuda8_wheel 0.7; }
build_0.7.2() { build_cuda8_wheel 0.7.2; }
build_0.8.1() { build_cuda8_wheel 0.8.1; }

# The same two modules as 0.6.1, the GPU one linked against the CUDA 9.1
# runtime, cuBLAS, cuRAND and cuSPARSE, which no conda channel has: they are
# unpacked from NVIDIA's Ubuntu 16.04 apt repository into the environment's
# lib/, which `run` puts on LD_LIBRARY_PATH. Python 3.6.
build_cuda91_wheel() {  # release, PyPI release, wheel file
    local env=$envs/catboost-$1 p lib
    local repo=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1604/x86_64
    rm -rf "$env" "$scratch/cuda-9.1"
    micromamba create -y -p "$env" --override-channels -c conda-forge \
        python=3.6 numpy six pandas scipy pip
    mkdir -p "$scratch/cuda-9.1"
    for p in cuda-cudart-9-1 cuda-cublas-9-1 cuda-curand-9-1 cuda-cusparse-9-1; do
        curl -sSfo "$scratch/${p}.deb" "$repo/${p}_9.1.85-1_amd64.deb"
        dpkg-deb -x "$scratch/${p}.deb" "$scratch/cuda-9.1"
    done
    for lib in libcudart libcublas libcurand libcusparse; do
        cp -a "$scratch"/cuda-9.1/usr/local/cuda-9.1/lib64/$lib.so.9.1* "$env/lib/"
    done
    install_wheel "$env" "$2" "$3"
    warm_jit_cache "$1"
}
# Release 0.9 has wheels under two file names: the first upload, 0.9, is
# broken (its cp35/36/37 wheels are one and the same file, whose GPU module was
# compiled for Python 3.4: on 3.7 it does not import, on 3.6 it warns and
# segfaults), and 3 hours later a rebuild was uploaded as 0.9.0, which calls
# itself 0.9.0, hence the name of the release here. It imports and trains on
# the CPU, but on a Blackwell card GPU training segfaults at once (in
# TGPUModelTrainer::TrainModel, before allocating GPU memory), whatever the
# parameters; 0.9.1.1, two days later, runs.
build_0.9.0() {
    build_cuda91_wheel 0.9.0 0.9 catboost-0.9.0-cp36-none-manylinux1_x86_64.whl
}
build_0.9.1.1() {
    build_cuda91_wheel 0.9.1.1 0.9.1.1 catboost-0.9.1.1-cp36-none-manylinux1_x86_64.whl
}

# From 0.10 on the wheels link CUDA statically (0.10.2 still into a separate
# catboost/gpu/_catboost.so, from 0.11 into the single module). Python 3.7
# (the latest Python with a wheel of
# every release up to 1.2: 0.9-0.15 do not import on 3.10, which removed
# collections.Iterable), from conda-forge, with the dependencies imported at
# start-up.
build_py37_wheel() {  # release
    local env=$envs/catboost-$1
    rm -rf "$env"
    micromamba create -y -p "$env" --override-channels -c conda-forge \
        python=3.7 numpy six pandas scipy pip
    install_wheel "$env" "$1" "catboost-$1-cp37-none-manylinux1_x86_64.whl"
    warm_jit_cache "$1"
}
build_0.10.2() { build_py37_wheel 0.10.2; }
build_0.12.1() { build_py37_wheel 0.12.1; }
build_0.15() { build_py37_wheel 0.15; }
build_0.20() { build_py37_wheel 0.20; }
build_0.24() { build_py37_wheel 0.24; }
build_0.26() { build_py37_wheel 0.26; }
build_1.0.0() { build_py37_wheel 1.0.0; }
build_1.1() { build_py37_wheel 1.1; }

# 1.2 on: wheels for current Pythons, installed like 1.2.10 (with the
# dependencies as of the day after the release)
build_uv_wheel() {  # release, date for --exclude-newer
    local env=$envs/catboost-$1
    rm -rf "$env"
    uv venv --python 3.11 "$env"
    uv pip install --python "$env/bin/python" --exclude-newer "$2" "catboost==$1"
    warm_jit_cache "$1"
}
build_1.2() { build_uv_wheel 1.2 2023-05-02; }
build_1.2.5() { build_uv_wheel 1.2.5 2024-04-19; }
build_1.2.8() { build_uv_wheel 1.2.8 2025-04-14; }

# latest release; CUDA is linked statically into the wheel. It has no code for
# Blackwell (sm_120): there the driver JIT-compiles its PTX (CUDA error 223
# with CUDA_DISABLE_PTX_JIT=1)
build_1.2.10() {
    local env=$envs/catboost-1.2.10
    rm -rf "$env"
    uv venv --python 3.12 "$env"
    uv pip install --python "$env/bin/python" catboost==1.2.10
    warm_jit_cache 1.2.10
}

# The GPU code of a release may need the driver to JIT-compile its PTX for the
# GPU of the machine (0.6.1 always, 1.2.10 on Blackwell), which then caches it
# in ~/.nv/ComputeCache. Fill that cache now, so that timed runs never pay for
# it. EAGER module loading compiles every kernel at start-up: 1.2.10 links a
# CUDA runtime with lazy loading, which compiles each kernel at its first use,
# so that the first runs of the harness would each pay a different amount
# (seen on an RTX 5060 Ti: 0.4 to 8 s at n = 1e4 until one EAGER run, 82 s,
# filled the cache). Nothing to do without a GPU.
#
# TL_NO_WARM=1 skips it (to build while another job times on the GPU: then
# fill the cache with the same command before timing). The cache size is the
# one the harness sets, so that this does not evict the code of others.
warm_jit_cache() {
    nvidia-smi -L > /dev/null 2>&1 || return 0
    [ "${TL_NO_WARM:-}" != 1 ] || return 0
    CUDA_CACHE_MAXSIZE=4294967296 CUDA_MODULE_LOADING=EAGER "$here/run" catboost "$1" gpu \
        --data "$here/../../data/n10000_p100" --work 2 --threads 1
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(0.1.1.3 0.6.1 1.2.10)
for release in "${releases[@]}"; do
    echo "=== catboost $release"
    "build_$release"
done
