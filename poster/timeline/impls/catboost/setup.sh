#!/usr/bin/env bash
# Build the environments of the catboost releases, see ../../README.md.
#
# usage: setup.sh [release ...]     e.g. `setup.sh 0.1.1.3 0.6.1 1.2.10`
#
# One environment per release under envs/, all from the PyPI wheels. Old
# wheels exist only for Python 2.7 / 3.4-3.6, so those get a micromamba Python.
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
warm_jit_cache() {
    nvidia-smi -L > /dev/null 2>&1 || return 0
    CUDA_MODULE_LOADING=EAGER "$here/run" catboost "$1" gpu \
        --data "$here/../../data/n10000_p100" --work 2 --threads 1
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(0.1.1.3 0.6.1 1.2.10)
for release in "${releases[@]}"; do
    echo "=== catboost $release"
    "build_$release"
done
