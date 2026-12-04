#!/usr/bin/env bash
# Build the environments of the othertrees family, see ../../README.md.
# One environment per release, envs/<impl>-<version>.
# usage: setup.sh [impl ...]   (default: ydf h2o thundergbm pgbrt)
set -euxo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
mkdir -p envs
data="$here/../../data/n10000_p100"

build() {
    case "$1" in
    ydf)
        uv venv --python 3.13 envs/ydf-0.17.0
        uv pip install --python envs/ydf-0.17.0/bin/python \
            --exclude-newer 2026-11-03 ydf==0.17.0
        ;;
    h2o)
        # 3.48.0.1 (2026-11-27) refuses to start without a commercial license
        # key ("H2O LICENSE ERROR"); 3.46.0.12 is the latest release that runs
        # as open source. It is sdist-only on PyPI, with the jar inside.
        # pyarrow is for moving the data into the JVM through a Parquet file.
        uv venv --python 3.13 envs/h2o-3.46.0.12
        uv pip install --python envs/h2o-3.46.0.12/bin/python \
            --exclude-newer 2026-08-13 h2o==3.46.0.12 numpy pyarrow
        ;;
    thundergbm)
        # the wheel (py3-none-any) bundles libthundergbm.so built for CUDA 11:
        # it links libcusparse.so.11, taken from the nvidia-cusparse-cu11 wheel
        # (see `run`), and carries sm_52 cubins plus PTX, which the driver
        # JIT-compiles for the RTX 3060 (sm_86) on first use
        uv venv --python 3.10 envs/thundergbm-0.3.17
        uv pip install --python envs/thundergbm-0.3.17/bin/python \
            --exclude-newer 2022-09-14 thundergbm==0.3.17 nvidia-cusparse-cu11
        # fill the JIT cache (envs/thundergbm-0.3.17/cuda-cache, see `run`),
        # which takes ~10 s, so that timed runs do not pay for it
        for config in gpu_hist gpu_exact; do
            ./run thundergbm 0.3.17 $config --data "$data" --work 2 --threads 1
        done
        ;;
    pgbrt)
        # August 2011 C++/MPI code, from a GitHub mirror (single commit).
        # Two patches, neither touches the algorithm: the timer uses
        # MPI_Wtime instead of time() (1 s resolution), and the tree printer
        # no longer prints nodes split on feature 0 as leaves.
        env=envs/pgbrt-0.9
        uv venv --python 3.13 $env
        uv pip install --python $env/bin/python numpy==2.3.5
        git clone https://github.com/wycg1984/pGBRT.git $env/src
        git -C $env/src checkout e0cb30f57582ea04ecd387fe582826d2d026d9f9
        patch -d $env/src -p1 < patches/pgbrt-0.9.patch
        make -C $env/src/source gcc  # mpicxx -O3 -ftree-vectorize, Open MPI 4.1.6
        cp $env/src/bin/pgbrt $env/bin/pgbrt
        # the binary has no version string: record the one in the readme
        sed -n 's/^Version \([0-9.]*\),.*/\1/p' $env/src/readme.txt > $env/VERSION
        test "$(cat $env/VERSION)" = 0.9
        ;;
    *)
        echo "no recipe for $1" >&2
        return 1
        ;;
    esac
}

if [ $# -eq 0 ]; then set -- ydf h2o thundergbm pgbrt; fi
for impl in "$@"; do build "$impl"; done
