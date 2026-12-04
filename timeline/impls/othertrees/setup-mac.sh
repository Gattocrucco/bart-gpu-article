#!/usr/bin/env bash
# macOS (arm64) counterpart of setup.sh, for the releases built on macOS.
# usage: setup-mac.sh [impl ...]   (default: pgbrt)
set -euxo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
mkdir -p envs
export UV_NO_CONFIG=1

build() {
    case "$1" in
    pgbrt)
        # as in setup.sh, with Homebrew's Open MPI 5.0.7, whose mpicxx is
        # Apple clang (-O3 -ftree-vectorize from the Makefile). macOS-specific
        # mpirun settings are in bench_pgbrt.py.
        env=envs/pgbrt-0.9
        rm -rf $env
        uv venv --python 3.13 $env
        uv pip install --python $env/bin/python numpy==2.3.5
        git clone https://github.com/wycg1984/pGBRT.git $env/src
        git -C $env/src checkout e0cb30f57582ea04ecd387fe582826d2d026d9f9
        patch -d $env/src -p1 < patches/pgbrt-0.9.patch
        mkdir -p $env/src/bin
        make -C $env/src/source gcc COMPILER=/opt/homebrew/bin/mpicxx
        cp $env/src/bin/pgbrt $env/bin/pgbrt
        sed -n 's/^Version \([0-9.]*\),.*/\1/p' $env/src/readme.txt > $env/VERSION
        test "$(cat $env/VERSION)" = 0.9
        ;;
    *)
        echo "no macOS recipe for $1" >&2
        return 1
        ;;
    esac
}

if [ $# -eq 0 ]; then set -- pgbrt; fi
for impl in "$@"; do build "$impl"; done
