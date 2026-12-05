#!/usr/bin/env bash
# macOS (arm64) counterpart of setup.sh, for the releases built on macOS.
# usage: setup-mac.sh [impl ...]   (default: pgbrt, h2o and the old h2o below
# that run)
# impl is pgbrt, h2o (the latest release) or h2o-<version> (an old one)
set -euxo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
mkdir -p envs
export UV_NO_CONFIG=1
scratch=${TL_SCRATCH:-/tmp/tl-mac/othertrees}
export CONDA_PKGS_DIRS=$scratch/pkgs  # keep micromamba's cache off the user's
mkdir -p "$scratch"

# The old H2O releases (driver bench_h2o_rest.py): the h2o.jar of the release
# zip from H2O's download bucket, next to a JDK 8 (conda-forge's Zulu build,
# native arm64; these releases predate Java 9) and a Python with numpy for the
# driver, in a micromamba env.
old_h2o() {  # old_h2o <version> <directory of the release in the bucket>
    local env=envs/h2o-$1 zip=$scratch/h2o-$1.zip
    rm -rf "$env"
    micromamba create -y -p "$here/$env" --override-channels -c conda-forge \
        python=3.12 numpy openjdk=8
    [ -s "$zip" ] || curl -fsSL -o "$zip" "https://h2o-release.s3.amazonaws.com/h2o/$2/h2o-$1.zip"
    unzip -p "$zip" "h2o-$1/h2o.jar" > "$env/h2o.jar"
}

build() {
    case "$1" in
    h2o)
        # as in setup.sh. Java: the system's JDK (25 on this Mac), which
        # h2o-py finds on its own
        rm -rf envs/h2o-3.46.0.12
        uv venv --python 3.13 envs/h2o-3.46.0.12
        uv pip install --python envs/h2o-3.46.0.12/bin/python \
            --exclude-newer 2026-08-13 h2o==3.46.0.12 numpy pyarrow
        ;;
    h2o-2.0.1.2) old_h2o 2.0.1.2 rel-ito/2 ;;
    h2o-2.2.0.1) old_h2o 2.2.0.1 rel-jacobi/1 ;;
    # its JVM does not start on Java 8 (see releases.json)
    h2o-2.4.2.1) old_h2o 2.4.2.1 rel-kepler/1 ;;
    h2o-2.6.0.12) old_h2o 2.6.0.12 rel-lagrange/12 ;;
    h2o-2.8.6.2) old_h2o 2.8.6.2 rel-nunes/2 ;;
    h2o-3.0.0.7) old_h2o 3.0.0.7 rel-shannon/7 ;;
    h2o-3.4.0.1) old_h2o 3.4.0.1 rel-slotnick/1 ;;
    h2o-3.6.0.2) old_h2o 3.6.0.2 rel-tibshirani/2 ;;
    h2o-3.6.0.9) old_h2o 3.6.0.9 rel-tibshirani/9 ;;
    h2o-3.8.0.1) old_h2o 3.8.0.1 rel-tukey/1 ;;
    h2o-3.8.1.1) old_h2o 3.8.1.1 rel-turan/1 ;;
    h2o-3.8.1.4) old_h2o 3.8.1.4 rel-turan/4 ;;
    h2o-3.8.2.1) old_h2o 3.8.2.1 rel-turchin/1 ;;
    h2o-3.8.2.5) old_h2o 3.8.2.5 rel-turchin/5 ;;
    h2o-3.10.0.10) old_h2o 3.10.0.10 rel-turing/10 ;;
    h2o-3.10.1.2) old_h2o 3.10.1.2 rel-turnbull/2 ;;
    h2o-3.10.4.5) old_h2o 3.10.4.5 rel-ueno/5 ;;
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

if [ $# -eq 0 ]; then
    set -- pgbrt h2o
    for version in 2.0.1.2 2.2.0.1 2.6.0.12 2.8.6.2 3.0.0.7 3.4.0.1 3.6.0.2 3.6.0.9 \
        3.8.0.1 3.8.1.1 3.8.1.4 3.8.2.1 3.8.2.5 3.10.0.10 3.10.1.2 3.10.4.5; do
        set -- "$@" "h2o-$version"
    done
fi
for impl in "$@"; do build "$impl"; done
