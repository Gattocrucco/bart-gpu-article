#!/usr/bin/env bash
# macOS counterpart of setup.sh: build envs/<impl>-<version>/ on an Apple
# silicon Mac with Homebrew's R (/opt/homebrew/bin/R, 4.5.1 when this was
# written), which compiles C with Apple clang and Fortran with Homebrew's
# gfortran (GCC 15). Nothing is installed outside envs/ and the scratch
# directory.
#
# - breiman-fortran-RFR-2002: the pristine RFR.f, as on Linux; bench_rfr.R
#   compiles it at every run with the gfortran on PATH, or $TL_GFORTRAN
#   (run points it at Homebrew's on macOS).
# - randomForest-3.3-2: CRAN source + the same NAMESPACE patch as on Linux.
#
# usage: ./setup-mac.sh [impl-version ...]   (default: the two above)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=${TL_SCRATCH:-/tmp/tl-mac/rforest}
mkdir -p "$scratch/src" "$here/envs"
export MAKEFLAGS=-j4
R=${TL_R:-/opt/homebrew/bin/R}
RFR_URL=https://www.stat.berkeley.edu/~breiman/RandomForests/reg_examples/RFR.f
RFR_SHA256=11171ffa987473b6f9435cd51b4298f9b361ed9564ee2d25218439db7e75d6da

fetch() {  # fetch <pkg> <version>: print the path of the CRAN source tarball
    local f=$scratch/src/$1_$2.tar.gz
    if [ ! -s "$f" ]; then
        curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/Archive/$1/$1_$2.tar.gz" ||
            curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/$1_$2.tar.gz"
    fi
    echo "$f"
}

build_rfr() {
    local env=$here/envs/breiman-fortran-RFR-2002
    mkdir -p "$env"
    # the Berkeley host did not resolve from the Mac on 2026-12-03: fall back
    # to the Wayback Machine's copy (the checksum below decides either way)
    curl -fsSL -o "$env/RFR.f.tmp" "$RFR_URL" ||
        curl -fsSL -o "$env/RFR.f.tmp" "https://web.archive.org/web/2024id_/$RFR_URL"
    echo "$RFR_SHA256  $env/RFR.f.tmp" | shasum -a 256 -c -
    mv "$env/RFR.f.tmp" "$env/RFR.f"
}

build_r() {  # build_r <pkg> <version>: install into envs/<pkg>-<version>
    local pkg=$1 version=$2 lib=$here/envs/$1-$2
    local tarball work
    tarball=$(fetch "$pkg" "$version")
    work=$(mktemp -d "$scratch/build-$pkg-$version.XXXX")
    tar xzf "$tarball" -C "$work"
    if [ -f "$here/patches/$pkg-$version.patch" ]; then
        patch -d "$work" -p1 < "$here/patches/$pkg-$version.patch"
    fi
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    # R_MAKEVARS_USER keeps ~/.R/Makevars out of the build
    R_MAKEVARS_USER=/dev/null R_LIBS_SITE="$lib.tmp" "$R" CMD INSTALL --no-docs \
        --no-multiarch --library="$lib.tmp" "$work/$pkg"
    mv "$lib.tmp" "$lib"
    rm -rf "$work"
}

build() {
    case $1 in
        breiman-fortran-RFR-2002) build_rfr ;;
        randomForest-*) build_r randomForest "${1#randomForest-}" ;;
        *) echo "unknown release $1" >&2; return 1 ;;
    esac
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(breiman-fortran-RFR-2002 randomForest-3.3-2)
for r in "${releases[@]}"; do build "$r"; done
