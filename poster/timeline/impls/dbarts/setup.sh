#!/usr/bin/env bash
# Build the R libraries envs/dbarts-<version>/ on the benchmark box (Ubuntu
# 24.04, gcc 13, R 4.6.2 from CRAN in /usr/bin). One library per release,
# holding only that release: dbarts needs nothing beyond base R.
#
# usage: ./setup.sh [version ...]   (default: every stage 1 release)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=${TL_SCRATCH:-/tmp/dbarts}
mkdir -p "$scratch/src" "$here/envs"
export MAKEFLAGS=-j2

fetch() {  # fetch <pkg> <version>: print the path of the CRAN source tarball
    local f=$scratch/src/$1_$2.tar.gz
    if [ ! -s "$f" ]; then
        curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/Archive/$1/$1_$2.tar.gz" ||
            curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/$1_$2.tar.gz"
    fi
    echo "$f"
}

build() {  # build <version>: install dbarts <version> into envs/dbarts-<version>
    local version=$1 lib=$here/envs/dbarts-$1
    local tarball pkgdir makevars=/dev/null
    tarball=$(fetch dbarts "$version")
    pkgdir=$scratch/build-$version
    rm -rf "$lib" "$lib.tmp" "$pkgdir"
    mkdir -p "$lib.tmp" "$pkgdir"
    tar xzf "$tarball" -C "$pkgdir"
    case $version in
        0.8-*)
            # build flags for R 4.6 (see the file), and R >= 4.3 errors on
            # `&&` with a vector operand in two validity checks: take the
            # first element as older R did. The sampler is untouched.
            makevars=$here/patches/Makevars-legacy
            patch -d "$pkgdir/dbarts" -p1 < "$here/patches/dbarts-0.8-3-length1-logic.patch"
            ;;
    esac
    R_MAKEVARS_USER=$makevars /usr/bin/R CMD INSTALL --no-docs --no-multiarch \
        --library="$lib.tmp" "$pkgdir/dbarts"
    mv "$lib.tmp" "$lib"
}

versions=("$@")
[ ${#versions[@]} -gt 0 ] || versions=(0.8-3 0.9-34)
for v in "${versions[@]}"; do build "$v"; done
