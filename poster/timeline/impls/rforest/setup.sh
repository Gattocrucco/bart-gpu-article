#!/usr/bin/env bash
# Build the environments envs/<impl>-<version>/ on the benchmark box (Ubuntu
# 24.04, gcc/gfortran 13, R 4.6.2 from CRAN in /usr/bin).
#
# - breiman-fortran-RFR-2002: just the pristine RFR.f (checked against its
#   sha256); bench_rfr.R generates the parametrized source and compiles it with
#   gfortran at every run.
# - randomForest-<version>, ranger-<version>: an R library holding that release
#   and the non-base packages it needs. randomForest 3.3-2 (2002) gets a
#   NAMESPACE file, required since R 3.0 (patches/), the code is untouched.
#
# usage: ./setup.sh [impl-version ...]   (default: every stage 1 release)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cache=${TL_CACHE:-/tmp/rforest/src}
mkdir -p "$cache" "$here/envs"
export MAKEFLAGS=-j2
CRAN=https://cloud.r-project.org
RFR_URL=https://www.stat.berkeley.edu/~breiman/RandomForests/reg_examples/RFR.f
RFR_SHA256=11171ffa987473b6f9435cd51b4298f9b361ed9564ee2d25218439db7e75d6da

fetch() {  # fetch <pkg> <version>: print the path of the CRAN source tarball
    local f=$cache/$1_$2.tar.gz
    if [ ! -s "$f" ]; then
        curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/Archive/$1/$1_$2.tar.gz" ||
            curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/$1_$2.tar.gz"
    fi
    echo "$f"
}

build_rfr() {
    local env=$here/envs/breiman-fortran-RFR-2002
    mkdir -p "$env"
    curl -fsSL -o "$env/RFR.f.tmp" "$RFR_URL"
    echo "$RFR_SHA256  $env/RFR.f.tmp" | sha256sum -c -
    mv "$env/RFR.f.tmp" "$env/RFR.f"
}

build_r() {  # build_r <pkg> <version> [dependency ...]: install into envs/<pkg>-<version>
    local pkg=$1 version=$2 lib=$here/envs/$1-$2
    shift 2
    local tarball work
    tarball=$(fetch "$pkg" "$version")
    work=$(mktemp -d "/tmp/rforest/build-$pkg-$version.XXXX")
    tar xzf "$tarball" -C "$work"
    if [ -f "$here/patches/$pkg-$version.patch" ]; then
        patch -d "$work" -p1 < "$here/patches/$pkg-$version.patch"
    fi
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    if [ $# -gt 0 ]; then
        # current releases from CRAN: only needed by current releases
        local deps
        deps=$(printf "'%s'," "$@")
        /usr/bin/Rscript --vanilla -e \
            "install.packages(c(${deps%,}), lib = '$lib.tmp', repos = '$CRAN')"
    fi
    R_LIBS="$lib.tmp" /usr/bin/R CMD INSTALL --no-docs --no-multiarch \
        --library="$lib.tmp" "$work/$pkg"
    mv "$lib.tmp" "$lib"
    rm -rf "$work"
}

build() {
    case $1 in
        breiman-fortran-RFR-2002) build_rfr ;;
        ranger-*) build_r ranger "${1#ranger-}" Rcpp RcppEigen ;;
        randomForest-*) build_r randomForest "${1#randomForest-}" ;;
        *) echo "unknown release $1" >&2; return 1 ;;
    esac
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] ||
    releases=(breiman-fortran-RFR-2002 randomForest-3.3-2 randomForest-4.7-1.2 ranger-0.18.0)
for r in "${releases[@]}"; do build "$r"; done
