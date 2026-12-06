#!/usr/bin/env bash
# Build the R libraries envs/BayesTree-<version>/ on the benchmark box (Ubuntu
# 24.04, gcc 13, R 4.6.2 from CRAN in /usr/bin). One library per release. Both
# stage 1 releases build unpatched with the current R; the only dependency,
# nnet (0.3-x), is a recommended package of the R installation.
#
# usage: ./setup.sh [version ...]   (default: every stage 1 release)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cache=${TL_CACHE:-/tmp/bayestree/src}
mkdir -p "$cache" "$here/envs"
export MAKEFLAGS=-j2

fetch() {  # fetch <pkg> <version>: print the path of the CRAN source tarball
    local f=$cache/$1_$2.tar.gz
    if [ ! -s "$f" ]; then
        curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/Archive/$1/$1_$2.tar.gz" ||
            curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/$1_$2.tar.gz"
    fi
    echo "$f"
}

build() {  # build <version>: install BayesTree <version> into envs/BayesTree-<version>
    local version=$1 lib=$here/envs/BayesTree-$1
    local tarball
    tarball=$(fetch BayesTree "$version")
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    /usr/bin/R CMD INSTALL --no-docs --no-multiarch --library="$lib.tmp" "$tarball"
    mv "$lib.tmp" "$lib"
}

versions=("$@")
[ ${#versions[@]} -gt 0 ] || versions=(0.1-0 0.3-1.5)
for v in "${versions[@]}"; do build "$v"; done
