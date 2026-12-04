#!/usr/bin/env bash
# Build the R libraries envs/bartMachine-<version>/ on the benchmark box
# (Ubuntu 24.04, R 4.6.2 from CRAN in /usr/bin, OpenJDK 21 as default-jdk).
# One library per release, holding the release and its non-base dependencies,
# which come as binaries from a dated Posit Package Manager snapshot of CRAN
# (the dependencies are not timed: rJava, the data-frame helpers of the R side).
# bartMachine itself is pure R plus prebuilt jars, installed from the CRAN
# source tarball.
#
# usage: ./setup.sh [version ...]   (default: every stage 1 release)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=${TL_SCRATCH:-/tmp/bartmachine}
mkdir -p "$scratch/src" "$here/envs"
export MAKEFLAGS=-j2
export TL_CRAN=https://packagemanager.posit.co/cran/__linux__/noble/2026-12-01

fetch() {  # fetch <pkg> <version>: print the path of the CRAN source tarball
    local f=$scratch/src/$1_$2.tar.gz
    if [ ! -s "$f" ]; then
        curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/Archive/$1/$1_$2.tar.gz" ||
            curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/$1_$2.tar.gz"
    fi
    echo "$f"
}

deps() {  # deps <lib> <pkg>...: install CRAN packages and their dependencies into <lib>
    /usr/bin/Rscript --vanilla -e '
        a <- commandArgs(TRUE)
        .libPaths(c(a[1], .Library))
        # P3M serves Linux binaries only to a user agent that names the R version
        options(HTTPUserAgent = sprintf("R/%s R (%s)", getRversion(), paste(
            getRversion(), R.version$platform, R.version$arch, R.version$os)))
        install.packages(a[-1], lib = a[1], repos = Sys.getenv("TL_CRAN"))
        stopifnot(all(a[-1] %in% rownames(installed.packages(a[1]))))
    ' "$@"
}

build() {  # build <version>: install bartMachine <version> into envs/bartMachine-<version>
    local version=$1 lib=$here/envs/bartMachine-$1
    local tarball
    tarball=$(fetch bartMachine "$version")
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    case $version in
        # DESCRIPTION 1.0: Depends rJava (>= 0.8-4), car, randomForest, missForest
        1.0) deps "$lib.tmp" rJava car randomForest missForest ;;
        # DESCRIPTION 1.4.2: Imports bartMachineJARs (>= 1.2.2), rJava,
        # randomForest, missForest, ggplot2, checkmate, matrixStats
        1.4.2) deps "$lib.tmp" bartMachineJARs rJava randomForest missForest ggplot2 \
            checkmate matrixStats ;;
        *) echo "unknown release $version" >&2; exit 1 ;;
    esac
    R_LIBS="$lib.tmp" /usr/bin/R CMD INSTALL --no-docs --no-multiarch --library="$lib.tmp" "$tarball"
    mv "$lib.tmp" "$lib"
}

versions=("$@")
[ ${#versions[@]} -gt 0 ] || versions=(1.0 1.4.2)
for v in "${versions[@]}"; do build "$v"; done
