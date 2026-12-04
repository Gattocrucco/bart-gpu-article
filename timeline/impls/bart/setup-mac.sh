#!/usr/bin/env bash
# macOS counterpart of setup.sh: build envs/<impl>-<version>/ on an Apple
# silicon Mac with Homebrew's R (/opt/homebrew/bin/R, 4.5.1 when this was
# written), which compiles C++ with Apple clang. One library per release,
# holding the release and its non-base dependencies (only Rcpp). CRAN's macOS
# binaries are built for CRAN's R framework, not Homebrew's R, so Rcpp is built
# from source, from the same dated Posit Package Manager snapshot of CRAN as the
# binaries on Linux. Nothing is installed outside envs/ and the scratch
# directory.
#
# usage: ./setup-mac.sh [impl-version ...]   (default: BART-2.9.10)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=${TL_SCRATCH:-/tmp/tl-mac/bart}
mkdir -p "$scratch/src" "$here/envs"
export MAKEFLAGS=-j4
export TL_CRAN=https://packagemanager.posit.co/cran/2026-12-01
R=${TL_R:-/opt/homebrew/bin/R}
Rscript=${TL_RSCRIPT:-/opt/homebrew/bin/Rscript}
# keep ~/.R/Makevars out of every build
export R_MAKEVARS_USER=/dev/null

fetch_cran() {  # fetch_cran <pkg> <version>: print the path of the CRAN source tarball
    local f=$scratch/src/$1_$2.tar.gz
    if [ ! -s "$f" ]; then
        curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/Archive/$1/$1_$2.tar.gz" ||
            curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/$1_$2.tar.gz"
    fi
    echo "$f"
}

deps() {  # deps <lib> <pkg>...: build CRAN packages and their dependencies into <lib>
    # R_LIBS_SITE: the user's site library must neither satisfy nor receive
    # any dependency
    R_LIBS_SITE="$1" "$Rscript" --vanilla -e '
        a <- commandArgs(TRUE)
        .libPaths(c(a[1], .Library))
        install.packages(a[-1], lib = a[1], repos = Sys.getenv("TL_CRAN"), type = "source")
        stopifnot(all(a[-1] %in% rownames(installed.packages(a[1]))))
    ' "$@"
}

build() {  # build <impl> <version> <source>: install into envs/<impl>-<version>
    local lib=$here/envs/$1-$2
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    deps "$lib.tmp" Rcpp
    R_LIBS_SITE="$lib.tmp" "$R" CMD INSTALL --no-docs --no-multiarch --library="$lib.tmp" "$3"
    mv "$lib.tmp" "$lib"
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(BART-2.9.10)
for r in "${releases[@]}"; do
    case $r in
        BART-2.9.10) build BART 2.9.10 "$(fetch_cran BART 2.9.10)" ;;
        *) echo "release $r: not set up for macOS" >&2; exit 1 ;;
    esac
done
