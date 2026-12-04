#!/usr/bin/env bash
# Build the R libraries envs/<impl>-<version>/ on the benchmark box (Ubuntu
# 24.04, gcc 13, R 4.6.2 from CRAN in /usr/bin). One library per release,
# holding the release and its non-base dependencies (only Rcpp; nlme, nnet and
# survival are recommended packages of the R installation). Dependencies come
# as binaries from a dated Posit Package Manager snapshot of CRAN.
#
# usage: ./setup.sh [impl-version ...]   (default: every stage 1 release)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=${TL_SCRATCH:-/tmp/bart}
mkdir -p "$scratch/src" "$here/envs"
export MAKEFLAGS=-j2
export TL_CRAN=https://packagemanager.posit.co/cran/__linux__/noble/2026-12-01

fetch_cran() {  # fetch_cran <pkg> <version>: print the path of the CRAN source tarball
    local f=$scratch/src/$1_$2.tar.gz
    if [ ! -s "$f" ]; then
        curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/Archive/$1/$1_$2.tar.gz" ||
            curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/$1_$2.tar.gz"
    fi
    echo "$f"
}

unpack_cran() {  # unpack_cran <pkg> <version>: print the path of the unpacked, patched source
    local tarball dir=$scratch/build-$1-$2
    tarball=$(fetch_cran "$1" "$2")
    rm -rf "$dir"
    mkdir -p "$dir"
    tar xzf "$tarball" -C "$dir"
    case $1-$2 in
        # configure asks `R CMD config` for CXX1X, which R 4.6 no longer knows,
        # and C++11 is no longer available: build as C++17 instead. Build glue
        # only, the sources are untouched.
        BART-1.0) patch -d "$dir/$1" -p1 < "$here/patches/BART-1.0-cxx17.patch" >&2 ;;
    esac
    echo "$dir/$1"
}

fetch_bnptools() {  # fetch_bnptools <commit>: print the path of the BART3 source dir
    local f=$scratch/src/bnptools-$1.tar.gz dir=$scratch/bnptools-$1
    [ -s "$f" ] || curl -fsSL -o "$f" "https://github.com/rsparapa/bnptools/archive/$1.tar.gz"
    rm -rf "$dir"
    mkdir -p "$dir"
    tar xzf "$f" -C "$dir" --strip-components=1
    # init.c registers a routine csbart that no source file defines at this
    # commit, so the shared object fails to load: drop the registration (the
    # table is not even used, it is named R_init_BART instead of R_init_BART3)
    patch -d "$dir/BART3" -p1 < "$here/patches/BART3-5.8-csbart.patch" >&2
    echo "$dir/BART3"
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

build() {  # build <impl> <version> <source>: install into envs/<impl>-<version>
    local lib=$here/envs/$1-$2
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    deps "$lib.tmp" Rcpp
    R_LIBS="$lib.tmp" /usr/bin/R CMD INSTALL --no-docs --no-multiarch --library="$lib.tmp" "$3"
    mv "$lib.tmp" "$lib"
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(BART-1.0 BART-2.9.10 BART3-5.8)
for r in "${releases[@]}"; do
    case $r in
        BART-*) build BART "${r#BART-}" "$(unpack_cran BART "${r#BART-}")" ;;
        # BART3 is not on CRAN: the version is the one in BART3/DESCRIPTION
        # at that commit of github.com/rsparapa/bnptools
        BART3-5.8) build BART3 5.8 "$(fetch_bnptools 305da3f)" ;;
        *) echo "unknown release $r" >&2; exit 1 ;;
    esac
done
