#!/usr/bin/env bash
# macOS counterpart of setup.sh: build the environments of the otherbart family
# under envs/ on an Apple silicon Mac, see ../../README.md. Nothing is installed
# outside envs/ and the scratch directory. One section per implementation, as
# in setup.sh; the releases built on macOS are those with "mac": {"status":
# "ok"} in releases.json.
#
# usage: ./setup-mac.sh [impl ...]   (default: every section)
set -euxo pipefail
cd "$(dirname "$0")"
export MAKEFLAGS=-j4
mkdir -p envs
want() { [ $# -eq 0 ] || [[ " $* " == *" $impl "* ]]; }
args=("$@")

# --- flexBART 2.0.6, CRAN -----------------------------------------------------
# Homebrew's R (/opt/homebrew/bin/R, 4.5.1 when this was written: Apple clang
# for C/C++, Homebrew gfortran). CRAN's macOS binaries are built for CRAN's R
# framework, not Homebrew's R, so flexBART and its dependencies (Rcpp,
# RcppArmadillo, RcppEigen, glmnet, ...) are built from source, from a dated
# Posit Package Manager snapshot of CRAN in which 2.0.6 is the current release.
# R_LIBS_SITE: the user's site library must neither satisfy nor receive any
# dependency; R_MAKEVARS_USER keeps ~/.R/Makevars out of the build.
impl=flexBART
if want "${args[@]+"${args[@]}"}"; then
    env=envs/flexBART-2.0.6
    rm -rf $env
    mkdir -p $env
    R_LIBS_SITE="$PWD/$env" R_MAKEVARS_USER=/dev/null /opt/homebrew/bin/Rscript --vanilla -e "
        .libPaths(c('$PWD/$env', .Library))
        install.packages('flexBART', lib = '$PWD/$env', type = 'source', Ncpus = 2,
                         repos = 'https://packagemanager.posit.co/cran/2026-12-01')
        stopifnot(packageVersion('flexBART', lib.loc = '$PWD/$env') == '2.0.6')"
fi

# --- mpibart (Pratola et al. 2013), C++/MPI ----------------------------------
# As in setup.sh, with Homebrew's Open MPI 5.0.7 (mpic++ is Apple clang; rng.C
# goes through the Makefile's g++, which is Apple clang too), the Makefile's
# own flags (-Wall -g -O2), no patches. The archive is the same file (sha256
# checked, the value is read from setup.sh as `run` does); if the download
# fails, vendor/ has a copy. macOS-specific mpirun settings are in
# bench_mpibart.py.
impl=mpibart
if want "${args[@]+"${args[@]}"}"; then
    MPIBART_URL=$(sed -n 's/^MPIBART_URL=//p' setup.sh)
    MPIBART_SHA256=$(sed -n 's/^MPIBART_SHA256=//p' setup.sh)
    env=envs/mpibart-2013
    rm -rf $env
    mkdir -p $env/dl $env/src
    curl -fsSL -m 120 -o $env/dl/mpibart.zip "$MPIBART_URL" ||
        cp vendor/mpibart.zip $env/dl/mpibart.zip
    echo "$MPIBART_SHA256  $env/dl/mpibart.zip" | shasum -a 256 -c
    (cd $env/src && unzip -q -o ../dl/mpibart.zip -x '__MACOSX/*' &&
        make mpibart mpipred MPICC=/opt/homebrew/bin/mpic++)
    echo "$MPIBART_SHA256" > $env/archive.sha256
    UV_NO_CONFIG=1 uv venv --python 3.13 $env/py
    UV_NO_CONFIG=1 uv pip install --python $env/py/bin/python --exclude-newer 2026-12-01 numpy
fi
