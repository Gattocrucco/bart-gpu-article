#!/usr/bin/env bash
# Build the environments of the otherbart family under envs/, see ../../README.md.
# Run from this directory on the benchmark machine. Needs: Open MPI (mpirun,
# mpic++, libopenmpi-dev), build-essential, uv, R with r-base-dev, git, curl.
set -euxo pipefail
cd "$(dirname "$0")"
export MAKEFLAGS=-j2
mkdir -p envs

MPIBART_URL=https://www.matthewpratola.com/wp-content/uploads/2019/12/mpibart.zip
MPIBART_SHA256=8dcc7816170f241d7bcac85e51a0e8a4d7b2edbfc74a5a30a3673655d1347fa4

# --- mpibart (Pratola et al. 2013), C++/MPI ----------------------------------
# The link on https://matthewpratola.com/mpibart points to the URL without
# `www.`, which timed out on 2026-12-03; the `www.` host served the file.
env=envs/mpibart-2013
mkdir -p $env/dl $env/src
[ -f $env/dl/mpibart.zip ] || curl -fsSL -o $env/dl/mpibart.zip "$MPIBART_URL"
echo "$MPIBART_SHA256  $env/dl/mpibart.zip" | sha256sum -c
(cd $env/src && unzip -q -o ../dl/mpibart.zip -x '__MACOSX/*' && make mpibart mpipred)
echo "$MPIBART_SHA256" > $env/archive.sha256
# python with numpy for the driver (writes the input files)
uv venv --python 3.13 $env/py
uv pip install --python $env/py/bin/python --exclude-newer 2026-12-01 numpy

# --- OpenBT 1.2.0, C++/MPI command-line programs -------------------------------
# Release build as tools/build_openbt_clt.sh does it, with the Eigen version
# pinned by the tag's wrap file rather than whatever the system has.
env=envs/OpenBT-1.2.0
uv venv --python 3.13 $env/tools
uv pip install --python $env/tools/bin/python --exclude-newer 2026-08-04 meson ninja numpy
mkdir -p $env/src
[ -d $env/src/OpenBT ] || git clone -q https://github.com/bandframework/OpenBT.git $env/src/OpenBT
git -C $env/src/OpenBT checkout -q v1.2.0
(
    cd $env/src/OpenBT
    export PATH=$PWD/../../tools/bin:$PATH
    rm -rf builddir
    meson setup --buildtype=release builddir -Dprefix="$(cd ../.. && pwd)" \
        -Duse_mpi=true -Dverbose=false -Dpypkg=false --force-fallback-for=eigen3
    meson compile -j 2 -C builddir
    meson install --quiet -C builddir
)

# --- flexBART 2.0.6, CRAN -----------------------------------------------------
# 2.0.6 was the current CRAN release when this was built (2026-12-03).
env=envs/flexBART-2.0.6
mkdir -p $env
/usr/bin/Rscript --vanilla -e "
    install.packages('flexBART', lib = '$env', repos = 'https://cloud.r-project.org', Ncpus = 2)
    stopifnot(packageVersion('flexBART', lib.loc = '$env') == '2.0.6')"

# --- pymc-bart 0.13.1, PyPI -----------------------------------------------------
env=envs/pymc-bart-0.13.1
uv venv --python 3.13 $env
uv pip install --python $env/bin/python --exclude-newer 2026-08-17 pymc-bart==0.13.1
