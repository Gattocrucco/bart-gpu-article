#!/usr/bin/env bash
# Build the environments of the scikit-learn family, see ../../README.md.
# One environment per scikit-learn release, envs/sklearn-<version>, shared by
# the sklearn-gbr, sklearn-hgb and sklearn-rf implementations.
# usage: setup.sh [version ...]   (default: all the stage 1 releases)
set -euxo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
mkdir -p envs
# a private micromamba root, not shared with the other families
export MAMBA_ROOT_PREFIX="$here/envs/.mamba"

build() {
    case "$1" in
    0.11)
        # 2012: Python 2.7. The archived Anaconda "free" channel still has the
        # period conda build of scikit-learn 0.11 itself (np17py27_ce0); the
        # solver picks Python 2.7.13, numpy 1.7.1 (ATLAS), scipy 0.13.2. The
        # error "Unknown option: -q" printed while it precompiles .pyc files
        # is harmless.
        micromamba create -y -p envs/sklearn-0.11 --override-channels \
            -c https://repo.anaconda.com/pkgs/free \
            python=2.7.13 numpy=1.7.1 scipy=0.13.2 "scikit-learn=0.11=np17py27_ce0"
        ;;
    1.9.0)
        uv venv --python 3.13 envs/sklearn-1.9.0
        uv pip install --python envs/sklearn-1.9.0/bin/python \
            --exclude-newer 2026-06-03 scikit-learn==1.9.0
        ;;
    *)
        echo "no recipe for scikit-learn $1" >&2
        return 1
        ;;
    esac
    envs/sklearn-"$1"/bin/python -c "import sklearn; print(sklearn.__version__)"
}

if [ $# -eq 0 ]; then set -- 0.11 1.9.0; fi
for version in "$@"; do build "$version"; done
