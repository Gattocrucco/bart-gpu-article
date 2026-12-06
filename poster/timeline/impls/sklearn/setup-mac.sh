#!/usr/bin/env bash
# macOS (arm64) counterpart of setup.sh, for the releases built on macOS.
# One environment per scikit-learn release, envs/sklearn-<version>; only the
# sklearn-hgb and sklearn-rf implementations of 1.9.0 are marked as built on
# macOS.
# usage: setup-mac.sh [version ...]   (default: 1.9.0)
set -euxo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
mkdir -p envs
export UV_NO_CONFIG=1

build() {
    case "$1" in
    1.9.0)
        # PyPI wheel (macosx arm64), as on Linux; it bundles its own libomp
        rm -rf envs/sklearn-1.9.0
        uv venv --python 3.13 envs/sklearn-1.9.0
        uv pip install --python envs/sklearn-1.9.0/bin/python \
            --exclude-newer 2026-06-03 scikit-learn==1.9.0
        ;;
    *)
        echo "no macOS recipe for scikit-learn $1" >&2
        return 1
        ;;
    esac
    envs/sklearn-"$1"/bin/python -c "import sklearn; print(sklearn.__version__)"
}

if [ $# -eq 0 ]; then set -- 1.9.0; fi
for version in "$@"; do build "$version"; done
