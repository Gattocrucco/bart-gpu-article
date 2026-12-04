#!/usr/bin/env bash
# macOS (arm64) counterpart of setup.sh, cpu config only, for the releases
# built on macOS.
#
# usage: setup-mac.sh [release ...]     default: 1.2.10
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
envs=$here/envs
export UV_NO_CONFIG=1
mkdir -p "$envs"

# PyPI wheel (macosx universal2), as on Linux; catboost has its own thread
# pool, no OpenMP runtime needed
build_1.2.10() {
    local env=$envs/catboost-1.2.10
    rm -rf "$env"
    uv venv --python 3.12 "$env"
    uv pip install --python "$env/bin/python" catboost==1.2.10
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(1.2.10)
for release in "${releases[@]}"; do
    echo "=== catboost $release"
    "build_$release"
done
