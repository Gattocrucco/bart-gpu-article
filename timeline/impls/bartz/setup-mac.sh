#!/usr/bin/env bash
# macOS (arm64) counterpart of setup.sh: build envs/bartz-<version> for the cpu
# config only, from the same locks/bartz-<version>.txt with the CUDA wheels
# (jax-cuda12-*, nvidia-*) dropped, since they do not exist for macOS. Every
# other pin, jax and jaxlib included, is the one of the Linux build.
#
#   setup-mac.sh [VERSION...]    default: the releases built on macOS so far
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"

PYTHON=3.12  # as in setup.sh
VERSIONS=(0.4.0 0.10.0 0.15.0)
[ $# -gt 0 ] && VERSIONS=("$@")

export UV_CACHE_DIR="$here/envs/.uv-cache"
export UV_LINK_MODE=hardlink
export UV_PYTHON_INSTALL_DIR="$here/envs/.python"

for version in "${VERSIONS[@]}"; do
    echo "== build bartz $version (macOS, cpu)" >&2
    env="envs/bartz-$version"
    rm -rf "$env"
    uv venv --no-config --quiet --managed-python --python "$PYTHON" "$env"
    grep -v -E '^(nvidia-|jax-cuda)' "locks/bartz-$version.txt" |
        uv pip sync --no-config --quiet --python "$env/bin/python" -
done
