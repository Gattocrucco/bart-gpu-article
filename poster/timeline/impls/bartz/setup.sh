#!/usr/bin/env bash
# Build the bartz environments envs/bartz-<version>, one per release, each
# serving both the cpu and the gpu config (jax with its CUDA 12 plugin; `run`
# picks the platform with JAX_PLATFORMS).
#
#   setup.sh lock [VERSION...]    resolve locks/bartz-<version>.txt (network)
#   setup.sh [build] [VERSION...] build the environments from the locks
#
# Without VERSION, all the releases below. On a Blackwell GPU some old
# releases are built from a variant lock with a newer jax, see BLACKWELL.
#
# Locking resolves `bartz==<version>` and `jax[cuda12]` as of the release date
# (uv --exclude-newer), which picks period-appropriate jax, numpy and scipy.
# The jax version is pinned below to the one that cutoff alone gives, so that
# the NVIDIA pins cannot make the resolver backtrack to an older jax.
#
# The NVIDIA wheels are the exception to the cutoff: to save disk they are
# pinned to a few shared sets (nvidia-*.txt, exempted from the date cutoff), so
# that uv can hard-link them across environments from one cache:
# - cu124: what a resolution on 2024-04-16 gives; jax 0.4.25/0.4.26 need cuDNN
#   8.9 (on 2024-03-31 the resolver would already pick cuDNN 9.0 for 0.4.25)
# - cu129: what a resolution on 2026-12-03 gives, within the bounds of every
#   later jax but 0.6.1
# - cu129-cublas128: for jax 0.6.1, which requires cuBLAS < 12.9: cu129 with
#   cuBLAS, cuSOLVER and cuSPARSE from CUDA 12.8 (what a resolution on
#   2025-04-23 gives; cuSOLVER from 12.9 fails to initialize on cuBLAS 12.8)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"

PYTHON=3.12  # bartz 0.0 requires >= 3.12, jax 0.4.25 <= 3.12

# version, date of the PyPI upload (the --exclude-newer cutoff, inclusive),
# jax version, NVIDIA set, extra requirements
RELEASES=(
    "0.0    2024-03-19 0.4.25   cu124"
    "0.1.0  2024-03-24 0.4.25   cu124"
    "0.2.0  2024-03-31 0.4.25   cu124"
    "0.3.0  2024-04-08 0.4.26   cu124"
    "0.4.0  2024-04-16 0.4.26   cu124"
    "0.4.1  2025-04-23 0.6.0    cu129"
    "0.5.0  2025-05-16 0.6.0    cu129"
    "0.6.0  2025-05-29 0.6.1    cu129-cublas128"
    "0.7.0  2025-07-07 0.6.2    cu129"
    "0.8.0  2026-02-04 0.9.0    cu129"
    "0.9.0  2026-04-20 0.10.0   cu129"
    "0.10.0 2026-05-27 0.10.1   cu129"
    "0.11.0 2026-06-28 0.10.1   cu129 numpy<2.5"  # import fails with numpy 2.5, fixed in 0.12.0
    "0.12.0 2026-07-24 0.11.0   cu129"
    "0.13.0 2026-10-04 0.11.2   cu129"
    "0.14.0 2026-11-03 0.12.0.1 cu129"
    "0.15.0 2026-12-03 0.12.1   cu129"
)

# Blackwell GPUs (compute capability >= 10, e.g. sm_120 on the RTX 5060 Ti and
# RTX PRO 5000). XLA in jaxlib < 0.4.33 does not know them and emits PTX for
# `.target sm_90a`, which neither ptxas nor the driver can compile for a later
# architecture: with the CUDA 12.4 ptxas of cu124 the error is "ptxas too old",
# with a CUDA 12.9 ptxas "Program with .target 'sm_90a' cannot be compiled to
# future architecture". So newer NVIDIA wheels alone do not help, and on these
# GPUs the releases below get the smallest jax that works, still within the
# jax < 0.5 that they declare: 0.4.33 (on an RTX 5060 Ti: 0.4.29 and 0.4.30
# still emit sm_90a, 0.4.31 brings up no CUDA backend, jaxlib 0.4.32 was
# yanked; 0.4.33 to 0.4.38 work except 0.4.35, which cannot locate the newer
# nvcc wheel), with the cu129 NVIDIA set (jax >= 0.4.29 needs cuDNN 9). Its
# lock, locks/bartz-<version>-blackwell.txt, is the release-date resolution
# with only the jax packages (exempted from the cutoff) and the NVIDIA set
# changed. The environment serves the cpu config too, which then also runs on
# that jax. Set TL_BARTZ_BLACKWELL=1 or 0 to override the detection.
#
# version, jax version, NVIDIA set
BLACKWELL=(
    "0.4.0 0.4.33 cu129"
)
JAX_PACKAGES=(jax jaxlib jax-cuda12-plugin jax-cuda12-pjrt)

blackwell=${TL_BARTZ_BLACKWELL:-}
if [ -z "$blackwell" ]; then
    cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1) || cc=
    blackwell=0
    [ -n "$cc" ] && [ "${cc%%.*}" -ge 10 ] && blackwell=1
fi

blackwell_variant() {  # blackwell_variant VERSION: print "jax nvidia", if any
    local line v jax nvidia
    for line in "${BLACKWELL[@]}"; do
        read -r v jax nvidia <<<"$line"
        [ "$v" = "$1" ] && echo "$jax $nvidia" && return 0
    done
    return 1
}

# the box sets UV_NO_CACHE=1 and UV_LINK_MODE=copy; use a cache of our own,
# on the same filesystem as the environments, to hard-link the wheels
unset UV_NO_CACHE
export UV_CACHE_DIR="$here/envs/.uv-cache"
export UV_LINK_MODE=hardlink
export UV_PYTHON_INSTALL_DIR="$here/envs/.python"

action=build
if [ $# -gt 0 ] && { [ "$1" = lock ] || [ "$1" = build ]; }; then
    action=$1
    shift
fi

selected() {  # selected VERSION [REQUESTED...]
    local version=$1 v
    shift
    [ $# -eq 0 ] && return 0
    for v in "$@"; do [ "$v" = "$version" ] && return 0; done
    return 1
}

lock() {  # lock VERSION DATE JAX NVIDIA OUTPUT [EXTRA...]
    local version=$1 date=$2 jax=$3 nvidia=$4 output=$5
    shift 5
    local exempt=()
    local pkg
    for pkg in $(sed -n 's/==.*//p' "nvidia-$nvidia.txt"); do
        exempt+=(--exclude-newer-package "$pkg=2026-12-04")
    done
    if [ "$output" != "locks/bartz-$version.txt" ]; then
        # a Blackwell variant: the jax packages are pinned, not dated
        for pkg in "${JAX_PACKAGES[@]}"; do
            exempt+=(--exclude-newer-package "$pkg=2026-12-04")
        done
    fi
    mkdir -p locks
    printf '%s\n' "bartz==$version" "jax[cuda12]==$jax" "$@" |
        uv pip compile --no-config --quiet --python-version "$PYTHON" \
            --exclude-newer "$date" "${exempt[@]}" \
            --constraint "nvidia-$nvidia.txt" \
            --output-file "$output" -
}

build() {
    local version=$1
    local env="envs/bartz-$version"
    local lockfile="locks/bartz-$version.txt"
    if [ "$blackwell" = 1 ] && [ -e "locks/bartz-$version-blackwell.txt" ]; then
        lockfile="locks/bartz-$version-blackwell.txt"
        echo "   Blackwell GPU: using $lockfile" >&2
    fi
    rm -rf "$env"
    uv venv --no-config --quiet --managed-python --python "$PYTHON" "$env"
    uv pip sync --no-config --quiet --python "$env/bin/python" "$lockfile"
}

for line in "${RELEASES[@]}"; do
    line=${line%%#*}
    read -r version date jax nvidia extra <<<"$line"
    selected "$version" "$@" || continue
    echo "== $action bartz $version" >&2
    if [ "$action" = lock ]; then
        # shellcheck disable=SC2086
        lock "$version" "$date" "$jax" "$nvidia" "locks/bartz-$version.txt" $extra
        if variant=$(blackwell_variant "$version"); then
            read -r jax nvidia <<<"$variant"
            # shellcheck disable=SC2086
            lock "$version" "$date" "$jax" "$nvidia" "locks/bartz-$version-blackwell.txt" $extra
        fi
    else
        build "$version"
    fi
done
