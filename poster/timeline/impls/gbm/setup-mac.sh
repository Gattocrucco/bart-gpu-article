#!/usr/bin/env bash
# macOS counterpart of setup.sh: build envs/<impl>-<version>/ on an Apple
# silicon Mac with Homebrew's R (/opt/homebrew/bin/R, 4.5.1 when this was
# written), which compiles C++ with Apple clang. One library per release, with
# the same patches as on Linux (see setup.sh), plus patches/<release>-mac.patch
# where clang needs it. Nothing is installed outside envs/ and the scratch
# directory.
#
# usage: ./setup-mac.sh [impl-version ...]   (default: gbm-0.6 gbm-2.3.1)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=${TL_SCRATCH:-/tmp/tl-mac/gbm}
mkdir -p "$scratch/src" "$here/envs"
export MAKEFLAGS=-j4
R=${TL_R:-/opt/homebrew/bin/R}

fetch() {  # fetch <pkg> <version>: print the path of the CRAN source tarball
    local f=$scratch/src/$1_$2.tar.gz
    if [ ! -s "$f" ]; then
        curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/Archive/$1/$1_$2.tar.gz" ||
            curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/$1_$2.tar.gz"
    fi
    echo "$f"
}

build() {  # build <pkg> <version>: install the patched release into envs/<pkg>-<version>
    local pkg=$1 version=$2 lib=$here/envs/$1-$2
    local tarball work
    tarball=$(fetch "$pkg" "$version")
    work=$(mktemp -d "$scratch/build-$pkg-$version.XXXX")
    tar xzf "$tarball" -C "$work"
    if [ -f "$here/patches/$pkg-$version.patch" ]; then
        patch -d "$work" -p1 < "$here/patches/$pkg-$version.patch"
    fi
    if [ -f "$here/patches/$pkg-$version-mac.patch" ]; then
        patch -d "$work" -p1 < "$here/patches/$pkg-$version-mac.patch"
    fi
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    # R_MAKEVARS_USER keeps ~/.R/Makevars out of the build
    R_MAKEVARS_USER=/dev/null R_LIBS_SITE="$lib.tmp" "$R" CMD INSTALL --no-docs \
        --no-multiarch --library="$lib.tmp" "$work/$pkg"
    mv "$lib.tmp" "$lib"
    rm -rf "$work"
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(gbm-0.6 gbm-2.3.1)
for r in "${releases[@]}"; do build "${r%%-*}" "${r#*-}"; done
