#!/usr/bin/env bash
# macOS counterpart of setup.sh: build envs/BayesTree-<version>/ on an Apple
# silicon Mac with Homebrew's R (/opt/homebrew/bin/R, 4.5.1 when this was
# written), which compiles C++ with Apple clang and links Homebrew's OpenBLAS.
# One library per release. Nothing is installed outside envs/ and the scratch
# directory.
#
# usage: ./setup-mac.sh [version ...]   (default: every stage 1 release)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cache=${TL_CACHE:-/tmp/tl-mac/bayestree/src}
mkdir -p "$cache" "$here/envs"
export MAKEFLAGS=-j4
R=${TL_R:-/opt/homebrew/bin/R}

fetch() {  # fetch <pkg> <version>: print the path of the CRAN source tarball
    local f=$cache/$1_$2.tar.gz
    if [ ! -s "$f" ]; then
        curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/Archive/$1/$1_$2.tar.gz" ||
            curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/$1_$2.tar.gz"
    fi
    echo "$f"
}

build() {  # build <version>: install BayesTree <version> into envs/BayesTree-<version>
    local version=$1 lib=$here/envs/BayesTree-$1
    local tarball
    tarball=$(fetch BayesTree "$version")
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    # build flags for libc++ (see the file); R_MAKEVARS_USER also keeps
    # ~/.R/Makevars out of the build
    R_MAKEVARS_USER=$here/patches/Makevars-mac R_LIBS_SITE="$lib.tmp" "$R" CMD INSTALL --no-docs \
        --no-multiarch --library="$lib.tmp" "$tarball"
    mv "$lib.tmp" "$lib"
}

versions=("$@")
[ ${#versions[@]} -gt 0 ] || versions=(0.1-0)
for v in "${versions[@]}"; do build "$v"; done
