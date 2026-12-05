#!/usr/bin/env bash
# macOS counterpart of setup.sh: build envs/<impl>-<version>/ on an Apple
# silicon Mac with Homebrew's R (/opt/homebrew/bin/R, 4.5.1 when this was
# written), which compiles C++ with Apple clang. One library per release, with
# the same patches as on Linux (see setup.sh), plus patches/<release>-mac.patch
# where clang needs it. Nothing is installed outside envs/ and the scratch
# directory.
#
# bst-<version>: a library with that bst, the rpart of its time
# (patches/rpart-<version>.patch where current R needs it) and, for the
# current bst, the other packages it imports (current CRAN releases).
#
# usage: ./setup-mac.sh [impl-version ...]
#        (default: gbm-0.6 gbm-2.3.1 bst-0.2 bst-0.3-24)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=${TL_SCRATCH:-/tmp/tl-mac/gbm}
mkdir -p "$scratch/src" "$here/envs"
export MAKEFLAGS=-j4
R=${TL_R:-/opt/homebrew/bin/R}
CRAN=https://cloud.r-project.org

fetch() {  # fetch <pkg> <version>: print the path of the CRAN source tarball
    local f=$scratch/src/$1_$2.tar.gz
    if [ ! -s "$f" ]; then
        curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/Archive/$1/$1_$2.tar.gz" ||
            curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/$1_$2.tar.gz"
    fi
    echo "$f"
}

install_src() {  # install_src <lib> <pkg> <version>: the patched release into <lib>
    local lib=$1 pkg=$2 version=$3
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
    # R_MAKEVARS_USER keeps ~/.R/Makevars out of the build
    R_MAKEVARS_USER=/dev/null R_LIBS_SITE="$lib" "$R" CMD INSTALL --no-docs \
        --no-multiarch --library="$lib" "$work/$pkg"
    rm -rf "$work"
}

install_cran() {  # install_cran <lib> <pkg ...>: current CRAN releases and their dependencies
    local lib=$1
    shift
    local pkgs
    pkgs=$(printf "'%s'," "$@")
    R_MAKEVARS_USER=/dev/null R_LIBS_SITE="$lib" "${R}script" --vanilla -e \
        "install.packages(c(${pkgs%,}), lib = '$lib', repos = '$CRAN', type = 'source', Ncpus = 4)"
}

build() {  # build <pkg> <version>: install the patched release into envs/<pkg>-<version>
    local pkg=$1 version=$2 lib=$here/envs/$1-$2
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    install_src "$lib.tmp" "$pkg" "$version"
    mv "$lib.tmp" "$lib"
}

build_bst() {  # build_bst <version>: bst with the rpart of its time
    local version=$1 lib=$here/envs/bst-$1
    local rpart cran
    case $version in
        # 2011-03-31; rpart 3.1-49 (2011-03-06) was then the current one
        0.2) rpart=3.1-49 cran="" ;;
        # 2023-01-06; rpart 4.1.19 (2022-10-21) was then the current one
        0.3-24) rpart=4.1.19 cran="foreach doParallel gbm" ;;
        *) echo "no rpart chosen for bst $version" >&2; return 1 ;;
    esac
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    if [ -n "$cran" ]; then install_cran "$lib.tmp" $cran; fi
    install_src "$lib.tmp" rpart "$rpart"
    install_src "$lib.tmp" bst "$version"
    mv "$lib.tmp" "$lib"
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(gbm-0.6 gbm-2.3.1 bst-0.2 bst-0.3-24)
for r in "${releases[@]}"; do
    case $r in
        bst-*) build_bst "${r#bst-}" ;;
        *) build "${r%%-*}" "${r#*-}" ;;
    esac
done
