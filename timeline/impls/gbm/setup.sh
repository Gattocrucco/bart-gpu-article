#!/usr/bin/env bash
# Build the R libraries envs/<impl>-<version>/ on the benchmark box (Ubuntu
# 24.04, gcc 13, R 4.6.2 from CRAN in /usr/bin). One library per release,
# holding that release and the non-base packages it needs (survival and
# lattice come with R).
#
# Every release gets a patch from patches/, see the notes in releases.json:
# - gbm 0.6: R 4.x build glue (NAMESPACE, drop the `modreg` dependency merged
#   into stats in R 1.9, a missing <climits>, -fpermissive for `CHAR()` being
#   const) and the fixed node pool raised from 50 to 256, otherwise the trees
#   cannot reach 63 splits.
# - gbm 2.3.1: node pool raised from 101 to 256 and the R-level check
#   `interaction.depth <= 49` raised to 63.
# - gbm3 3.0.2: the R-level check `interaction_depth <= 49` raised to 63 (the
#   C++ has no fixed pool).
#
# usage: ./setup.sh [impl-version ...]   (default: every stage 1 release)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cache=${TL_CACHE:-/tmp/gbm/src}
mkdir -p "$cache" "$here/envs"
export MAKEFLAGS=-j2
CRAN=https://cloud.r-project.org

fetch() {  # fetch <pkg> <version>: print the path of the CRAN source tarball
    local f=$cache/$1_$2.tar.gz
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
    work=$(mktemp -d "/tmp/gbm/build-$pkg-$version.XXXX")
    tar xzf "$tarball" -C "$work"
    if [ -f "$here/patches/$pkg-$version.patch" ]; then
        patch -d "$work" -p1 < "$here/patches/$pkg-$version.patch"
    fi
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    if [ "$pkg" = gbm3 ]; then
        # current Rcpp from CRAN: gbm3 3.0.2 is the current release
        /usr/bin/Rscript --vanilla -e \
            "install.packages('Rcpp', lib = '$lib.tmp', repos = '$CRAN')"
    fi
    R_LIBS="$lib.tmp" /usr/bin/R CMD INSTALL --no-docs --no-multiarch \
        --library="$lib.tmp" "$work/$pkg"
    mv "$lib.tmp" "$lib"
    rm -rf "$work"
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(gbm-0.6 gbm-2.3.1 gbm3-3.0.2)
for r in "${releases[@]}"; do build "${r%%-*}" "${r#*-}"; done
