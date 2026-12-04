#!/usr/bin/env bash
# macOS counterpart of setup.sh: build envs/bartMachine-<version>/ on an Apple
# silicon Mac with Homebrew's R (/opt/homebrew/bin/R, 4.5.1 when this was
# written; Apple clang for C/C++, Homebrew gfortran) and the JDK that R was
# configured with (R CMD config JAVA_HOME: OpenJDK 25 when this was written).
# One library per release, holding the release and all its non-base
# dependencies. CRAN's macOS binaries are built for CRAN's R framework, not
# Homebrew's R, so the dependencies are built from source, from the same dated
# Posit Package Manager snapshot of CRAN as on Linux. Nothing is installed
# outside envs/ and the scratch directory.
#
# usage: ./setup-mac.sh [version ...]   (default: 1.0)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=${TL_SCRATCH:-/tmp/tl-mac/bartmachine}
mkdir -p "$scratch/src" "$here/envs"
export MAKEFLAGS=-j2
export TL_CRAN=https://packagemanager.posit.co/cran/2026-12-01
R=${TL_R:-/opt/homebrew/bin/R}
Rscript=${TL_RSCRIPT:-/opt/homebrew/bin/Rscript}
# keep ~/.R/Makevars out of every build
export R_MAKEVARS_USER=/dev/null

fetch() {  # fetch <pkg> <version>: print the path of the CRAN source tarball
    local f=$scratch/src/$1_$2.tar.gz
    if [ ! -s "$f" ]; then
        curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/Archive/$1/$1_$2.tar.gz" ||
            curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/$1_$2.tar.gz"
    fi
    echo "$f"
}

deps() {  # deps <lib> <pkg>...: build CRAN packages and their dependencies into <lib>
    # R_LIBS_SITE: the user's site library must neither satisfy nor receive
    # any dependency
    R_LIBS_SITE="$1" "$Rscript" --vanilla -e '
        a <- commandArgs(TRUE)
        .libPaths(c(a[1], .Library))
        install.packages(a[-1], lib = a[1], repos = Sys.getenv("TL_CRAN"),
                         type = "source", Ncpus = 2)
        stopifnot(all(a[-1] %in% rownames(installed.packages(a[1]))))
    ' "$@"
}

build() {  # build <version>: install bartMachine <version> into envs/bartMachine-<version>
    local version=$1 lib=$here/envs/bartMachine-$1
    local tarball
    tarball=$(fetch bartMachine "$version")
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    case $version in
        # DESCRIPTION 1.0: Depends rJava (>= 0.8-4), car, randomForest, missForest
        1.0) deps "$lib.tmp" rJava car randomForest missForest ;;
        # DESCRIPTION 1.4.2: Imports bartMachineJARs (>= 1.2.2), rJava,
        # randomForest, missForest, ggplot2, checkmate, matrixStats
        1.4.2) deps "$lib.tmp" bartMachineJARs rJava randomForest missForest ggplot2 \
            checkmate matrixStats ;;
        *) echo "unknown release $version" >&2; exit 1 ;;
    esac
    R_LIBS_SITE="$lib.tmp" "$R" CMD INSTALL --no-docs --no-multiarch --library="$lib.tmp" "$tarball"
    mv "$lib.tmp" "$lib"
}

versions=("$@")
[ ${#versions[@]} -gt 0 ] || versions=(1.0)
for v in "${versions[@]}"; do build "$v"; done
