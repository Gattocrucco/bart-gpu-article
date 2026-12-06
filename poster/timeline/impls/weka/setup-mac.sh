#!/usr/bin/env bash
# macOS (arm64): the environments of the Weka releases, see ../../README.md.
# usage: setup-mac.sh [version ...]   (default: every release below)
#
# Each environment envs/weka-<version> is a micromamba env with conda-forge's
# OpenJDK 8 (Zulu, native arm64: the oldest JDK on this platform, and enough
# for every release, the latest included) and the weka.jar of the release,
# taken unmodified from the release file on SourceForge after checking the
# file's MD5 against the one SourceForge lists. `run` compiles the driver
# BenchWeka.java against that jar into envs/weka-<version>/classes.
set -euxo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
mkdir -p envs
scratch=${TL_SCRATCH:-/tmp/tl-mac/weka}
export CONDA_PKGS_DIRS=$scratch/pkgs  # keep micromamba's cache off the user's
mkdir -p "$scratch/dl"

# build <version> <path in SourceForge's weka project> <its MD5> <weka.jar in it>
build() {
    local version=$1 file=$2 md5=$3 inner=$4
    local env=envs/weka-$version dl
    dl=$scratch/dl/$(basename "$file")
    rm -rf "$env"
    micromamba create -y -p "$here/$env" --override-channels -c conda-forge openjdk=8.0.514
    [ -s "$dl" ] || curl -fsSL --retry 3 -o "$dl" "https://downloads.sourceforge.net/project/weka/$file"
    test "$(md5 -q "$dl")" = "$md5"
    unzip -p "$dl" "$inner" > "$env/weka.jar"
    echo "$version" > "$env/VERSION"
    mkdir -p "$env/classes"
    "$env/bin/javac" -nowarn -d "$env/classes" -cp "$env/weka.jar" BenchWeka.java
}

recipe() {
    case "$1" in
    # the first release whose Bagging takes a numeric class; its regression
    # trees are those of M5Prime
    3.2) build 3.2 weka-3-2/3.2/weka-3-2.jar 492f1035c4a5164649c42ea9ecd60c2c weka-3-2/weka.jar ;;
    # the first release whose REPTree grows regression trees and has a depth
    # limit (3.3.4's REPTree is for nominal classes only and has no depth limit)
    3.3.5) build 3.3.5 weka-3-3/3.3.5/weka-3-3-5.jar 9d5552d1e58c321e3c2c49b4988dc0f9 weka-3-3-5/weka.jar ;;
    3.4) build 3.4 weka-3-4/3.4/weka-3-4.jar 3c1c214644fe429c99d9320499cee045 weka-3-4/weka.jar ;;
    3.6.0) build 3.6.0 weka-3-6/3.6.0/weka-3-6-0.zip a782afc9b2a84ed34db4e631545955f5 weka-3-6-0/weka.jar ;;
    3.8.7) build 3.8.7 weka-3-8/3.8.7/weka-3-8-7.zip f418392bd81511bd01d6e9143721314b weka-3-8-7/weka.jar ;;
    *)
        echo "no recipe for weka $1" >&2
        return 1
        ;;
    esac
}

if [ $# -eq 0 ]; then
    set -- 3.2 3.3.5 3.4 3.6.0 3.8.7
fi
for version in "$@"; do recipe "$version"; done
