#!/usr/bin/env bash
# macOS counterpart of setup.sh: build envs/dbarts-<version>/ on an Apple
# silicon Mac with Homebrew's R (/opt/homebrew/bin/R, 4.5.1 when this was
# written), which compiles C/C++ with Apple clang and links Homebrew's OpenBLAS.
# One library per release, holding only that release. Nothing is installed
# outside envs/ and the scratch directory.
#
# usage: ./setup-mac.sh [version ...]   (default: every stage 1 release)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=${TL_SCRATCH:-/tmp/tl-mac/dbarts}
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

build() {  # build <version>: install dbarts <version> into envs/dbarts-<version>
    local version=$1 lib=$here/envs/dbarts-$1
    local tarball pkgdir makevars=/dev/null
    tarball=$(fetch dbarts "$version")
    pkgdir=$scratch/build-$version
    rm -rf "$lib" "$lib.tmp" "$pkgdir"
    mkdir -p "$lib.tmp" "$pkgdir"
    tar xzf "$tarball" -C "$pkgdir"
    case $version in
        0.8-3)
            # the same validity-check patch as on Linux
            patch -d "$pkgdir/dbarts" -p1 < "$here/patches/dbarts-0.8-3-length1-logic.patch"
            ;;
        *)
            # the releases in between have those two checks at other lines,
            # or only the first: the two edits of that patch, where they apply
            perl -pi -e '
                s/object\@varTypes != ORDINAL_VARIABLE && object\@varTypes != CATEGORICAL_VARIABLE/object\@varTypes[1L] != ORDINAL_VARIABLE && object\@varTypes[1L] != CATEGORICAL_VARIABLE/;
                s/!is\.na\(object\@n\.cuts\) &&/!is.na(object\@n.cuts[1L]) &&/;
            ' "$pkgdir"/dbarts/R/*.R
            ;;
    esac
    # a release that does not know of the lengths that R passes to Fortran
    # for character arguments (the default since R 4.2) calls BLAS with the
    # old prototypes: it needs the Linux build flags of the old releases,
    # plus one for libc++ (see the file)
    if ! grep -rqsE 'FCONE|USE_FC_LEN_T' "$pkgdir/dbarts/src"; then
        makevars=$here/patches/Makevars-legacy-mac
    fi
    # some releases have typos that only machines other than x86 compile:
    # the fallback that picks plain C over SIMD instructions lacks the
    # opening brace of its body, and is static against its declaration
    local simd=$pkgdir/dbarts/src/misc/simd.c
    if [ -f "$simd" ]; then
        perl -0pi -e 's/(?:static )?(misc_simd_instructionSet misc_simd_getMaxSIMDInstructionSet\(void\))\n(\s*return MISC_INST_C;)/$1 {\n$2/' "$simd"
    fi
    # R_MAKEVARS_USER also keeps ~/.R/Makevars out of the build
    R_MAKEVARS_USER=$makevars R_LIBS_SITE="$lib.tmp" "$R" CMD INSTALL --no-docs \
        --no-multiarch --library="$lib.tmp" "$pkgdir/dbarts"
    mv "$lib.tmp" "$lib"
}

versions=("$@")
[ ${#versions[@]} -gt 0 ] || versions=(0.8-3 0.9-34)
for v in "${versions[@]}"; do build "$v"; done
