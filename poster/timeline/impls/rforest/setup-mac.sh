#!/usr/bin/env bash
# macOS counterpart of setup.sh: build envs/<impl>-<version>/ on an Apple
# silicon Mac with Homebrew's R (/opt/homebrew/bin/R, 4.5.1 when this was
# written), which compiles C with Apple clang and Fortran with Homebrew's
# gfortran (GCC 15). Nothing is installed outside envs/ and the scratch
# directory.
#
# - breiman-fortran-RFR-2002: the pristine RFR.f, as on Linux; bench_rfr.R
#   compiles it at every run with the gfortran on PATH, or $TL_GFORTRAN
#   (run points it at Homebrew's on macOS).
# - randomForest-3.3-2: CRAN source + the same NAMESPACE patch as on Linux.
# - randomjungle-1.2.362, randomjungle-2.1.0: the rjungle program, in a
#   conda-forge environment made with micromamba, which holds its libraries
#   (Boost headers, GSL, libxml2, zlib). Compiled with Homebrew's GCC 15
#   (g++-15 and gcc-15, from the same formula as gfortran) with the flags of
#   its Makefile.am/configure.ac, the dialect of the g++ of its time
#   (-std=gnu++98; -fpermissive) and OpenMP, + patches/randomjungle.patch;
#   see build_rj. 1.2.362 from the GitHub fork that imported it, 2.1.0 from
#   the tarball of the Luebeck institute (checksum checked).
# - ipred-<version>: an R library with that ipred, the rpart of its time
#   (patches/rpart-<version>.patch where current R needs it) and the other
#   packages it needs (current CRAN releases).
#
# usage: ./setup-mac.sh [impl-version ...]   (default: all of the above)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=${TL_SCRATCH:-/tmp/tl-mac/rforest}
mkdir -p "$scratch/src" "$here/envs"
export MAKEFLAGS=-j4
R=${TL_R:-/opt/homebrew/bin/R}
CRAN=https://cloud.r-project.org
RFR_URL=https://www.stat.berkeley.edu/~breiman/RandomForests/reg_examples/RFR.f
RFR_SHA256=11171ffa987473b6f9435cd51b4298f9b361ed9564ee2d25218439db7e75d6da
# insilico/randomjungle: "Initial commit of RJ based on upstream version
# 1.2.362" (2011-11-14); the later commits of the fork change the build
RJ_GIT=https://github.com/insilico/randomjungle.git
RJ_COMMIT=681bae667418076b1948dc46e42b0e644f5293b4
RJ_210_URL=https://www.imbs.uni-luebeck.de/fileadmin/files/Software/randomjungle/randomjungle-2.1.0.tar_.gz
RJ_210_SHA256=9c78f3767e3e700f7b3bad5b5a785b12355713e7c455d1b90e47510686cb8889
GCC_BIN=${TL_GCC_BIN:-/opt/homebrew/bin}

fetch() {  # fetch <pkg> <version>: print the path of the CRAN source tarball
    local f=$scratch/src/$1_$2.tar.gz
    if [ ! -s "$f" ]; then
        curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/Archive/$1/$1_$2.tar.gz" ||
            curl -fsSL -o "$f" "https://cran.r-project.org/src/contrib/$1_$2.tar.gz"
    fi
    echo "$f"
}

build_rfr() {
    local env=$here/envs/breiman-fortran-RFR-2002
    mkdir -p "$env"
    # the Berkeley host did not resolve from the Mac on 2026-12-03: fall back
    # to the Wayback Machine's copy (the checksum below decides either way)
    curl -fsSL -o "$env/RFR.f.tmp" "$RFR_URL" ||
        curl -fsSL -o "$env/RFR.f.tmp" "https://web.archive.org/web/2024id_/$RFR_URL"
    echo "$RFR_SHA256  $env/RFR.f.tmp" | shasum -a 256 -c -
    mv "$env/RFR.f.tmp" "$env/RFR.f"
}

install_src() {  # install_src <lib> <pkg> <version>: a CRAN source release, patched
    local lib=$1 pkg=$2 version=$3
    local tarball work
    tarball=$(fetch "$pkg" "$version")
    work=$(mktemp -d "$scratch/build-$pkg-$version.XXXX")
    tar xzf "$tarball" -C "$work"
    if [ -f "$here/patches/$pkg-$version.patch" ]; then
        patch -d "$work" -p1 < "$here/patches/$pkg-$version.patch"
    fi
    # the Rd files of rpart 3.1-5 do not parse with current R, and R CMD
    # INSTALL parses them even with --no-docs
    if [ "$pkg-$version" = rpart-3.1-5 ]; then rm -rf "$work/rpart/man"; fi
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

build_r() {  # build_r <pkg> <version>: install into envs/<pkg>-<version>
    local pkg=$1 version=$2 lib=$here/envs/$1-$2
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    install_src "$lib.tmp" "$pkg" "$version"
    mv "$lib.tmp" "$lib"
}

build_ipred() {  # build_ipred <version>: ipred with the rpart of its time
    local version=$1 lib=$here/envs/ipred-$1
    rm -rf "$lib" "$lib.tmp"
    mkdir -p "$lib.tmp"
    case $version in
        0.4-0)
            # 2002-03-29; rpart 3.1-5 (2002-01-18) was then the current one.
            # mlbench (data sets, a Depends of 0.4-0): current release
            install_cran "$lib.tmp" mlbench
            install_src "$lib.tmp" rpart 3.1-5
            ;;
        0.9-16)
            # 2026-08-22; rpart 4.1.27 (2026-03-27) is the current one
            install_cran "$lib.tmp" prodlim
            install_src "$lib.tmp" rpart 4.1.27
            ;;
        *) echo "no rpart chosen for ipred $version" >&2; return 1 ;;
    esac
    install_src "$lib.tmp" ipred "$version"
    mv "$lib.tmp" "$lib"
}

rj_config_h() {  # rj_config_h <src>: config.h from config.h.in, as configure
    # writes it on Unix (the same definitions as the config.h that 1.2.362
    # ships), with the version of the VERSION file, as configure.ac takes it
    local src=$1 v
    v=$(tr -d ' \n' < "$src/VERSION")
    sed -E \
        -e 's/^#undef (HAVE_(BOOST_DYNAMIC_BITSET_HPP|DLFCN_H|FLOOR|GETOPT_H|GETOPT_LONG|INTTYPES_H|LIBZ|MATH_H|MEMORY_H|MEMSET|POW|ROUND|SQRT|STDBOOL_H|STDINT_H|STDLIB_H|STRINGS_H|STRING_H|SYS_STAT_H|SYS_TIME_H|SYS_TYPES_H|UNISTD_H|_BOOL)|STDC_HEADERS|XML_DELEGATE)$/#define \1 1/' \
        -e 's/^#undef SIZEOF_VOID_P$/#define SIZEOF_VOID_P 8/' \
        -e 's|^#undef LT_OBJDIR$|#define LT_OBJDIR ".libs/"|' \
        -e 's/^#undef (PACKAGE|PACKAGE_NAME|PACKAGE_TARNAME)$/#define \1 "randomjungle"/' \
        -e 's/^#undef (PACKAGE_BUGREPORT|PACKAGE_URL)$/#define \1 ""/' \
        -e "s/^#undef (PACKAGE_VERSION|VERSION)\$/#define \\1 \"$v\"/" \
        -e "s/^#undef PACKAGE_STRING\$/#define PACKAGE_STRING \"randomjungle $v\"/" \
        "$src/config.h.in" > "$src/config.h"
}

rj_compile_one() {  # rj_compile_one <file under src/>: compile it to obj/
    local f=$1 o
    o=$RJ_SRC/obj/$(basename "${f%.*}").o
    case $f in
        lr/*.c)
            o=$RJ_SRC/obj/lr_$(basename "${f%.c}").o
            "$GCC_BIN/gcc-15" -g -O2 -I"$RJ_SRC/src" -iquote "$RJ_SRC" \
                -c "$RJ_SRC/src/$f" -o "$o" ;;
        *.f)
            # -fallow-argument-mismatch: gfortran >= 10 rejects the rank
            # mismatches of this Fortran 77 (multivariate t, conditional
            # inference trees only)
            "$GCC_BIN/gfortran" -g -O2 -fallow-argument-mismatch -x f77-cpp-input \
                $RJ_INC -c "$RJ_SRC/src/$f" -o "$o" ;;
        *.cpp)
            "$GCC_BIN/g++-15" $RJ_CXXFLAGS -fopenmp $RJ_INC \
                -c "$RJ_SRC/src/$f" -o "$o" ;;
    esac
}

build_rj() {  # build_rj <version>: envs/randomjungle-<version>/bin/rjungle
    local version=$1 env=$here/envs/randomjungle-$1
    local src=$env/src f
    rm -rf "$env"
    # the libraries of configure.ac. Boost 1.78: the last ones that still
    # compile as C++98 (only headers are used); GSL linked statically, with
    # its own CBLAS, so that no BLAS or second OpenMP runtime gets loaded
    CONDA_PKGS_DIRS=$scratch/pkgs micromamba create -y -p "$env" \
        --override-channels -c conda-forge \
        boost-cpp=1.78.0 gsl=2.8 libxml2=2.12.7 zlib=1.3.2
    mkdir -p "$src"
    case $version in
        1.2.362)
            [ -d "$scratch/randomjungle-git" ] || git clone "$RJ_GIT" "$scratch/randomjungle-git"
            git -C "$scratch/randomjungle-git" archive -o "$scratch/randomjungle-1.2.362.tar" "$RJ_COMMIT"
            tar -xf "$scratch/randomjungle-1.2.362.tar" -C "$src"
            # the config.h of the 1.2.362 build, in src/library; the
            # top-level one was regenerated by the fork without svn, which
            # gave version "1.2."
            cp "$src/src/library/config.h" "$src/config.h"
            echo "1.2.362 $RJ_GIT $RJ_COMMIT" > "$env/SOURCE"
            ;;
        2.1.0)
            curl -fsSL -o "$scratch/randomjungle-2.1.0.tar.gz" "$RJ_210_URL"
            echo "$RJ_210_SHA256  $scratch/randomjungle-2.1.0.tar.gz" | shasum -a 256 -c -
            tar -xzf "$scratch/randomjungle-2.1.0.tar.gz" -C "$src" --strip-components 1
            # the shipped configure is older than the VERSION file (2.0.0)
            rj_config_h "$src"
            echo "2.1.0 $RJ_210_URL sha256:$RJ_210_SHA256" > "$env/SOURCE"
            ;;
        *) echo "unknown Random Jungle release $version" >&2; return 1 ;;
    esac
    patch -d "$src" -p1 < "$here/patches/randomjungle.patch"

    # src/library/Makefile.am, src/lr/Makefile.am, src/Makefile.am, without
    # libtool: the library sources and main.cpp, -O2 -g0 -Wall -D__NOPLUGIN__
    # (configure.ac). The top directory is a quote-only include path: its
    # VERSION file would shadow <version> on a case-insensitive file system
    mkdir -p "$src/obj"
    export RJ_SRC=$src GCC_BIN
    export RJ_CXXFLAGS="-std=gnu++98 -fpermissive -O2 -g0 -Wall -D__NOPLUGIN__"
    export RJ_INC="-I$src/src/library -I$src/src -iquote $src -I$src/src/lr -I$env/include -I$env/include/libxml2"
    export -f rj_compile_one
    {
        sed -n '/^mysources=/,/[^\\]$/p' "$src/src/library/Makefile.am" |
            sed 's/^mysources=//; s/\\//g' | tr -s ' \t' '\n' | sed '/^$/d; s|^|library/|'
        sed -n '/^mysources=/,/[^\\]$/p' "$src/src/lr/Makefile.am" |
            sed 's/^mysources=//; s/\\//g' | tr -s ' \t' '\n' | sed '/^$/d; s|^|lr/|'
        echo main.cpp
    } > "$src/obj/sources.txt"
    xargs -P 4 -n 1 bash -c 'rj_compile_one "$1"' _ < "$src/obj/sources.txt"
    local libobjs=() lrobjs=()
    while read -r f; do
        case $f in
            library/*) libobjs+=("$src/obj/$(basename "${f%.*}").o") ;;
            lr/*) lrobjs+=("$src/obj/lr_$(basename "${f%.c}").o") ;;
        esac
    done < "$src/obj/sources.txt"
    ar rcs "$src/obj/librjungle.a" "${libobjs[@]}"
    ar rcs "$src/obj/liblr.a" "${lrobjs[@]}"
    mkdir -p "$env/bin"
    "$GCC_BIN/g++-15" -O2 -fopenmp -o "$env/bin/rjungle" "$src/obj/main.o" \
        "$src/obj/librjungle.a" "$src/obj/liblr.a" \
        "$env/lib/libgsl.a" "$env/lib/libgslcblas.a" "$env/lib/libxml2.dylib" \
        "$env/lib/libz.a" -lgfortran -Wl,-rpath,"$env/lib"
    "$env/bin/rjungle" --version
}

build() {
    case $1 in
        breiman-fortran-RFR-2002) build_rfr ;;
        randomForest-*) build_r randomForest "${1#randomForest-}" ;;
        randomjungle-*) build_rj "${1#randomjungle-}" ;;
        ipred-*) build_ipred "${1#ipred-}" ;;
        *) echo "unknown release $1" >&2; return 1 ;;
    esac
}

releases=("$@")
[ ${#releases[@]} -gt 0 ] || releases=(breiman-fortran-RFR-2002 randomForest-3.3-2
    randomjungle-1.2.362 randomjungle-2.1.0 ipred-0.4-0 ipred-0.9-16)
for r in "${releases[@]}"; do build "$r"; done
