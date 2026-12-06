#!/usr/bin/env bash
# macOS (arm64) setup of the TMVA family (the BDT of ROOT's TMVA), CPU only.
# Needs Xcode's command line tools (for the macOS SDK), make, curl and
# micromamba; installs nothing outside envs/ and a scratch directory.
# Rebuilds what it is given from nothing.
# usage: setup-mac.sh [root | <version> ...]
#   root: envs/root-6.40.04, the current ROOT from conda-forge, which every
#   release below runs on; <version>: 5.24.00, 5.26.00, 5.28.00 (ROOT 5
#   sources) or 6.40.04 (the TMVA of that ROOT); default: all of them.
#
# ROOT 5 predates Apple silicon and is not built. Instead the tmva/ sources of
# the ROOT 5 release (its source tarball from root.cern) are compiled, with the
# driver bench.cxx, into one binary, envs/tmva-<version>/bin/bench (see
# build.mk), which links the libraries of the current ROOT (libCore, libRIO,
# libHist, libTree, libTreePlayer, libMatrix, libMathCore, libMinuit, libMLP,
# libXMLIO, libGraf, libGpad, libThread) but never its libTMVA: the old
# TMVA/*.h headers come first on the include path, and the checks at the end
# of build_old make sure that no header of the current TMVA was read and that
# the binary does not link libTMVA. The compiler is the clang++ 20 of the
# ROOT environment (the one that built that ROOT, with its libc++), C++23 as
# that ROOT, -O2 as the default build of ROOT 5 (config/Makefile.macosx64:
# OPTFLAGS -O2, -fsigned-char -fno-common; no -DNDEBUG), -w; the linker is
# the ld64 of the environment (Apple's ld rejects the LTO library that this
# clang passes it). No dictionaries: patches/tl_prelude.h, force-included
# into every file, makes ClassDef and ClassImp of the TMVA classes empty
# (see the comments there). patches/compat/ stands for the ROOT 5 headers
# that the current ROOT no longer has; patches/tmva-<version>.patch are
# compile fixes. The sources of the methods that do not compile with the
# current ROOT and libc++ and that the BDT does not need are left out
# (EXCLUDE below).
set -euxo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
scratch=${TL_SCRATCH:-/tmp/tl-mac/tmva}
export CONDA_PKGS_DIRS=$scratch/pkgs  # keep micromamba's cache off the user's
mkdir -p envs "$scratch/dl"

ROOT_VERSION=6.40.04
ROOT_BUILD=cxx23_hbdd5f3a_2  # root_base, osx-arm64, C++23
rootenv=$here/envs/root-$ROOT_VERSION
# the sources of the methods left out: RuleFit (RuleEnsemble.cxx builds a
# vector iterator from a pointer, RuleFitAPI.h returns a stream as a bool),
# PDEFoam (CINT's G__ci.h), PDERS (an ambiguous TMath::Power), FDA
# (TFormula::Optimize, gone)
EXCLUDE='Rule[A-Za-z]*|MethodRuleFit|PDEFoam|MethodPDEFoam|MethodPDERS|MethodFDA'
# the parts of the C++98 standard library that C++17 and C++20 removed and
# libc++ still has behind these macros: std::mem_fun, std::bind2nd,
# std::binary_function and their typedefs, which the DataSetFactory of 5.26
# uses (and std::random_shuffle, which it calls only for random splits)
LIBCXX98="-D_LIBCPP_ENABLE_CXX17_REMOVED_BINDERS -D_LIBCPP_ENABLE_CXX17_REMOVED_RANDOM_SHUFFLE"
LIBCXX98="$LIBCXX98 -D_LIBCPP_ENABLE_CXX17_REMOVED_UNARY_BINARY_FUNCTION"
LIBCXX98="$LIBCXX98 -D_LIBCPP_ENABLE_CXX20_REMOVED_BINDER_TYPEDEFS"

fetch() {  # fetch <version> <file> <url> <sha256>: into $scratch/dl/<version>/
    local dest=$scratch/dl/$1/$2
    mkdir -p "$scratch/dl/$1"
    if ! echo "$4  $dest" | shasum -a 256 -c --status; then
        rm -f "$dest"
        curl -fL --retry 8 --retry-all-errors -o "$dest" "$3"
    fi
    echo "$4  $dest" | shasum -a 256 -c
}

build_root() {
    rm -rf "$rootenv"
    micromamba create -y -p "$rootenv" --override-channels -c conda-forge \
        "root_base=$ROOT_VERSION=$ROOT_BUILD"
    micromamba list -p "$rootenv" --explicit --md5 > "$rootenv/conda-explicit.txt"
}

compiler() {  # the compiler and linker flags common to all the builds
    if [ ! -x "$rootenv/bin/root-config" ]; then
        echo "no $rootenv: run setup-mac.sh root first" >&2
        return 1
    fi
    sdk=$(xcrun --show-sdk-path)
    CXX="$rootenv/bin/clang++ -isysroot $sdk"
    LDPATH="--ld-path=$rootenv/bin/arm64-apple-darwin20.0.0-ld"
    RPATH="-Wl,-rpath,$rootenv/lib"
}

check_headers() {  # check_headers <env>: which headers of the current ROOT were read
    local env=$1 inc=$rootenv/include
    # those that the prelude reads, before ClassDef is redefined
    $CXX -std=c++23 -w -I"$env/include" -I"$env/gen" -I"$env/gen/compat" -I"$inc" \
        -x c++ -E -MM -MF "$env/obj/prelude.dep" "$env/gen/tl_prelude.h" -o /dev/null
    tr ' \\' '\n\n' < "$env/obj/prelude.dep" | grep "^$inc/" | sort -u > "$env/obj/prelude.hdrs"
    # those that any file of the build reads
    cat "$env"/obj/*.d | tr ' \\' '\n\n' | grep "^$inc/" | sort -u > "$env/obj/used.hdrs"
    if grep "^$inc/TMVA/" "$env/obj/used.hdrs"; then
        echo "a header of the current TMVA was read" >&2
        return 1
    fi
    if [ -n "$(comm -13 "$env/obj/prelude.hdrs" "$env/obj/used.hdrs")" ]; then
        comm -13 "$env/obj/prelude.hdrs" "$env/obj/used.hdrs"
        echo "headers of the current ROOT read after the prelude: add them to it" >&2
        return 1
    fi
}

build_old() {  # build_old <version>: the tmva/ sources of a ROOT 5 release
    local version=$1 sha file url env src vn srcs cxxflags libs
    case $version in
    5.24.00) sha=d4df055276a1a96599e553166efbd11f1f7eb0a2dcf0d892959771705bd1914e ;;
    5.26.00) sha=5ec86599bf7ef0fe3db11e5dd2d01183484cb199ab3a1c28d68f10b804e93e76 ;;
    5.28.00) sha=7eb4938770871cda582c54fcbe55aa6995c98a2b0618652159a1e87b09ba7bec ;;
    *)
        echo "no recipe for $version" >&2
        return 1
        ;;
    esac
    file=root_v$version.source.tar.gz
    url=https://root.cern/download/$file
    fetch "$version" "$file" "$url" "$sha"
    compiler

    env=$here/envs/tmva-$version
    src=$env/src
    rm -rf "$env"
    mkdir -p "$src" "$env/include/TMVA" "$env/gen/compat" "$env/bin"
    tar -xzf "$scratch/dl/$version/$file" -C "$src" --strip-components 1 \
        root/tmva root/build/version_number
    if [ -f "patches/tmva-$version.patch" ]; then
        patch -d "$src" -p1 < "patches/tmva-$version.patch"
    fi
    # the headers where the ROOT 5 build put them (tmva/Module.mk)
    cp "$src"/tmva/inc/*.h "$env/include/TMVA/"
    # the ROOT version of the source tree, which the driver reports
    vn=$(cat "$src/build/version_number")
    [[ $vn =~ ^[0-9]+\.[0-9]+/[0-9]+$ ]]
    printf '#define TL_SOURCE_VERSION "%s"\n' "$vn" > "$env/gen/tl_source.h"
    cp patches/tl_prelude.h "$env/gen/"
    cp patches/compat/*.h "$env/gen/compat/"

    srcs=$(cd "$src" && ls tmva/src/*.cxx | grep -vE "/($EXCLUDE)\.cxx\$" | tr '\n' ' ')
    cxxflags="-std=c++23 -O2 -fsigned-char -fno-common -w $LIBCXX98 -I$env/include -I$env/gen"
    cxxflags="$cxxflags -I$env/gen/compat -I$rootenv/include -include $env/gen/tl_prelude.h"
    libs="-L$rootenv/lib -lCore -lRIO -lHist -lTree -lTreePlayer -lMatrix -lMathCore"
    libs="$libs -lMinuit -lMLP -lXMLIO -lGraf -lGpad -lThread $RPATH"
    make -f build.mk -j4 OUT="$env/bin/bench" OBJDIR="$env/obj" SRCROOT="$src" \
        "SRCS=$srcs" "CXX=$CXX" "CXXFLAGS=$cxxflags" "DRIVERFLAGS=-DTL_OLD_TMVA" \
        "LDFLAGS=$LDPATH $libs"
    check_headers "$env"
    if otool -L "$env/bin/bench" | grep libTMVA; then
        echo "the binary links libTMVA" >&2
        return 1
    fi
    rm -rf "$env/obj"
    echo "$version $url sha256:$sha, TMVA $(grep 'define TMVA_RELEASE ' "$src/tmva/inc/Version.h")" \
        > "$env/VERSION"
}

build_latest() {  # the driver against the current ROOT and its own libTMVA
    local env=$here/envs/tmva-$ROOT_VERSION
    compiler
    rm -rf "$env"
    mkdir -p "$env/bin" "$env/obj"
    # root-config --cflags, and -O2
    $CXX -std=c++23 -stdlib=libc++ -pthread -O2 -w -I"$rootenv/include" \
        -c bench.cxx -o "$env/obj/bench.o"
    $CXX -o "$env/bin/bench" "$env/obj/bench.o" $LDPATH -L"$rootenv/lib" \
        -lTMVA -lCore -lImt -lRIO -lHist -lTree -lTreePlayer -lMatrix -lMathCore \
        -lMinuit -lMLP -lXMLIO -lThread $RPATH
    rm -rf "$env/obj"
    echo "$ROOT_VERSION: conda-forge root_base=$ROOT_VERSION=$ROOT_BUILD in $rootenv" \
        > "$env/VERSION"
}

if [ $# -eq 0 ]; then
    set -- root 5.24.00 5.26.00 5.28.00 "$ROOT_VERSION"
fi
for what in "$@"; do
    case $what in
    root) build_root ;;
    "$ROOT_VERSION") build_latest ;;
    5.*) build_old "$what" ;;
    *)
        echo "unknown release $what" >&2
        exit 1
        ;;
    esac
done
