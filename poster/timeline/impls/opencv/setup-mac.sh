#!/usr/bin/env bash
# macOS (arm64) setup of the OpenCV ml family, CPU only. Needs Apple clang,
# make, curl, uv and micromamba; installs nothing outside envs/ and a scratch
# directory. Rebuilds the environments it is given from nothing.
# usage: setup-mac.sh [<impl>-<version> ...]
#   <impl> is rf (opencv-rf, CvRTrees / cv::ml::RTrees) or gbt (opencv-gbt,
#   CvGBTrees); default: every release below.
#
# The releases up to 2.4 are compiled from their source tarballs without
# their build systems: the sources of cxcore/core and ml only, with the driver
# bench.cpp, into one binary, envs/opencv-<impl>-<version>/bin/bench (see
# build.mk). The compiler flags are those of a stock release build of each
# release for x86-64 Linux, without the SSE flags: arm64 has no SSE, and the
# code takes its plain C paths there. patches/ has the build fixes and the
# config headers that CMake would generate. Threading as the release had it,
# from conda-forge in a micromamba env at the same prefix: none in 1.0 (its ml
# has no threads), OpenMP in 2.0 (llvm-openmp), TBB from 2.2 (tbb 2020.2, the
# last TBB with the tbb::task_scheduler_init these releases use). Their stock
# builds had both off by default on Linux (OpenMP was on only with MSVC).
# The latest release (5.1.0) is the PyPI wheel, in a uv venv.
set -euxo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
scratch=${TL_SCRATCH:-/tmp/tl-mac/opencv}
export CONDA_PKGS_DIRS=$scratch/pkgs  # keep micromamba's cache off the user's
export UV_NO_CONFIG=1
mkdir -p envs "$scratch/dl"
sf=https://downloads.sourceforge.net/project/opencvlibrary/opencv-unix

fetch() {  # fetch <version> <file> <url> <sha256>: into $scratch/dl/<version>/
    local dest=$scratch/dl/$1/$2
    mkdir -p "$scratch/dl/$1"
    if ! echo "$4  $dest" | shasum -a 256 -c --status; then
        rm -f "$dest"
        # SourceForge mirrors sometimes cut the transfer short
        curl -fL --retry 8 --retry-all-errors -o "$dest" "$3"
    fi
    echo "$4  $dest" | shasum -a 256 -c
}

build_old() {  # build_old <impl> <version>
    local impl=$1 version=$2
    local env=$here/envs/opencv-$impl-$version
    local file url sha top threading flags srcdirs incs ldflags="-lz" exclude=NONE
    local driverflags=""
    [ "$impl" = gbt ] && driverflags="-DTL_GBT"
    case $version in
    1.0.0)
        file=opencv-1.0.0.tar.gz url=$sf/1.0/opencv-1.0.0.tar.gz top=opencv-1.0.0
        sha=3a6ee888e4dd4ab7f2bc80d046688c099c6a95d1267af554b7c8f1543b66f21e
        threading=none
        # configure.in, release build for a generic target (x86-64)
        flags="-std=gnu++98 -O3 -fomit-frame-pointer -fno-rtti -DNDEBUG"
        srcdirs="cxcore/src ml/src" incs="cxcore/include cxcore/src ml/include ml/src"
        driverflags="$driverflags -DTL_OLD_HEADERS" exclude=dummy.cpp
        ;;
    2.0.0)
        file=OpenCV-2.0.0.tar.bz2 url=$sf/2.0/OpenCV-2.0.0.tar.bz2 top=OpenCV-2.0.0
        sha=c17db9974d87290aefc12bf7987a9f417946bc313823985de4df48ae3e1e0022
        threading=openmp
        # CMakeLists.txt, gcc on x86_64: USE_O3, USE_FAST_MATH,
        # USE_OMIT_FRAME_POINTER (and SSE, not here)
        flags="-std=gnu++98 -fdelayed-template-parsing -O3 -ffast-math -fomit-frame-pointer -DNDEBUG"
        srcdirs="src/cxcore src/ml" incs="include/opencv src/cxcore src/ml 3rdparty/include"
        driverflags="$driverflags -DTL_OLD_HEADERS" exclude=cxflann.cpp
        ldflags="$ldflags -framework Accelerate"  # LAPACK of cxlapack.cpp
        ;;
    2.2.0)
        file=OpenCV-2.2.0.tar.bz2 url=$sf/2.2/OpenCV-2.2.0.tar.bz2 top=OpenCV-2.2.0
        sha=259982293db9e1e73dca2ca909fc332ac923bec64578a657d8bb8ab6ccdeb88e
        threading=tbb
        # CMakeLists.txt, gcc on x86_64: USE_O3, USE_FAST_MATH,
        # USE_OMIT_FRAME_POINTER, NDEBUG
        flags="-std=gnu++98 -fdelayed-template-parsing -O3 -ffast-math -fomit-frame-pointer -DNDEBUG"
        srcdirs="modules/core/src modules/ml/src"
        incs="modules/core/include modules/ml/include modules/core/src modules/ml/src 3rdparty/include"
        ldflags="$ldflags -framework Accelerate"  # LAPACK of lapack.cpp
        ;;
    2.3.1)
        file=OpenCV-2.3.1a.tar.bz2 url=$sf/2.3.1/OpenCV-2.3.1a.tar.bz2 top=OpenCV-2.3.1
        sha=a9a2f529101c04eb2b606eee8c80f3ad93190b36f91ac09ee0ec5aa1eed1450c
        threading=tbb
        # CMakeLists.txt: CMake's -O3 -DNDEBUG, USE_OMIT_FRAME_POINTER;
        # fast math is off by default on x86 from 2.3
        flags="-std=gnu++98 -O3 -fomit-frame-pointer -DNDEBUG"
        srcdirs="modules/core/src modules/ml/src"
        incs="modules/core/include modules/ml/include modules/core/src modules/ml/src 3rdparty/include"
        ;;
    2.4.13.7)
        file=opencv-2.4.13.7.tar.gz top=opencv-2.4.13.7
        url=https://github.com/opencv/opencv/archive/refs/tags/2.4.13.7.tar.gz
        sha=192d903588ae2cdceab3d7dc5a5636b023132c8369f184ca89ccec0312ae33d0
        threading=tbb
        # cmake/OpenCVCompilerOptions.cmake: CMake's -O3 -DNDEBUG,
        # -fsigned-char, -fomit-frame-pointer, -ffunction-sections
        flags="-std=gnu++98 -O3 -DNDEBUG -fsigned-char -fomit-frame-pointer -ffunction-sections"
        srcdirs="modules/core/src modules/ml/src"
        incs="modules/core/include modules/ml/include modules/core/src modules/ml/src modules/dynamicuda/include"
        ;;
    *)
        echo "no recipe for $impl $version" >&2
        return 1
        ;;
    esac
    fetch "$version" "$file" "$url" "$sha"

    rm -rf "$env"
    case $threading in
    none) mkdir -p "$env/bin" ;;
    openmp)
        micromamba create -y -p "$env" --override-channels -c conda-forge llvm-openmp=23.1.6
        flags="$flags -Xpreprocessor -fopenmp -I$env/include"
        ldflags="$ldflags $env/lib/libomp.dylib -Wl,-rpath,$env/lib"
        ;;
    tbb)
        micromamba create -y -p "$env" --override-channels -c conda-forge tbb-devel=2020.2
        flags="$flags -DHAVE_TBB -I$env/include"
        ldflags="$ldflags $env/lib/libtbb.dylib -Wl,-rpath,$env/lib"
        driverflags="$driverflags -DTL_TBB"
        ;;
    esac

    # the source directories that are compiled or included, not the rest
    local src=$env/src members="" d
    for d in $srcdirs $incs; do
        case $d in */src) members="$members $top/${d%/src}" ;; *) members="$members $top/$d" ;; esac
    done
    mkdir -p "$src" "$env/gen"
    # shellcheck disable=SC2086
    tar -xf "$scratch/dl/$version/$file" -C "$src" --strip-components 1 $members
    if [ -f "patches/opencv-$version.patch" ]; then
        patch -d "$src" -p1 < "patches/opencv-$version.patch"
    fi
    cp patches/cvconfig.h patches/version_string.inc "$env/gen/"

    local srcs
    # shellcheck disable=SC2086
    srcs=$(cd "$src" && ls ${srcdirs// //*.cpp }/*.cpp | grep -v "/$exclude\$" | tr '\n' ' ')
    mkdir -p "$env/bin"
    local cxxflags="$flags -w -I$env/gen" i
    for i in $incs; do cxxflags="$cxxflags -I$src/$i"; done
    make -f build.mk -j4 OUT="$env/bin/bench" OBJDIR="$env/obj" SRCROOT="$src" \
        "SRCS=$srcs" CXX=/usr/bin/clang++ "CXXFLAGS=$cxxflags" \
        "DRIVERFLAGS=$driverflags" "LDFLAGS=$ldflags"
    rm -rf "$env/obj"
    echo "$version $file sha256:$sha" > "$env/VERSION"
}

build_latest() {  # the PyPI wheel: since 5.0, ml is in the contrib wheel only
    local env=envs/opencv-rf-5.1.0
    rm -rf "$env"
    uv venv --python 3.13 "$env"
    uv pip install --python "$env/bin/python" --exclude-newer 2026-12-01 \
        opencv-contrib-python-headless==5.1.0.95 numpy==2.3.5
}

if [ $# -eq 0 ]; then
    set -- rf-1.0.0 rf-2.0.0 rf-2.2.0 rf-2.4.13.7 rf-5.1.0 gbt-2.2.0 gbt-2.3.1 gbt-2.4.13.7
fi
for release in "$@"; do
    case $release in
    rf-5.1.0) build_latest ;;
    rf-* | gbt-*) build_old "${release%%-*}" "${release#*-}" ;;
    *)
        echo "unknown release $release" >&2
        exit 1
        ;;
    esac
done
