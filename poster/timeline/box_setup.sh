#!/usr/bin/env bash
# Prepare a fresh Ubuntu machine (as root, e.g. a vast.ai instance) for the
# timeline benchmark: the system-wide tools every family builds on, and the
# datasets. Run it from the repo root. The environments of the single releases
# are built afterwards by each impls/<family>/setup.sh.
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive

apt-get update
apt-get install -y --no-install-recommends \
    build-essential gfortran cmake ninja-build git curl wget ca-certificates \
    pkg-config unzip bzip2 xz-utils patch rsync tmux htop time util-linux \
    software-properties-common dirmngr gnupg \
    libopenblas-dev liblapack-dev libcurl4-openssl-dev libssl-dev libxml2-dev \
    zlib1g-dev libbz2-dev liblzma-dev libpcre2-dev libreadline-dev libicu-dev \
    libpng-dev libjpeg-dev libtiff-dev libboost-all-dev \
    ocl-icd-libopencl1 ocl-icd-opencl-dev opencl-headers clinfo \
    openmpi-bin libopenmpi-dev swig autoconf automake libtool \
    libeigen3-dev libarmadillo-dev \
    default-jdk

# current R from CRAN's own Ubuntu repository
codename=$(. /etc/os-release && echo "$VERSION_CODENAME")
wget -qO- https://cloud.r-project.org/bin/linux/ubuntu/marutter_pubkey.asc \
    > /etc/apt/trusted.gpg.d/cran_ubuntu_key.asc
echo "deb https://cloud.r-project.org/bin/linux/ubuntu ${codename}-cran40/" \
    > /etc/apt/sources.list.d/cran.list
apt-get update
apt-get install -y --no-install-recommends r-base r-base-dev
R CMD javareconf

# rig, to add old R versions side by side when a release needs one
curl -Ls https://github.com/r-lib/rig/releases/download/latest/rig-linux-latest.tar.gz \
    | tar xz -C /usr/local

# uv for Python >= 3.8 environments, micromamba for older Pythons and toolchains
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
command -v micromamba > /dev/null || curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xj -C /usr/local bin/micromamba

# let OpenCL find the NVIDIA driver (containers often lack this file)
if command -v nvidia-smi > /dev/null; then
    mkdir -p /etc/OpenCL/vendors
    echo libnvidia-opencl.so.1 > /etc/OpenCL/vendors/nvidia.icd
fi

# datasets, generated with the article's data generator. Only bartz and its
# dependencies are needed for that, not the whole repo environment.
bartz_rev=$(sed -n 's/^bartz = .*rev = "\([0-9a-f]*\)".*/\1/p' pyproject.toml)
PYTHONPATH=src uv run --no-project --python 3.14 \
    --with "bartz @ git+https://github.com/bartz-org/bartz.git@${bartz_rev}" \
    python poster/timeline/gen_data.py

nproc
free -g
df -h .
nvidia-smi || true
R --version | head -1
java -version
