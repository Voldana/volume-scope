# Headless VolumeScope tools (volumescope_cli, volumescope_gen, volumescope_bench) in a CUDA container.
#
#   docker build -t volumescope .
#   docker run --rm -v "$PWD/data:/data" volumescope info /data/bonsai_256x256x256_uint8.raw
#   docker run --rm --gpus all -v "$PWD/data:/data" volumescope render /data/bonsai_256x256x256_uint8.raw /data/out.png
#
# info, slice and "filter --cpu" run without a GPU; render and GPU filters need --gpus all
# (NVIDIA Container Toolkit on the host).

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS build

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cmake ninja-build git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY CMakeLists.txt CMakePresets.json ./
COPY src ./src

# Turing, Ampere, Ada and Blackwell GPUs.
ARG CUDA_ARCHITECTURES="75;86;89;120"
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DVOLUMESCOPE_BUILD_APP=OFF -DVOLUMESCOPE_BUILD_TESTS=OFF \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
    && cmake --build build --parallel \
    && cmake --install build --prefix /opt/volumescope

# The runtime image has the CUDA runtime libraries but no compiler: much smaller.
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04
COPY --from=build /opt/volumescope/bin/ /usr/local/bin/
WORKDIR /data
ENTRYPOINT ["volumescope_cli"]
CMD ["--help"]
