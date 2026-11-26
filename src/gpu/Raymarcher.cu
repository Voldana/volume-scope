#include "gpu/Raymarcher.h"

#include "gpu/CudaCheck.h"
#include "gpu/RayMath.cuh"

#include <algorithm>
#include <stdexcept>

namespace vs::gpu {
namespace {

using namespace detail;

__global__ void raymarchKernel(cudaTextureObject_t volume, cudaTextureObject_t transfer, KernelParams p,
                               std::uint32_t* image, int width, int height) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) {
        return;
    }

    const float3 dir = primaryRay(p, px, py, width, height);
    float tNear = 0.0f;
    float tFar = 0.0f;
    float3 color = make_float3(0.0f, 0.0f, 0.0f);
    float alpha = 0.0f;

    if (intersectBox(p.eye, dir, p.boxMin, p.boxMax, tNear, tFar)) {
        const float3 extent = p.boxMax - p.boxMin;
        const float3 invExtent = make_float3(1.0f / extent.x, 1.0f / extent.y, 1.0f / extent.z);
        const float tStart = fmaxf(tNear, 0.0f);
        // t is recomputed from the step index (not accumulated), so the streaming renderer can
        // jump over empty bricks and still land on exactly the same sample positions.
        float t = tStart;
        for (int i = 0; i < p.maxSteps && t < tFar; ++i, t = tStart + static_cast<float>(i) * p.stepSize) {
            const float3 uvw = (p.eye + dir * t - p.boxMin) * invExtent;
            const float density = tex3D<float>(volume, uvw.x, uvw.y, uvw.z);
            if (!composite(classify(transfer, density), p, color, alpha)) {
                break;
            }
        }
    }
    image[py * width + px] = finalColor(p, color, alpha);
}

} // namespace

void fitVolume(RenderParams& params, Dims dims, Spacing spacing, float samplesPerVoxel) {
    if (!dims.valid() || samplesPerVoxel <= 0.0f) {
        throw std::invalid_argument("fitVolume: invalid dimensions or sampling rate");
    }
    const Vec3 extent{static_cast<float>(dims.x) * spacing.x, static_cast<float>(dims.y) * spacing.y,
                      static_cast<float>(dims.z) * spacing.z};
    const float longest = std::max({extent.x, extent.y, extent.z});
    params.boxMax = extent * (0.5f / longest);
    params.boxMin = -params.boxMax;

    const int longestDim = std::max({dims.x, dims.y, dims.z});
    params.stepSize = 1.0f / (static_cast<float>(longestDim) * samplesPerVoxel);
    params.maxSteps = static_cast<int>(static_cast<float>(longestDim) * samplesPerVoxel * 2.0f) + 16;
}

void Raymarcher::resize(int width, int height) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Render target size must be positive");
    }
    if (width == width_ && height == height_) {
        return;
    }
    image_ = DeviceBuffer<std::uint32_t>(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
    width_ = width;
    height_ = height;
}

float Raymarcher::render(cudaTextureObject_t volume, cudaTextureObject_t transfer, const RenderParams& params,
                         std::span<std::uint32_t> pixels) {
    if (image_.size() == 0) {
        throw std::logic_error("Raymarcher::resize must be called before render");
    }
    if (pixels.size() != image_.size()) {
        throw std::length_error("Pixel buffer size does not match the render target");
    }

    const dim3 block(16, 16);
    const dim3 grid((static_cast<unsigned>(width_) + block.x - 1) / block.x,
                    (static_cast<unsigned>(height_) + block.y - 1) / block.y);

    GpuTimer timer;
    timer.start();
    raymarchKernel<<<grid, block>>>(volume, transfer, makeKernelParams(params), image_.get(), width_, height_);
    VS_CUDA_CHECK(cudaGetLastError());
    const float ms = timer.stop();

    image_.download(pixels);
    return ms;
}

} // namespace vs::gpu
