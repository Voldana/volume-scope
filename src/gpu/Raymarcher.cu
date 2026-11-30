#include "gpu/Raymarcher.h"

#include "gpu/CudaCheck.h"
#include "gpu/RayMath.cuh"

#include <algorithm>
#include <stdexcept>

namespace vs::gpu {
namespace {

using namespace detail;

__global__ void raymarchKernel(cudaTextureObject_t volume, cudaTextureObject_t transfer, KernelParams p, float3 dims,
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
        // World position -> voxel coordinate in [0, dims]; voxel i has its centre at i + 0.5.
        const float3 toVoxel = make_float3(dims.x / extent.x, dims.y / extent.y, dims.z / extent.z);
        const float3 invDims = make_float3(1.0f / dims.x, 1.0f / dims.y, 1.0f / dims.z);
        const auto sample = [&](float3 v) {
            return tex3D<float>(volume, v.x * invDims.x, v.y * invDims.y, v.z * invDims.z);
        };

        const float tStart = fmaxf(tNear, 0.0f);
        // t is recomputed from the step index (not accumulated), so the streaming renderer can
        // jump over empty bricks and still land on exactly the same sample positions.
        float t = tStart;
        for (int i = 0; i < p.maxSteps && t < tFar; ++i, t = tStart + static_cast<float>(i) * p.stepSize) {
            const float3 v = (p.eye + dir * t - p.boxMin) * toVoxel;
            float4 rgba = classify(transfer, sample(v));
            if (p.shading && rgba.w > 0.0f) {
                rgba = shade(rgba, gradientAt(v, sample), dir, p);
            }
            if (!composite(rgba, p, color, alpha)) {
                break;
            }
        }
    }
    image[py * width + px] = finalColor(p, color, alpha);
}

/// Size of the 3D array behind a texture object, so callers do not have to pass it separately.
float3 textureDims(cudaTextureObject_t texture) {
    cudaResourceDesc resource{};
    VS_CUDA_CHECK(cudaGetTextureObjectResourceDesc(&resource, texture));
    if (resource.resType != cudaResourceTypeArray) {
        throw std::invalid_argument("Raymarcher: the volume texture must be backed by a CUDA array");
    }
    cudaChannelFormatDesc format{};
    cudaExtent extent{};
    unsigned int flags = 0;
    VS_CUDA_CHECK(cudaArrayGetInfo(&format, &extent, &flags, resource.res.array.array));
    return make_float3(static_cast<float>(extent.width), static_cast<float>(extent.height),
                       static_cast<float>(extent.depth));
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

float Raymarcher::render(cudaTextureObject_t volume, cudaTextureObject_t transfer, const RenderParams& params) {
    if (image_.size() == 0) {
        throw std::logic_error("Raymarcher::resize must be called before render");
    }

    const dim3 block(16, 16);
    const dim3 grid((static_cast<unsigned>(width_) + block.x - 1) / block.x,
                    (static_cast<unsigned>(height_) + block.y - 1) / block.y);

    GpuTimer timer;
    timer.start();
    raymarchKernel<<<grid, block>>>(volume, transfer, makeKernelParams(params), textureDims(volume), image_.get(),
                                    width_, height_);
    VS_CUDA_CHECK(cudaGetLastError());
    return timer.stop();
}

float Raymarcher::render(cudaTextureObject_t volume, cudaTextureObject_t transfer, const RenderParams& params,
                         std::span<std::uint32_t> pixels) {
    if (pixels.size() != image_.size()) {
        throw std::length_error("Pixel buffer size does not match the render target");
    }
    const float ms = render(volume, transfer, params);
    image_.download(pixels);
    return ms;
}

} // namespace vs::gpu
