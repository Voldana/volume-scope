#pragma once

// Device helpers shared by the in-core and the bricked (streaming) ray marchers.

#include "core/Math.h"
#include "core/TransferFunction.h"
#include "gpu/Raymarcher.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace vs::gpu::detail {

struct KernelParams {
    float3 eye, forward, right, up;
    float3 boxMin, boxMax, background;
    float tanHalfFov, aspect, stepSize, densityScale, brightness;
    int maxSteps;
    int shading;
    float ambient, diffuse, specular, shininess;
};

/// Offset (in voxels) for gradient central differences. Half a voxel keeps every gradient sample
/// inside a brick's one-voxel apron, so bricked and in-core rendering compute identical normals.
constexpr float kGradientOffset = 0.5f;

__host__ __device__ inline float3 operator+(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__host__ __device__ inline float3 operator-(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__host__ __device__ inline float3 operator*(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}
__host__ __device__ inline float3 operator*(float3 a, float3 b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}

__device__ inline float3 normalize3(float3 v) {
    return v * rsqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

__device__ inline bool intersectBox(float3 origin, float3 dir, float3 boxMin, float3 boxMax, float& tNear,
                                    float& tFar) {
    const float3 inv = make_float3(1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z);
    const float3 t0 = (boxMin - origin) * inv;
    const float3 t1 = (boxMax - origin) * inv;
    tNear = fmaxf(fmaxf(fminf(t0.x, t1.x), fminf(t0.y, t1.y)), fminf(t0.z, t1.z));
    tFar = fminf(fminf(fmaxf(t0.x, t1.x), fmaxf(t0.y, t1.y)), fmaxf(t0.z, t1.z));
    return tFar > fmaxf(tNear, 0.0f);
}

/// Primary ray direction through the centre of pixel (px, py).
__device__ inline float3 primaryRay(const KernelParams& p, int px, int py, int width, int height) {
    const float u = ((px + 0.5f) / width * 2.0f - 1.0f) * p.tanHalfFov * p.aspect;
    const float v = (1.0f - (py + 0.5f) / height * 2.0f) * p.tanHalfFov;
    return normalize3(p.forward + p.right * u + p.up * v);
}

/// Transfer-function lookup at texel centres: density 0 -> first entry, density 1 -> last entry.
__device__ inline float4 classify(cudaTextureObject_t transfer, float density) {
    constexpr float kTableSize = static_cast<float>(TransferFunction::kTableSize);
    return tex1D<float4>(transfer, density * ((kTableSize - 1.0f) / kTableSize) + 0.5f / kTableSize);
}

/// Gradient of the density at voxel coordinate v by central differences. `sample(v)` returns the
/// interpolated density at a voxel coordinate.
template <typename Sample> __device__ inline float3 gradientAt(float3 v, const Sample& sample) {
    constexpr float h = kGradientOffset;
    return make_float3(sample(make_float3(v.x + h, v.y, v.z)) - sample(make_float3(v.x - h, v.y, v.z)),
                       sample(make_float3(v.x, v.y + h, v.z)) - sample(make_float3(v.x, v.y - h, v.z)),
                       sample(make_float3(v.x, v.y, v.z + h)) - sample(make_float3(v.x, v.y, v.z - h)));
}

/// Blinn-Phong with a headlight (light at the camera, so the half vector equals the light
/// direction) and two-sided lighting, since volume "surfaces" have no inside or outside.
__device__ inline float4 shade(float4 sample, float3 gradient, float3 dir, const KernelParams& p) {
    const float length2 = gradient.x * gradient.x + gradient.y * gradient.y + gradient.z * gradient.z;
    if (length2 < 1e-6f) {
        return sample; // Homogeneous region: no meaningful normal, keep the unlit colour.
    }
    const float3 n = gradient * rsqrtf(length2);
    const float nDotL = fabsf(n.x * dir.x + n.y * dir.y + n.z * dir.z);
    const float lit = p.ambient + p.diffuse * nDotL;
    const float highlight = p.specular * __powf(nDotL, p.shininess);
    return make_float4(sample.x * lit + highlight, sample.y * lit + highlight, sample.z * lit + highlight, sample.w);
}

/// Front-to-back compositing with opacity correction. Returns false once the ray is opaque.
__device__ inline bool composite(float4 sample, const KernelParams& p, float3& color, float& alpha) {
    const float a = 1.0f - __expf(-sample.w * p.densityScale * p.stepSize);
    const float weight = (1.0f - alpha) * a;
    color = color + make_float3(sample.x, sample.y, sample.z) * weight;
    alpha += weight;
    return alpha <= 0.99f; // Early ray termination.
}

__device__ inline std::uint32_t packRgba(float3 c) {
    const auto channel = [](float v) { return static_cast<std::uint32_t>(__saturatef(v) * 255.0f + 0.5f); };
    return channel(c.x) | (channel(c.y) << 8) | (channel(c.z) << 16) | (255u << 24);
}

__device__ inline std::uint32_t finalColor(const KernelParams& p, float3 color, float alpha) {
    return packRgba(color * p.brightness + p.background * (1.0f - alpha));
}

inline float3 toFloat3(Vec3 v) {
    return make_float3(v.x, v.y, v.z);
}

inline KernelParams makeKernelParams(const RenderParams& r) {
    return KernelParams{toFloat3(r.eye),
                        toFloat3(r.forward),
                        toFloat3(r.right),
                        toFloat3(r.up),
                        toFloat3(r.boxMin),
                        toFloat3(r.boxMax),
                        toFloat3(r.background),
                        r.tanHalfFov,
                        r.aspect,
                        r.stepSize,
                        r.densityScale,
                        r.brightness,
                        r.maxSteps,
                        r.shading ? 1 : 0,
                        r.ambient,
                        r.diffuse,
                        r.specular,
                        r.shininess};
}

} // namespace vs::gpu::detail
