#pragma once

#include "core/Math.h"
#include "core/Volume.h"
#include "gpu/DeviceBuffer.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace vs::gpu {

struct RenderParams {
    Vec3 eye{0.0f, 0.0f, 2.0f};
    Vec3 forward{0.0f, 0.0f, -1.0f};
    Vec3 right{1.0f, 0.0f, 0.0f};
    Vec3 up{0.0f, 1.0f, 0.0f};
    float tanHalfFov = 0.4142f; ///< tan(fov / 2), 45 degrees by default.
    float aspect = 1.0f;

    Vec3 boxMin{-0.5f, -0.5f, -0.5f}; ///< World-space bounds of the volume.
    Vec3 boxMax{0.5f, 0.5f, 0.5f};

    float stepSize = 1.0f / 512.0f; ///< Ray step in world units.
    float densityScale = 50.0f;     ///< Multiplies transfer-function opacity.
    float brightness = 1.0f;
    int maxSteps = 4096;
    Vec3 background{0.06f, 0.06f, 0.08f};

    /// Blinn-Phong lighting from the density gradient (central differences), with a headlight
    /// at the camera. Gradients are only computed for samples that are not fully transparent.
    bool shading = true;
    float ambient = 0.35f;
    float diffuse = 0.75f;
    float specular = 0.3f;
    float shininess = 24.0f;
};

/// Fits the volume's physical extent into a box centred on the origin whose longest side is 1,
/// and sets the step size to `samplesPerVoxel` samples per voxel along the longest axis.
void fitVolume(RenderParams& params, Dims dims, Spacing spacing, float samplesPerVoxel = 1.0f);

/// Front-to-back emission/absorption ray marcher. Renders RGBA8 pixels (row 0 = top) into a
/// device image, which can be displayed straight from the GPU or copied to the host.
class Raymarcher {
public:
    void resize(int width, int height);

    /// Renders into deviceImage() without copying it to the host. `volume` must be a texture backed
    /// by a 3D CUDA array (e.g. VolumeTexture). Returns the kernel time in milliseconds.
    float render(cudaTextureObject_t volume, cudaTextureObject_t transfer, const RenderParams& params);

    /// Same, then copies the image into `pixels`, which must hold width * height values.
    float render(cudaTextureObject_t volume, cudaTextureObject_t transfer, const RenderParams& params,
                 std::span<std::uint32_t> pixels);

    [[nodiscard]] const std::uint32_t* deviceImage() const noexcept { return image_.get(); }
    [[nodiscard]] int width() const noexcept { return width_; }
    [[nodiscard]] int height() const noexcept { return height_; }

private:
    DeviceBuffer<std::uint32_t> image_;
    int width_ = 0;
    int height_ = 0;
};

} // namespace vs::gpu
