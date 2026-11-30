#pragma once

#include "core/Volume.h"
#include "gpu/DeviceBuffer.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace vs::gpu {

/// One large 3D CUDA array that holds many bricks side by side ("slots"), stored as 16-bit
/// unsigned normalized values. Rendering samples it through a texture object (hardware trilinear
/// filtering, texel coordinates); uploads write it through a surface object.
class BrickAtlas {
public:
    /// `maxBatch` is the largest number of bricks one uploadBatchAsync() call may copy.
    BrickAtlas(int storedSize, int slotCount, int maxBatch = 1);
    ~BrickAtlas();

    BrickAtlas(const BrickAtlas&) = delete;
    BrickAtlas& operator=(const BrickAtlas&) = delete;
    BrickAtlas(BrickAtlas&&) = delete;
    BrickAtlas& operator=(BrickAtlas&&) = delete;

    [[nodiscard]] cudaTextureObject_t handle() const noexcept { return texture_; }
    [[nodiscard]] int storedSize() const noexcept { return storedSize_; }
    [[nodiscard]] int slotCount() const noexcept { return slotCount_; }
    /// Slots along each axis of the atlas (their product can slightly exceed slotCount()).
    [[nodiscard]] Dims slotGrid() const noexcept { return slotGrid_; }
    /// GPU memory used by the atlas itself.
    [[nodiscard]] std::size_t sizeBytes() const noexcept;

    /// Copies bricks into slots asynchronously on `stream`. `pool` is pinned host memory holding
    /// bricks of storedSize^3 values (x fastest) back to back. `batch` holds n slot indices followed by
    /// the n pool buffer indices to copy into them, and must be pinned too. One kernel reads the bricks
    /// straight from the pinned pool (zero-copy over PCIe) and writes them into their slots. Neither
    /// may change until the stream has finished the work.
    void uploadBatchAsync(const std::uint16_t* pool, std::span<const int> batch, cudaStream_t stream);

    /// Reads one slot back (synchronous; used by tests).
    void download(int slot, std::span<std::uint16_t> out) const;

private:
    void release() noexcept;

    cudaArray_t array_ = nullptr;
    cudaTextureObject_t texture_ = 0;
    cudaSurfaceObject_t surface_ = 0;
    int storedSize_ = 0;
    int slotCount_ = 0;
    int maxBatch_ = 0;
    Dims slotGrid_{};
    DeviceBuffer<int> batch_; ///< Slots and pool buffers of the batch being uploaded.
};

} // namespace vs::gpu
