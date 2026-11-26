#include "gpu/BrickAtlas.h"

#include "gpu/CudaCheck.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace vs::gpu {
namespace {

/// One thread per voxel of the batch: reads are coalesced from the linear staging buffer,
/// writes go to the brick's slot in the atlas array through the surface object.
__global__ void scatterBricks(const std::uint16_t* staging, const int* slots, int count, int s, int3 slotGrid,
                              cudaSurfaceObject_t surface) {
    const std::size_t perBrick = static_cast<std::size_t>(s) * s * s;
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= perBrick * static_cast<std::size_t>(count)) {
        return;
    }
    const int k = static_cast<int>(index / perBrick);
    const int local = static_cast<int>(index % perBrick);
    const int lx = local % s;
    const int ly = (local / s) % s;
    const int lz = local / (s * s);

    const int slot = slots[k];
    const int sx = slot % slotGrid.x;
    const int sy = (slot / slotGrid.x) % slotGrid.y;
    const int sz = slot / (slotGrid.x * slotGrid.y);
    // Surface x coordinates are in bytes.
    surf3Dwrite(staging[index], surface, (sx * s + lx) * static_cast<int>(sizeof(std::uint16_t)), sy * s + ly,
                sz * s + lz);
}

/// Smallest slot grid with at least `slots` cells whose axes fit the 3D texture limits,
/// so the atlas wastes (almost) no memory.
Dims chooseSlotGrid(int slots, int storedSize, const int limits[3]) {
    const int maxX = limits[0] / storedSize;
    const int maxY = limits[1] / storedSize;
    const int maxZ = limits[2] / storedSize;
    Dims best{};
    long long bestCells = -1;
    for (int gx = 1; gx <= maxX; ++gx) {
        for (int gy = 1; gy <= maxY; ++gy) {
            const long long layer = static_cast<long long>(gx) * gy;
            const long long gz = (slots + layer - 1) / layer;
            if (gz > maxZ) {
                continue;
            }
            const long long cells = layer * gz;
            const int longest = std::max({gx, gy, static_cast<int>(gz)});
            const int bestLongest = std::max({best.x, best.y, best.z});
            if (bestCells < 0 || cells < bestCells || (cells == bestCells && longest < bestLongest)) {
                best = {gx, gy, static_cast<int>(gz)};
                bestCells = cells;
            }
            if (layer >= slots) {
                break; // Larger gy only adds cells.
            }
        }
    }
    if (bestCells < 0) {
        throw std::invalid_argument("BrickAtlas: " + std::to_string(slots) +
                                    " slots exceed the 3D texture size limit; use a smaller cache");
    }
    return best;
}

} // namespace

BrickAtlas::BrickAtlas(int storedSize, int slotCount, int maxBatch)
    : storedSize_(storedSize), slotCount_(slotCount), maxBatch_(maxBatch) {
    if (storedSize <= 0 || slotCount <= 0 || maxBatch <= 0) {
        throw std::invalid_argument("BrickAtlas: stored size, slot count and batch size must be positive");
    }

    int device = 0;
    VS_CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp properties{};
    VS_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    slotGrid_ = chooseSlotGrid(slotCount, storedSize, properties.maxTexture3D);

    const auto s = static_cast<std::size_t>(storedSize);
    const cudaChannelFormatDesc format = cudaCreateChannelDesc<unsigned short>();
    const cudaExtent extent =
        make_cudaExtent(static_cast<std::size_t>(slotGrid_.x) * s, static_cast<std::size_t>(slotGrid_.y) * s,
                        static_cast<std::size_t>(slotGrid_.z) * s);
    VS_CUDA_CHECK(cudaMalloc3DArray(&array_, &format, extent, cudaArraySurfaceLoadStore));

    try {
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = array_;

        cudaTextureDesc sampling{};
        sampling.addressMode[0] = cudaAddressModeClamp;
        sampling.addressMode[1] = cudaAddressModeClamp;
        sampling.addressMode[2] = cudaAddressModeClamp;
        sampling.filterMode = cudaFilterModeLinear;
        sampling.readMode = cudaReadModeNormalizedFloat; // 16-bit values come back as floats in [0, 1].
        sampling.normalizedCoords = 0;                   // Texel coordinates: slots are addressed directly.
        VS_CUDA_CHECK(cudaCreateTextureObject(&texture_, &resource, &sampling, nullptr));
        VS_CUDA_CHECK(cudaCreateSurfaceObject(&surface_, &resource));

        staging_ = DeviceBuffer<std::uint16_t>(static_cast<std::size_t>(maxBatch) * s * s * s);
        stagingSlots_ = DeviceBuffer<int>(static_cast<std::size_t>(maxBatch));
    } catch (...) {
        release();
        throw;
    }
}

BrickAtlas::~BrickAtlas() {
    release();
}

std::size_t BrickAtlas::sizeBytes() const noexcept {
    const auto s = static_cast<std::size_t>(storedSize_);
    return slotGrid_.voxelCount() * s * s * s * sizeof(std::uint16_t);
}

void BrickAtlas::uploadBatchAsync(std::span<const std::uint16_t> bricks, std::span<const int> slots,
                                  cudaStream_t stream) {
    const auto s = static_cast<std::size_t>(storedSize_);
    const std::size_t perBrick = s * s * s;
    if (slots.empty()) {
        return;
    }
    if (slots.size() > static_cast<std::size_t>(maxBatch_) || bricks.size() != slots.size() * perBrick) {
        throw std::length_error("BrickAtlas::uploadBatchAsync: batch does not match the slots or is too large");
    }
    for (const int slot : slots) {
        if (slot < 0 || slot >= slotCount_) {
            throw std::out_of_range("BrickAtlas: slot index out of range");
        }
    }

    VS_CUDA_CHECK(cudaMemcpyAsync(staging_.get(), bricks.data(), bricks.size_bytes(), cudaMemcpyHostToDevice, stream));
    VS_CUDA_CHECK(
        cudaMemcpyAsync(stagingSlots_.get(), slots.data(), slots.size_bytes(), cudaMemcpyHostToDevice, stream));
    constexpr unsigned kBlock = 256;
    const auto blocks = static_cast<unsigned>((bricks.size() + kBlock - 1) / kBlock);
    scatterBricks<<<blocks, kBlock, 0, stream>>>(staging_.get(), stagingSlots_.get(), static_cast<int>(slots.size()),
                                                 storedSize_, make_int3(slotGrid_.x, slotGrid_.y, slotGrid_.z),
                                                 surface_);
    VS_CUDA_CHECK(cudaGetLastError());
}

void BrickAtlas::download(int slot, std::span<std::uint16_t> out) const {
    const auto s = static_cast<std::size_t>(storedSize_);
    if (slot < 0 || slot >= slotCount_) {
        throw std::out_of_range("BrickAtlas: slot index out of range");
    }
    if (out.size() != s * s * s) {
        throw std::length_error("BrickAtlas::download: output size does not match the brick size");
    }
    const int x = slot % slotGrid_.x;
    const int y = (slot / slotGrid_.x) % slotGrid_.y;
    const int z = slot / (slotGrid_.x * slotGrid_.y);
    cudaMemcpy3DParms copy{};
    copy.srcArray = array_;
    copy.srcPos = make_cudaPos(static_cast<std::size_t>(x) * s, static_cast<std::size_t>(y) * s,
                               static_cast<std::size_t>(z) * s); // Elements, not bytes, for arrays.
    copy.dstPtr = make_cudaPitchedPtr(out.data(), s * sizeof(std::uint16_t), s, s);
    copy.extent = make_cudaExtent(s, s, s);
    copy.kind = cudaMemcpyDeviceToHost;
    VS_CUDA_CHECK(cudaMemcpy3D(&copy));
}

void BrickAtlas::release() noexcept {
    if (surface_ != 0) {
        cudaDestroySurfaceObject(surface_);
        surface_ = 0;
    }
    if (texture_ != 0) {
        cudaDestroyTextureObject(texture_);
        texture_ = 0;
    }
    if (array_ != nullptr) {
        cudaFreeArray(array_);
        array_ = nullptr;
    }
}

} // namespace vs::gpu
