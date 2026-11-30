#include "gpu/BrickAtlas.h"

#include "gpu/CudaCheck.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace vs::gpu {
namespace {

/// Reads come straight from pinned host memory over PCIe (zero-copy); writes go to each brick's
/// slot in the atlas array through the surface object. `batch` holds the slots, then the pool
/// buffer of each brick. Each thread moves `Width` consecutive voxels: PCIe reads are only efficient
/// when they are wide, so bricks whose size allows it use 16-byte loads (8 voxels per thread).
template <int Width>
__global__ void scatterBricks(const std::uint16_t* pool, const int* batch, int count, int s, int3 slotGrid,
                              cudaSurfaceObject_t surface) {
    const std::size_t perBrick = static_cast<std::size_t>(s) * s * s;
    const std::size_t first = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * Width;
    if (first >= perBrick * static_cast<std::size_t>(count)) {
        return;
    }
    // perBrick is a multiple of Width, so a thread's voxels never straddle two bricks.
    const int k = static_cast<int>(first / perBrick);
    const int local = static_cast<int>(first % perBrick);
    const std::uint16_t* source = pool + static_cast<std::size_t>(batch[count + k]) * perBrick + local;

    std::uint16_t values[Width];
    if constexpr (Width == 8) {
        const uint4 wide = *reinterpret_cast<const uint4*>(source); // One 16-byte PCIe read.
        const unsigned int words[4] = {wide.x, wide.y, wide.z, wide.w};
        for (int i = 0; i < 4; ++i) {
            values[2 * i] = static_cast<std::uint16_t>(words[i] & 0xFFFFu);
            values[2 * i + 1] = static_cast<std::uint16_t>(words[i] >> 16);
        }
    } else {
        values[0] = source[0];
    }

    const int slot = batch[k];
    const int sx = slot % slotGrid.x;
    const int sy = (slot / slotGrid.x) % slotGrid.y;
    const int sz = slot / (slotGrid.x * slotGrid.y);
    for (int i = 0; i < Width; ++i) {
        const int voxel = local + i;
        const int lx = voxel % s;
        const int ly = (voxel / s) % s;
        const int lz = voxel / (s * s);
        // Surface x coordinates are in bytes.
        surf3Dwrite(values[i], surface, (sx * s + lx) * static_cast<int>(sizeof(std::uint16_t)), sy * s + ly,
                    sz * s + lz);
    }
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

        batch_ = DeviceBuffer<int>(2 * static_cast<std::size_t>(maxBatch));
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

void BrickAtlas::uploadBatchAsync(const std::uint16_t* pool, std::span<const int> batch, cudaStream_t stream) {
    const auto s = static_cast<std::size_t>(storedSize_);
    const std::size_t perBrick = s * s * s;
    if (batch.empty()) {
        return;
    }
    const std::size_t count = batch.size() / 2;
    if (batch.size() % 2 != 0 || count > static_cast<std::size_t>(maxBatch_)) {
        throw std::length_error("BrickAtlas::uploadBatchAsync: batch must hold slots and buffers, at most maxBatch");
    }
    for (std::size_t k = 0; k < count; ++k) {
        if (batch[k] < 0 || batch[k] >= slotCount_ || batch[count + k] < 0) {
            throw std::out_of_range("BrickAtlas: slot or buffer index out of range");
        }
    }

    // The kernel reads the pinned pool directly, so a batch is one tiny copy plus one launch,
    // instead of one copy per brick (each cudaMemcpyAsync call costs CPU time on the caller's thread).
    std::uint16_t* devicePool = nullptr;
    VS_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&devicePool), const_cast<std::uint16_t*>(pool), 0));
    VS_CUDA_CHECK(cudaMemcpyAsync(batch_.get(), batch.data(), batch.size_bytes(), cudaMemcpyHostToDevice, stream));
    constexpr unsigned kBlock = 256;
    const int3 grid = make_int3(slotGrid_.x, slotGrid_.y, slotGrid_.z);
    // Wide loads need every brick to start on a 16-byte boundary (pinned allocations are aligned).
    if (perBrick % 8 == 0) {
        const auto blocks = static_cast<unsigned>((count * perBrick / 8 + kBlock - 1) / kBlock);
        scatterBricks<8><<<blocks, kBlock, 0, stream>>>(devicePool, batch_.get(), static_cast<int>(count), storedSize_,
                                                        grid, surface_);
    } else {
        const auto blocks = static_cast<unsigned>((count * perBrick + kBlock - 1) / kBlock);
        scatterBricks<1><<<blocks, kBlock, 0, stream>>>(devicePool, batch_.get(), static_cast<int>(count), storedSize_,
                                                        grid, surface_);
    }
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
