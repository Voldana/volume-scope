#pragma once

#include "core/BrickCache.h"
#include "core/BrickLoader.h"
#include "core/Bricking.h"
#include "core/TransferFunction.h"
#include "core/VolumeSource.h"
#include "gpu/BrickAtlas.h"
#include "gpu/CudaHandles.h"
#include "gpu/DeviceBuffer.h"
#include "gpu/Raymarcher.h"
#include "gpu/VolumeTexture.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace vs::gpu {

struct StreamingConfig {
    std::size_t cacheBytes = std::size_t{256} << 20; ///< GPU memory for full-resolution bricks.
    int brickSize = 32;                              ///< Voxels per brick edge (apron not included).
    int maxUploadsPerFrame = 256;                    ///< Bricks streamed in after each frame.
    int previewMaxDim = 128;                         ///< Longest axis of the low-resolution preview.
    int loaderThreads = 0;                           ///< Background brick readers; 0 = automatic.
};

struct StreamingStats {
    int bricksTotal = 0;
    int bricksEmpty = 0;    ///< Invisible under the current transfer function: never loaded, skipped by rays.
    int bricksResident = 0; ///< Full-resolution bricks on the GPU.
    int slotCount = 0;
    int bricksMissing = 0;           ///< Needed by the last frame but not resident (drawn from the preview).
    int bricksUploaded = 0;          ///< Streamed in after the last frame.
    bool saturated = false;          ///< The view needs more bricks than the cache can hold.
    float renderMs = 0.0f;           ///< GPU time of the last frame's kernel.
    float hostMs = 0.0f;             ///< Render-thread CPU time spent on streaming in the last frame.
    int bricksQueued = 0;            ///< Waiting for a background reader.
    int bricksLoading = 0;           ///< Being read by a background reader right now.
    float uploadMs = 0.0f;           ///< GPU time of the last completed batch of copies.
    std::uint64_t bytesUploaded = 0; ///< Total since the renderer was created.
    float indexBuildMs = 0.0f;       ///< Brick value ranges and preview, computed once at start-up.
    std::size_t cacheBytes = 0;
    std::size_t sourceBytes = 0;
};

/// Out-of-core volume renderer. The volume is split into bricks; only the bricks that rays
/// actually reach are streamed to the GPU into a fixed-size brick cache (LRU eviction).
///
/// Each frame:
///  1. The ray marcher looks up every sample's brick in a page table. Resident bricks are sampled
///     from the brick atlas, missing ones from a low-resolution preview, and bricks that are invisible
///     under the transfer function are skipped in one step (empty-space skipping).
///  2. The kernel marks the bricks it touched. The host reads that list back, refreshes the LRU order,
///     and sorts the missing bricks by distance to the camera.
///  3. Missing bricks are queued for a pool of background reader threads (BrickLoader), which convert
///     them into pinned buffers. The render thread never reads the file: it only takes finished bricks,
///     copies them to the atlas asynchronously on a separate CUDA stream, and returns each buffer once
///     its copy is done. The next frame waits on that stream's event.
class StreamingRenderer {
public:
    StreamingRenderer(std::shared_ptr<const VolumeSource> source, const TransferFunction& transfer,
                      StreamingConfig config = {});
    ~StreamingRenderer();

    StreamingRenderer(const StreamingRenderer&) = delete;
    StreamingRenderer& operator=(const StreamingRenderer&) = delete;

    void resize(int width, int height);

    /// Call whenever the transfer function changes: it decides which bricks are empty.
    void setTransferFunction(const TransferFunction& transfer);

    /// Renders one frame into deviceImage() with whatever is resident, queues the missing bricks and
    /// uploads the ones the background readers have finished. `transfer` must be the texture of the
    /// transfer function last passed to setTransferFunction. Returns the kernel time in milliseconds.
    float render(cudaTextureObject_t transfer, const RenderParams& params);

    /// Same, then copies the image into `pixels` (width * height values).
    float render(cudaTextureObject_t transfer, const RenderParams& params, std::span<std::uint32_t> pixels);

    /// Blocks until the background readers have finished every queued brick. Useful for headless
    /// renders and tests that want each frame to get as many bricks as possible.
    void waitForLoads();

    [[nodiscard]] const std::uint32_t* deviceImage() const noexcept { return image_.get(); }

    /// True when the last frame was drawn entirely from full-resolution bricks.
    [[nodiscard]] bool converged() const noexcept { return frame_ > 0 && stats_.bricksMissing == 0; }
    /// True when streaming has nothing left to do for this view: either converged, or the cache is
    /// full and no brick is queued, being read, waiting to be uploaded, or was uploaded last frame.
    [[nodiscard]] bool settled() const;
    [[nodiscard]] const StreamingStats& stats() const noexcept { return stats_; }
    [[nodiscard]] const BrickLayout& layout() const noexcept { return layout_; }
    [[nodiscard]] const BrickCache& cache() const noexcept { return cache_; }
    [[nodiscard]] const BrickAtlas& atlas() const noexcept { return atlas_; }
    [[nodiscard]] const VolumeSource& source() const noexcept { return *source_; }
    [[nodiscard]] int width() const noexcept { return width_; }
    [[nodiscard]] int height() const noexcept { return height_; }

    static constexpr int kMissing = -1; ///< Page-table value: not resident, sample the preview.
    static constexpr int kEmpty = -2;   ///< Page-table value: invisible, skip the whole brick.

private:
    void finishPendingUpload();
    void streamMissingBricks(const RenderParams& params);
    [[nodiscard]] int pageEntry(int brick) const;

    std::shared_ptr<const VolumeSource> source_;
    StreamingConfig config_;
    BrickLayout layout_;
    std::vector<BrickRange> ranges_;
    std::vector<std::uint8_t> empty_;
    BrickCache cache_;
    BrickAtlas atlas_;
    VolumeTexture preview_;
    Vec3 previewScale_{};

    DeviceBuffer<int> pageTable_;
    PinnedBuffer<int> pageTableHost_;
    DeviceBuffer<std::uint8_t> used_;
    PinnedBuffer<std::uint8_t> usedHost_;
    PinnedBuffer<std::uint16_t> brickPool_; ///< Buffers the background readers fill.
    PinnedBuffer<int> stagingSlots_;
    std::vector<int> buffersInFlight_; ///< Pool buffers whose upload has not finished yet.
    DeviceBuffer<std::uint32_t> image_;
    int width_ = 0;
    int height_ = 0;

    CudaStream renderStream_;
    CudaStream uploadStream_;
    CudaEvent renderStart_;
    CudaEvent renderStop_;
    CudaEvent uploadStart_;
    CudaEvent uploadStop_;
    bool uploadPending_ = false;

    long long frame_ = 0;
    StreamingStats stats_;

    // Declared after the pool it writes into, so its threads stop before the pool is freed.
    std::unique_ptr<BrickLoader> loader_;
};

} // namespace vs::gpu
