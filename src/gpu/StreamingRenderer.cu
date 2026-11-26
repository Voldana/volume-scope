#include "gpu/StreamingRenderer.h"

#include "core/Parallel.h"
#include "gpu/CudaCheck.h"
#include "gpu/RayMath.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace vs::gpu {
namespace {

using namespace detail;

struct BrickParams {
    int3 volume;    ///< Volume size in voxels.
    int3 grid;      ///< Bricks per axis.
    int3 slotGrid;  ///< Atlas slots per axis.
    int brickSize;  ///< Voxels per brick edge, apron excluded.
    int storedSize; ///< Voxels per stored brick edge, apron included.
    int apron;
    float3 previewScale; ///< Voxel coordinate -> preview texture coordinate.
    const int* pageTable;
    std::uint8_t* used;
    cudaTextureObject_t atlas;
    cudaTextureObject_t preview;
};

__global__ void brickedRaymarchKernel(cudaTextureObject_t transfer, KernelParams p, BrickParams b, std::uint32_t* image,
                                      int width, int height) {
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
        // World position -> voxel coordinate in [0, volume]; voxel i has its centre at i + 0.5.
        const float3 toVoxel = make_float3(b.volume.x / extent.x, b.volume.y / extent.y, b.volume.z / extent.z);
        const float3 toWorld = make_float3(extent.x / b.volume.x, extent.y / b.volume.y, extent.z / b.volume.z);
        const float tStart = fmaxf(tNear, 0.0f);
        float t = tStart;
        int step = 0;
        int lastBrick = -1;

        while (step < p.maxSteps && t < tFar) {
            const float3 v = (p.eye + dir * t - p.boxMin) * toVoxel;
            const int bx = min(max(static_cast<int>(v.x) / b.brickSize, 0), b.grid.x - 1);
            const int by = min(max(static_cast<int>(v.y) / b.brickSize, 0), b.grid.y - 1);
            const int bz = min(max(static_cast<int>(v.z) / b.brickSize, 0), b.grid.z - 1);
            const int brick = (bz * b.grid.y + by) * b.grid.x + bx;
            const int entry = b.pageTable[brick];

            if (brick != lastBrick) {
                lastBrick = brick;
                if (entry != StreamingRenderer::kEmpty) {
                    b.used[brick] = 1; // Benign race: every writer stores the same value.
                }
            }

            if (entry == StreamingRenderer::kEmpty) {
                // Nothing visible in this brick: jump to where the ray leaves it, staying on the same
                // sample lattice as the in-core renderer so results match where data is present.
                const float3 lo =
                    make_float3(bx * b.brickSize, by * b.brickSize, bz * b.brickSize) * toWorld + p.boxMin;
                const float3 hi =
                    make_float3(min((bx + 1) * b.brickSize, b.volume.x), min((by + 1) * b.brickSize, b.volume.y),
                                min((bz + 1) * b.brickSize, b.volume.z)) *
                        toWorld +
                    p.boxMin;
                float exitNear = 0.0f;
                float exitFar = 0.0f;
                (void)intersectBox(p.eye, dir, lo, hi, exitNear, exitFar);
                const int next = static_cast<int>(ceilf((exitFar - tStart) / p.stepSize));
                step = max(next, step + 1);
                t = tStart + static_cast<float>(step) * p.stepSize;
                continue;
            }

            float density = 0.0f;
            if (entry >= 0) {
                const int sx = entry % b.slotGrid.x;
                const int sy = (entry / b.slotGrid.x) % b.slotGrid.y;
                const int sz = entry / (b.slotGrid.x * b.slotGrid.y);
                // Texel coordinate inside the slot: shift by the brick origin, then by the apron.
                density = tex3D<float>(b.atlas, sx * b.storedSize + v.x - bx * b.brickSize + b.apron,
                                       sy * b.storedSize + v.y - by * b.brickSize + b.apron,
                                       sz * b.storedSize + v.z - bz * b.brickSize + b.apron);
            } else {
                density =
                    tex3D<float>(b.preview, v.x * b.previewScale.x, v.y * b.previewScale.y, v.z * b.previewScale.z);
            }

            if (!composite(classify(transfer, density), p, color, alpha)) {
                break;
            }
            ++step;
            t = tStart + static_cast<float>(step) * p.stepSize;
        }
    }
    image[py * width + px] = finalColor(p, color, alpha);
}

int slotCountFor(const StreamingConfig& config, const BrickLayout& layout) {
    const std::size_t brickBytes = layout.storedVoxels() * sizeof(std::uint16_t);
    const std::size_t slots = std::max<std::size_t>(1, config.cacheBytes / brickBytes);
    // No point in more slots than bricks.
    return static_cast<int>(std::min<std::size_t>(slots, static_cast<std::size_t>(layout.count())));
}

int3 toInt3(Dims d) {
    return make_int3(d.x, d.y, d.z);
}

double millisecondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

StreamingRenderer::StreamingRenderer(std::shared_ptr<const VolumeSource> source, const TransferFunction& transfer,
                                     StreamingConfig config)
    : source_(std::move(source)), config_(config), layout_(source_ ? source_->dims() : Dims{}, config.brickSize),
      cache_(slotCountFor(config_, layout_)),
      atlas_(layout_.storedSize(), cache_.slotCount(), std::max(config.maxUploadsPerFrame, 1)),
      pageTable_(static_cast<std::size_t>(layout_.count())), pageTableHost_(static_cast<std::size_t>(layout_.count())),
      used_(static_cast<std::size_t>(layout_.count())), usedHost_(static_cast<std::size_t>(layout_.count())),
      staging_(static_cast<std::size_t>(std::max(config.maxUploadsPerFrame, 1)) * layout_.storedVoxels()),
      stagingSlots_(static_cast<std::size_t>(std::max(config.maxUploadsPerFrame, 1))) {
    if (config_.maxUploadsPerFrame < 1) {
        throw std::invalid_argument("StreamingConfig::maxUploadsPerFrame must be at least 1");
    }

    // One pass over the data: value range per brick (for empty-space skipping) and a small preview.
    const auto start = std::chrono::steady_clock::now();
    ranges_ = computeBrickRanges(*source_, layout_);
    const Volume preview = makeLodVolume(*source_, config_.previewMaxDim);
    stats_.indexBuildMs = static_cast<float>(millisecondsSince(start));

    preview_ = VolumeTexture(preview);
    const int factor = lodFactor(source_->dims(), config_.previewMaxDim);
    const Dims p = preview.dims();
    previewScale_ = {1.0f / static_cast<float>(factor * p.x), 1.0f / static_cast<float>(factor * p.y),
                     1.0f / static_cast<float>(factor * p.z)};

    stats_.bricksTotal = layout_.count();
    stats_.slotCount = cache_.slotCount();
    stats_.cacheBytes = atlas_.sizeBytes();
    stats_.sourceBytes = source_->storedBytes();
    setTransferFunction(transfer);
}

void StreamingRenderer::resize(int width, int height) {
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

int StreamingRenderer::pageEntry(int brick) const {
    if (empty_[static_cast<std::size_t>(brick)] != 0) {
        return kEmpty;
    }
    const auto slot = cache_.slotOf(brick);
    return slot ? *slot : kMissing;
}

void StreamingRenderer::finishPendingUpload() {
    if (uploadPending_) {
        uploadStop_.synchronize();
        stats_.uploadMs = uploadStop_.elapsedSince(uploadStart_);
        uploadPending_ = false;
    }
}

void StreamingRenderer::setTransferFunction(const TransferFunction& transfer) {
    finishPendingUpload(); // The pinned page table may still be in flight.
    empty_.assign(static_cast<std::size_t>(layout_.count()), 0);
    int emptyCount = 0;
    for (int brick = 0; brick < layout_.count(); ++brick) {
        const BrickRange& range = ranges_[static_cast<std::size_t>(brick)];
        if (transfer.maxOpacity(range.min, range.max) <= 0.0f) {
            empty_[static_cast<std::size_t>(brick)] = 1;
            ++emptyCount;
        }
    }
    for (int brick = 0; brick < layout_.count(); ++brick) {
        pageTableHost_.get()[brick] = pageEntry(brick);
    }
    stats_.bricksEmpty = emptyCount;

    uploadStart_.record(uploadStream_.get());
    VS_CUDA_CHECK(cudaMemcpyAsync(pageTable_.get(), pageTableHost_.get(), pageTable_.sizeBytes(),
                                  cudaMemcpyHostToDevice, uploadStream_.get()));
    uploadStop_.record(uploadStream_.get());
    uploadPending_ = true;
}

float StreamingRenderer::render(cudaTextureObject_t transfer, const RenderParams& params,
                                std::span<std::uint32_t> pixels) {
    if (image_.size() == 0) {
        throw std::logic_error("StreamingRenderer::resize must be called before render");
    }
    if (pixels.size() != image_.size()) {
        throw std::length_error("Pixel buffer size does not match the render target");
    }

    cudaStream_t stream = renderStream_.get();
    // The frame must see every brick and page-table update issued so far.
    VS_CUDA_CHECK(cudaStreamWaitEvent(stream, uploadStop_.get(), 0));
    VS_CUDA_CHECK(cudaMemsetAsync(used_.get(), 0, used_.sizeBytes(), stream));

    const Dims slotGrid = atlas_.slotGrid();
    const BrickParams brickParams{toInt3(layout_.volume()), toInt3(layout_.grid()), toInt3(slotGrid),
                                  layout_.brickSize(),      layout_.storedSize(),   BrickLayout::kApron,
                                  toFloat3(previewScale_),  pageTable_.get(),       used_.get(),
                                  atlas_.handle(),          preview_.handle()};

    const dim3 block(16, 16);
    const dim3 grid((static_cast<unsigned>(width_) + block.x - 1) / block.x,
                    (static_cast<unsigned>(height_) + block.y - 1) / block.y);
    renderStart_.record(stream);
    brickedRaymarchKernel<<<grid, block, 0, stream>>>(transfer, makeKernelParams(params), brickParams, image_.get(),
                                                      width_, height_);
    VS_CUDA_CHECK(cudaGetLastError());
    renderStop_.record(stream);

    VS_CUDA_CHECK(cudaMemcpyAsync(pixels.data(), image_.get(), image_.sizeBytes(), cudaMemcpyDeviceToHost, stream));
    VS_CUDA_CHECK(cudaMemcpyAsync(usedHost_.get(), used_.get(), used_.sizeBytes(), cudaMemcpyDeviceToHost, stream));
    renderStream_.synchronize();
    stats_.renderMs = renderStop_.elapsedSince(renderStart_);

    ++frame_;
    streamMissingBricks(params.eye, params);
    return stats_.renderMs;
}

void StreamingRenderer::streamMissingBricks(Vec3 eye, const RenderParams& params) {
    finishPendingUpload(); // Staging memory and the pinned page table are reused below.

    // Feedback: refresh the LRU order of resident bricks, collect the missing ones.
    std::vector<int> missing;
    const std::uint8_t* used = usedHost_.get();
    for (int brick = 0; brick < layout_.count(); ++brick) {
        if (used[brick] == 0) {
            continue;
        }
        if (cache_.slotOf(brick)) {
            cache_.touch(brick, frame_);
        } else {
            missing.push_back(brick);
        }
    }
    stats_.bricksMissing = static_cast<int>(missing.size());
    stats_.bricksUploaded = 0;
    stats_.saturated = false;

    // Nearest bricks first: they are the most likely to be visible and cover the most pixels.
    const Dims dims = layout_.volume();
    const Vec3 extent = params.boxMax - params.boxMin;
    const auto distance2 = [&](int brick) {
        const Dims b = layout_.coords(brick);
        const float size = static_cast<float>(layout_.brickSize());
        const Vec3 centre{
            params.boxMin.x + (static_cast<float>(b.x) + 0.5f) * size * extent.x / static_cast<float>(dims.x),
            params.boxMin.y + (static_cast<float>(b.y) + 0.5f) * size * extent.y / static_cast<float>(dims.y),
            params.boxMin.z + (static_cast<float>(b.z) + 0.5f) * size * extent.z / static_cast<float>(dims.z)};
        const Vec3 d = centre - eye;
        return dot(d, d);
    };
    std::sort(missing.begin(), missing.end(), [&](int a, int b) { return distance2(a) < distance2(b); });

    // Assign slots (evicting least recently used bricks) and update the host page table.
    struct Upload {
        int brick;
        int slot;
    };
    std::vector<Upload> batch;
    int* pageTable = pageTableHost_.get();
    for (const int brick : missing) {
        if (static_cast<int>(batch.size()) >= config_.maxUploadsPerFrame) {
            break;
        }
        const auto insertion = cache_.insert(brick, frame_);
        if (!insertion) {
            stats_.saturated = true; // Every slot holds a brick this frame needs.
            break;
        }
        if (insertion->evicted) {
            const int evicted = *insertion->evicted;
            pageTable[evicted] = empty_[static_cast<std::size_t>(evicted)] != 0 ? kEmpty : kMissing;
        }
        pageTable[brick] = insertion->slot;
        batch.push_back({brick, insertion->slot});
    }
    stats_.bricksResident = cache_.residentCount();
    if (batch.empty()) {
        return;
    }

    // Read and convert the bricks on all CPU threads, straight into pinned staging memory.
    const auto start = std::chrono::steady_clock::now();
    const std::size_t voxels = layout_.storedVoxels();
    parallelFor(static_cast<int>(batch.size()), [&](int begin, int end) {
        for (int k = begin; k < end; ++k) {
            extractBrick(*source_, layout_, batch[static_cast<std::size_t>(k)].brick,
                         staging_.span().subspan(static_cast<std::size_t>(k) * voxels, voxels));
        }
    });
    stats_.prepareMs = static_cast<float>(millisecondsSince(start));

    // Copy asynchronously (one bulk copy plus a scatter kernel). The page table goes last on the same
    // stream, so it never points at a slot whose data has not arrived. The next frame waits on uploadStop_.
    for (std::size_t k = 0; k < batch.size(); ++k) {
        stagingSlots_.get()[k] = batch[k].slot;
    }
    cudaStream_t stream = uploadStream_.get();
    uploadStart_.record(stream);
    atlas_.uploadBatchAsync(staging_.span().first(batch.size() * voxels), stagingSlots_.span().first(batch.size()),
                            stream);
    VS_CUDA_CHECK(cudaMemcpyAsync(pageTable_.get(), pageTable, pageTable_.sizeBytes(), cudaMemcpyHostToDevice, stream));
    uploadStop_.record(stream);
    uploadPending_ = true;

    stats_.bricksUploaded = static_cast<int>(batch.size());
    stats_.bytesUploaded += batch.size() * voxels * sizeof(std::uint16_t);
}

} // namespace vs::gpu
