#include "gpu/StreamingRenderer.h"

#include "gpu/CudaCheck.h"
#include "gpu/RayMath.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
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

            // Voxel coordinate -> atlas texel coordinate: shift by the slot origin, the brick origin and
            // the apron. Gradient samples stay within half a voxel, i.e. inside this brick's apron.
            float3 slotOffset = make_float3(0.0f, 0.0f, 0.0f);
            if (entry >= 0) {
                const int sx = entry % b.slotGrid.x;
                const int sy = (entry / b.slotGrid.x) % b.slotGrid.y;
                const int sz = entry / (b.slotGrid.x * b.slotGrid.y);
                slotOffset = make_float3(sx * b.storedSize - bx * b.brickSize + b.apron,
                                         sy * b.storedSize - by * b.brickSize + b.apron,
                                         sz * b.storedSize - bz * b.brickSize + b.apron);
            }
            const auto sample = [&](float3 q) {
                if (entry >= 0) {
                    return tex3D<float>(b.atlas, q.x + slotOffset.x, q.y + slotOffset.y, q.z + slotOffset.z);
                }
                return tex3D<float>(b.preview, q.x * b.previewScale.x, q.y * b.previewScale.y, q.z * b.previewScale.z);
            };

            float4 rgba = classify(transfer, sample(v));
            if (p.shading && rgba.w > 0.0f) {
                rgba = shade(rgba, gradientAt(v, sample), dir, p);
            }
            if (!composite(rgba, p, color, alpha)) {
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
      // Twice the per-frame upload budget: readers can fill one batch while the previous one uploads.
      brickPool_(static_cast<std::size_t>(2 * std::max(config.maxUploadsPerFrame, 1)) * layout_.storedVoxels()),
      stagingSlots_(2 * static_cast<std::size_t>(std::max(config.maxUploadsPerFrame, 1))) {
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
    loader_ = std::make_unique<BrickLoader>(source_, layout_, brickPool_.span(), config_.loaderThreads);
}

StreamingRenderer::~StreamingRenderer() {
    loader_.reset();                            // Stop the readers first.
    cudaStreamSynchronize(uploadStream_.get()); // Copies may still read the pinned pool. Errors ignored.
}

void StreamingRenderer::waitForLoads() {
    loader_->waitIdle();
}

bool StreamingRenderer::settled() const {
    if (converged()) {
        return true;
    }
    return frame_ > 1 && stats_.saturated && stats_.bricksUploaded == 0 && loader_->queuedCount() == 0 &&
           loader_->loadingCount() == 0 && loader_->loadedCount() == 0;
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
    if (loader_) {
        for (const int buffer : buffersInFlight_) {
            loader_->release(buffer); // Its copy has finished: the readers may reuse it.
        }
    }
    buffersInFlight_.clear();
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
    if (pixels.size() != image_.size()) {
        throw std::length_error("Pixel buffer size does not match the render target");
    }
    const float ms = render(transfer, params);
    image_.download(pixels);
    return ms;
}

float StreamingRenderer::render(cudaTextureObject_t transfer, const RenderParams& params) {
    if (image_.size() == 0) {
        throw std::logic_error("StreamingRenderer::resize must be called before render");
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

    // Only the small "bricks touched" list comes back to the host; the image stays on the GPU.
    VS_CUDA_CHECK(cudaMemcpyAsync(usedHost_.get(), used_.get(), used_.sizeBytes(), cudaMemcpyDeviceToHost, stream));
    renderStream_.synchronize();
    stats_.renderMs = renderStop_.elapsedSince(renderStart_);

    ++frame_;
    streamMissingBricks(params);
    return stats_.renderMs;
}

void StreamingRenderer::streamMissingBricks(const RenderParams& params) {
    const auto start = std::chrono::steady_clock::now();
    finishPendingUpload(); // Returns finished buffers to the readers; the pinned page table is reused below.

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
        const Vec3 d = centre - params.eye;
        return dot(d, d);
    };
    std::sort(missing.begin(), missing.end(), [&](int a, int b) { return distance2(a) < distance2(b); });

    // Queue only what the cache can take: if the view needs more bricks than fit, reading the rest would
    // only produce bricks that are thrown away and read again every frame. The new queue replaces last
    // frame's, so requests made stale by camera movement are dropped instead of read.
    const auto available = static_cast<std::size_t>(cache_.availableSlots(frame_));
    stats_.saturated = missing.size() > available;
    loader_->request(std::span<const int>(missing).first(std::min(missing.size(), available)));

    // Upload what the readers have finished, assigning slots (evicting least recently used bricks).
    std::vector<int> slots;
    std::vector<int> buffers;
    int* pageTable = pageTableHost_.get();
    for (const BrickLoader::Loaded& item : loader_->takeLoaded(config_.maxUploadsPerFrame)) {
        const bool needed = empty_[static_cast<std::size_t>(item.brick)] == 0 && !cache_.slotOf(item.brick);
        const auto insertion = needed ? cache_.insert(item.brick, frame_) : std::nullopt;
        if (!insertion) {
            stats_.saturated = stats_.saturated || needed; // Every slot holds a brick this frame needs.
            loader_->release(item.buffer);
            continue;
        }
        if (insertion->evicted) {
            const int evicted = *insertion->evicted;
            pageTable[evicted] = empty_[static_cast<std::size_t>(evicted)] != 0 ? kEmpty : kMissing;
        }
        pageTable[item.brick] = insertion->slot;
        slots.push_back(insertion->slot);
        buffers.push_back(item.buffer);
        buffersInFlight_.push_back(item.buffer);
    }
    stats_.bricksResident = cache_.residentCount();
    stats_.bricksQueued = loader_->queuedCount();
    stats_.bricksLoading = loader_->loadingCount();

    if (!slots.empty()) {
        // Copy asynchronously; the page table goes last on the same stream, so it never points at a
        // slot whose data has not arrived. The next frame waits on uploadStop_.
        cudaStream_t stream = uploadStream_.get();
        uploadStart_.record(stream);
        // Pinned batch description: the slots, then the pool buffer of each brick.
        std::copy(slots.begin(), slots.end(), stagingSlots_.get());
        std::copy(buffers.begin(), buffers.end(), stagingSlots_.get() + slots.size());
        atlas_.uploadBatchAsync(brickPool_.get(), stagingSlots_.span().first(2 * slots.size()), stream);
        VS_CUDA_CHECK(
            cudaMemcpyAsync(pageTable_.get(), pageTable, pageTable_.sizeBytes(), cudaMemcpyHostToDevice, stream));
        uploadStop_.record(stream);
        uploadPending_ = true;

        stats_.bricksUploaded = static_cast<int>(slots.size());
        stats_.bytesUploaded += slots.size() * layout_.storedVoxels() * sizeof(std::uint16_t);
    }
    stats_.hostMs = static_cast<float>(millisecondsSince(start));
}

} // namespace vs::gpu
