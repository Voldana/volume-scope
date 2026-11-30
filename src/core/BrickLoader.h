#pragma once

#include "core/Bricking.h"
#include "core/VolumeSource.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <unordered_set>
#include <vector>

namespace vs {

/// Reads bricks on worker threads, so slow storage never stalls the render thread.
///
/// The caller provides a pool of brick-sized buffers (typically pinned memory, so finished bricks can
/// be copied to the GPU asynchronously). Workers take the highest-priority requested brick and a free
/// buffer, convert the brick into it, and publish it as loaded. The render thread takes loaded bricks,
/// uploads them and releases each buffer once its copy has finished.
///
/// Each frame, request() replaces the queue with the bricks the current view still needs, nearest
/// first, so stale requests from a previous camera position are dropped instead of read.
class BrickLoader {
public:
    struct Loaded {
        int brick = -1;
        int buffer = -1; ///< Index into the pool; owned by the caller until release().
    };

    /// `pool` holds `pool.size() / layout.storedVoxels()` buffers. `threads` <= 0 picks one per
    /// hardware thread minus two (at least one). The pool must outlive the loader.
    BrickLoader(std::shared_ptr<const VolumeSource> source, const BrickLayout& layout, std::span<std::uint16_t> pool,
                int threads = 0);
    ~BrickLoader();

    BrickLoader(const BrickLoader&) = delete;
    BrickLoader& operator=(const BrickLoader&) = delete;

    /// Replaces the queue of bricks waiting to be read, in priority order. Bricks that are already
    /// being read, or loaded but not taken yet, are not queued twice.
    void request(std::span<const int> bricks);

    /// Removes up to `max` loaded bricks, oldest first.
    [[nodiscard]] std::vector<Loaded> takeLoaded(int max);

    /// Returns a buffer from takeLoaded() to the pool.
    void release(int buffer);

    /// Blocks until nothing is queued or being read (loaded bricks may still wait to be taken).
    void waitIdle();

    [[nodiscard]] std::span<const std::uint16_t> buffer(int index) const;
    [[nodiscard]] int bufferCount() const noexcept { return bufferCount_; }
    [[nodiscard]] int threadCount() const noexcept { return static_cast<int>(workers_.size()); }
    [[nodiscard]] int queuedCount() const;
    [[nodiscard]] int loadingCount() const;
    [[nodiscard]] int loadedCount() const;

private:
    void work(std::stop_token stop);

    std::shared_ptr<const VolumeSource> source_;
    BrickLayout layout_;
    std::span<std::uint16_t> pool_;
    int bufferCount_ = 0;

    mutable std::mutex mutex_;
    std::condition_variable_any workAvailable_; ///< A request and a free buffer are both available.
    std::condition_variable idle_;              ///< Signalled whenever a worker finishes a brick.
    std::deque<int> queue_;
    std::unordered_set<int> pending_; ///< Queued, being read, or loaded but not taken.
    std::vector<int> freeBuffers_;
    std::vector<Loaded> loaded_;
    int loading_ = 0;

    std::vector<std::jthread> workers_; ///< Last member: workers stop before the rest is destroyed.
};

} // namespace vs
