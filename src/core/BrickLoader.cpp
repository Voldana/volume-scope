#include "core/BrickLoader.h"

#include <algorithm>
#include <stdexcept>

namespace vs {

BrickLoader::BrickLoader(std::shared_ptr<const VolumeSource> source, const BrickLayout& layout,
                         std::span<std::uint16_t> pool, int threads)
    : source_(std::move(source)), layout_(layout), pool_(pool) {
    if (!source_) {
        throw std::invalid_argument("BrickLoader needs a source");
    }
    bufferCount_ = static_cast<int>(pool_.size() / layout_.storedVoxels());
    if (bufferCount_ < 1) {
        throw std::invalid_argument("BrickLoader: the pool must hold at least one brick");
    }
    for (int i = bufferCount_ - 1; i >= 0; --i) {
        freeBuffers_.push_back(i);
    }

    if (threads <= 0) {
        threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()) - 2);
    }
    workers_.reserve(static_cast<std::size_t>(threads));
    for (int i = 0; i < threads; ++i) {
        workers_.emplace_back([this](std::stop_token stop) { work(stop); });
    }
}

BrickLoader::~BrickLoader() {
    for (auto& worker : workers_) {
        worker.request_stop(); // condition_variable_any wakes up on a stop request.
    }
    workers_.clear(); // Joins.
}

void BrickLoader::request(std::span<const int> bricks) {
    {
        const std::lock_guard lock(mutex_);
        for (const int brick : queue_) {
            pending_.erase(brick); // Not started yet: forget it unless it is requested again below.
        }
        queue_.clear();
        for (const int brick : bricks) {
            if (brick < 0 || brick >= layout_.count()) {
                throw std::out_of_range("BrickLoader::request: brick index out of range");
            }
            if (pending_.insert(brick).second) {
                queue_.push_back(brick);
            }
        }
    }
    workAvailable_.notify_all();
}

std::vector<BrickLoader::Loaded> BrickLoader::takeLoaded(int max) {
    const std::lock_guard lock(mutex_);
    const auto count = static_cast<std::size_t>(std::clamp(max, 0, static_cast<int>(loaded_.size())));
    std::vector<Loaded> taken(loaded_.begin(), loaded_.begin() + static_cast<std::ptrdiff_t>(count));
    loaded_.erase(loaded_.begin(), loaded_.begin() + static_cast<std::ptrdiff_t>(count));
    for (const Loaded& item : taken) {
        pending_.erase(item.brick);
    }
    return taken;
}

void BrickLoader::release(int buffer) {
    if (buffer < 0 || buffer >= bufferCount_) {
        throw std::out_of_range("BrickLoader::release: buffer index out of range");
    }
    {
        const std::lock_guard lock(mutex_);
        freeBuffers_.push_back(buffer);
    }
    workAvailable_.notify_one();
}

void BrickLoader::waitIdle() {
    std::unique_lock lock(mutex_);
    // If every buffer is loaded and waiting to be taken, workers cannot progress: do not wait for them.
    idle_.wait(lock, [&] { return loading_ == 0 && (queue_.empty() || freeBuffers_.empty()); });
}

std::span<const std::uint16_t> BrickLoader::buffer(int index) const {
    if (index < 0 || index >= bufferCount_) {
        throw std::out_of_range("BrickLoader::buffer: index out of range");
    }
    return pool_.subspan(static_cast<std::size_t>(index) * layout_.storedVoxels(), layout_.storedVoxels());
}

int BrickLoader::queuedCount() const {
    const std::lock_guard lock(mutex_);
    return static_cast<int>(queue_.size());
}

int BrickLoader::loadingCount() const {
    const std::lock_guard lock(mutex_);
    return loading_;
}

int BrickLoader::loadedCount() const {
    const std::lock_guard lock(mutex_);
    return static_cast<int>(loaded_.size());
}

void BrickLoader::work(std::stop_token stop) {
    std::unique_lock lock(mutex_);
    while (true) {
        if (!workAvailable_.wait(lock, stop, [&] { return !queue_.empty() && !freeBuffers_.empty(); })) {
            return; // Stop requested.
        }
        const int brick = queue_.front();
        queue_.pop_front();
        const int buffer = freeBuffers_.back();
        freeBuffers_.pop_back();
        ++loading_;

        lock.unlock();
        // The slow part (file reads and conversion) runs without the lock. extractBrick only throws
        // for invalid arguments, which request() already rejected.
        const auto out =
            pool_.subspan(static_cast<std::size_t>(buffer) * layout_.storedVoxels(), layout_.storedVoxels());
        extractBrick(*source_, layout_, brick, out);
        lock.lock();

        --loading_;
        loaded_.push_back({brick, buffer});
        idle_.notify_all();
    }
}

} // namespace vs
