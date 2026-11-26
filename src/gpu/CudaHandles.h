#pragma once

#include "gpu/CudaCheck.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <span>
#include <utility>

namespace vs::gpu {

/// Page-locked host memory. Copies from it can run asynchronously and at full PCIe speed,
/// unlike copies from ordinary (pageable) memory. Move-only.
template <typename T> class PinnedBuffer {
public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(std::size_t count) : count_(count) {
        if (count_ > 0) {
            VS_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&data_), count_ * sizeof(T)));
        }
    }
    ~PinnedBuffer() { reset(); }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), count_(std::exchange(other.count_, 0)) {}
    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    void reset() noexcept {
        if (data_ != nullptr) {
            cudaFreeHost(data_);
        }
        data_ = nullptr;
        count_ = 0;
    }

    [[nodiscard]] T* get() noexcept { return data_; }
    [[nodiscard]] const T* get() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::span<T> span() noexcept { return {data_, count_}; }
    [[nodiscard]] std::span<const T> span() const noexcept { return {data_, count_}; }

private:
    T* data_ = nullptr;
    std::size_t count_ = 0;
};

/// Non-blocking CUDA stream. Work on it can overlap work on other streams.
class CudaStream {
public:
    CudaStream() { VS_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
    ~CudaStream() { cudaStreamDestroy(stream_); }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }
    void synchronize() const { VS_CUDA_CHECK(cudaStreamSynchronize(stream_)); }

private:
    cudaStream_t stream_ = nullptr;
};

/// CUDA event, with timing enabled so it can also measure GPU time between two events.
class CudaEvent {
public:
    CudaEvent() { VS_CUDA_CHECK(cudaEventCreate(&event_)); }
    ~CudaEvent() { cudaEventDestroy(event_); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }
    void record(cudaStream_t stream) { VS_CUDA_CHECK(cudaEventRecord(event_, stream)); }
    void synchronize() const { VS_CUDA_CHECK(cudaEventSynchronize(event_)); }

    /// Milliseconds from `start` to this event. Both must have completed.
    [[nodiscard]] float elapsedSince(const CudaEvent& start) const {
        float ms = 0.0f;
        VS_CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, event_));
        return ms;
    }

private:
    cudaEvent_t event_ = nullptr;
};

} // namespace vs::gpu
