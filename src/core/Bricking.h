#pragma once

#include "core/Volume.h"
#include "core/VolumeSource.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vs {

/// Splits a volume into cubic bricks of `brickSize` voxels. Each brick is stored with a
/// one-voxel apron (copied from its neighbours, clamped at the volume edge), so hardware
/// trilinear filtering inside a brick gives the same result as filtering the whole volume.
class BrickLayout {
public:
    static constexpr int kApron = 1;

    BrickLayout() = default;
    BrickLayout(Dims volume, int brickSize);

    [[nodiscard]] Dims volume() const noexcept { return volume_; }
    [[nodiscard]] int brickSize() const noexcept { return brickSize_; }
    /// Number of bricks along each axis (the last brick on an axis may be partial).
    [[nodiscard]] Dims grid() const noexcept { return grid_; }
    [[nodiscard]] int count() const noexcept { return grid_.x * grid_.y * grid_.z; }
    /// Edge length of a stored brick, apron included.
    [[nodiscard]] int storedSize() const noexcept { return brickSize_ + 2 * kApron; }
    [[nodiscard]] std::size_t storedVoxels() const noexcept {
        const auto s = static_cast<std::size_t>(storedSize());
        return s * s * s;
    }

    [[nodiscard]] int index(int bx, int by, int bz) const noexcept { return (bz * grid_.y + by) * grid_.x + bx; }
    /// Brick coordinates of a brick index.
    [[nodiscard]] Dims coords(int index) const noexcept {
        return {index % grid_.x, (index / grid_.x) % grid_.y, index / (grid_.x * grid_.y)};
    }

private:
    Dims volume_{};
    int brickSize_ = 0;
    Dims grid_{};
};

/// Value range of a brick, apron included. Any trilinear sample inside the brick lies in it.
struct BrickRange {
    float min = 0.0f;
    float max = 0.0f;
};

/// Copies one brick (apron included, x fastest) into `out` as 16-bit unsigned normalized values.
/// `out` must hold layout.storedVoxels() values. Thread-safe for distinct `out` buffers.
void extractBrick(const VolumeSource& source, const BrickLayout& layout, int brick, std::span<std::uint16_t> out);

/// Min and max of every brick, apron included. Reads the whole source once, in parallel.
[[nodiscard]] std::vector<BrickRange> computeBrickRanges(const VolumeSource& source, const BrickLayout& layout);

/// Downsampling factor that makes the longest axis at most `maxDim` voxels.
[[nodiscard]] int lodFactor(Dims dims, int maxDim);

/// Box-filtered copy of the source, shrunk by lodFactor(dims, maxDim) along every axis.
/// Shown while full-resolution bricks are still streaming in.
[[nodiscard]] Volume makeLodVolume(const VolumeSource& source, int maxDim);

/// Quantizes a [0, 1] value to 16-bit unsigned normalized (what the GPU brick atlas stores).
[[nodiscard]] inline std::uint16_t toUnorm16(float value) noexcept {
    const float clamped = value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
    return static_cast<std::uint16_t>(clamped * 65535.0f + 0.5f);
}

} // namespace vs
