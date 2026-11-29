#pragma once

#include "core/Volume.h"
#include "core/VolumeSource.h"

#include <cstdint>
#include <vector>

namespace vs {

/// Plane of a 2D slice, named after the axis it is perpendicular to.
enum class SliceAxis {
    X, ///< Sagittal: the y-z plane.
    Y, ///< Coronal: the x-z plane.
    Z, ///< Axial: the x-y plane.
};

/// A 2D cut through a volume. Row 0 is the top of the image, i.e. the largest coordinate along
/// the vertical axis (y for axial slices, z for the other two).
struct Slice {
    int width = 0;
    int height = 0;
    std::vector<float> values; ///< width * height values in [0, 1], row-major.

    [[nodiscard]] float at(int column, int row) const noexcept {
        return values[static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                      static_cast<std::size_t>(column)];
    }
};

/// Number of slices along an axis.
[[nodiscard]] int sliceCount(Dims dims, SliceAxis axis) noexcept;

/// Extracts slice `index` (0 <= index < sliceCount) from an in-memory volume.
[[nodiscard]] Slice extractSlice(const Volume& volume, SliceAxis axis, int index);

/// Same, from any source. With a memory-mapped file only the voxels of the slice are read.
[[nodiscard]] Slice extractSlice(const VolumeSource& source, SliceAxis axis, int index);

/// Grayscale RGBA8 pixels (alpha 255) with a display window: `low` maps to black, `high` to white.
[[nodiscard]] std::vector<std::uint32_t> toGrayscaleRgba(const Slice& slice, float low = 0.0f, float high = 1.0f);

} // namespace vs
