#include "core/Slice.h"

#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>

namespace vs {
namespace {

/// Shared by both overloads. `readRow(x0, y, z, out)` fills `out` with voxels of one row.
template <typename ReadRow> Slice extract(Dims dims, SliceAxis axis, int index, ReadRow&& readRow) {
    const int count = sliceCount(dims, axis);
    if (index < 0 || index >= count) {
        throw std::out_of_range("extractSlice: index " + std::to_string(index) + " is outside [0, " +
                                std::to_string(count) + ")");
    }

    Slice slice;
    switch (axis) {
    case SliceAxis::Z: // Axial: x across, y up.
        slice.width = dims.x;
        slice.height = dims.y;
        break;
    case SliceAxis::Y: // Coronal: x across, z up.
        slice.width = dims.x;
        slice.height = dims.z;
        break;
    case SliceAxis::X: // Sagittal: y across, z up.
        slice.width = dims.y;
        slice.height = dims.z;
        break;
    }
    slice.values.resize(static_cast<std::size_t>(slice.width) * static_cast<std::size_t>(slice.height));
    const auto rowSpan = [&](int row) {
        return std::span<float>(slice.values)
            .subspan(static_cast<std::size_t>(row) * static_cast<std::size_t>(slice.width),
                     static_cast<std::size_t>(slice.width));
    };

    if (axis == SliceAxis::X) {
        // Each output pixel is one voxel of a different row: read single voxels.
        for (int row = 0; row < slice.height; ++row) {
            const int z = slice.height - 1 - row;
            const auto out = rowSpan(row);
            for (int y = 0; y < dims.y; ++y) {
                readRow(index, y, z, out.subspan(static_cast<std::size_t>(y), 1));
            }
        }
    } else {
        // Each output row is one full volume row.
        for (int row = 0; row < slice.height; ++row) {
            const int vertical = slice.height - 1 - row;
            const int y = axis == SliceAxis::Z ? vertical : index;
            const int z = axis == SliceAxis::Z ? index : vertical;
            readRow(0, y, z, rowSpan(row));
        }
    }
    return slice;
}

} // namespace

int sliceCount(Dims dims, SliceAxis axis) noexcept {
    switch (axis) {
    case SliceAxis::X:
        return dims.x;
    case SliceAxis::Y:
        return dims.y;
    case SliceAxis::Z:
        return dims.z;
    }
    return 0;
}

Slice extractSlice(const Volume& volume, SliceAxis axis, int index) {
    return extract(volume.dims(), axis, index, [&](int x0, int y, int z, std::span<float> out) {
        const auto row = volume.voxels().subspan(volume.index(x0, y, z), out.size());
        std::copy(row.begin(), row.end(), out.begin());
    });
}

Slice extractSlice(const VolumeSource& source, SliceAxis axis, int index) {
    return extract(source.dims(), axis, index,
                   [&](int x0, int y, int z, std::span<float> out) { source.readRow(x0, y, z, out); });
}

std::vector<std::uint32_t> toGrayscaleRgba(const Slice& slice, float low, float high) {
    if (high <= low) {
        throw std::invalid_argument("toGrayscaleRgba: the window needs high > low");
    }
    const float scale = 1.0f / (high - low);
    std::vector<std::uint32_t> pixels(slice.values.size());
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        const float v = std::clamp((slice.values[i] - low) * scale, 0.0f, 1.0f);
        const auto g = static_cast<std::uint32_t>(v * 255.0f + 0.5f);
        pixels[i] = g | (g << 8) | (g << 16) | (255u << 24);
    }
    return pixels;
}

} // namespace vs
