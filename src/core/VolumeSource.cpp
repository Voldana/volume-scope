#include "core/VolumeSource.h"

#include "core/Parallel.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace vs {
namespace {

void checkRow(Dims dims, int x0, int y, int z, std::size_t count) {
    if (x0 < 0 || y < 0 || z < 0 || y >= dims.y || z >= dims.z ||
        static_cast<std::size_t>(x0) + count > static_cast<std::size_t>(dims.x)) {
        throw std::out_of_range("VolumeSource::readRow: row is outside the volume");
    }
}

template <typename T> T loadValue(const std::byte* bytes, std::size_t index) noexcept {
    T value{};
    std::memcpy(&value, bytes + index * sizeof(T), sizeof(T)); // Unaligned-safe read.
    return value;
}

template <typename T>
void convertRow(const std::byte* bytes, std::size_t first, float offset, float scale, std::span<float> out) {
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = (static_cast<float>(loadValue<T>(bytes, first + i)) - offset) * scale;
    }
}

/// Min and max of all values, scanned in parallel over z slices.
template <typename T> std::pair<float, float> scanMinMax(const std::byte* bytes, Dims dims) {
    std::vector<float> lows(static_cast<std::size_t>(dims.z), std::numeric_limits<float>::max());
    std::vector<float> highs(static_cast<std::size_t>(dims.z), std::numeric_limits<float>::lowest());
    const std::size_t slice = static_cast<std::size_t>(dims.x) * static_cast<std::size_t>(dims.y);
    parallelFor(dims.z, [&](int begin, int end) {
        for (int z = begin; z < end; ++z) {
            float lo = std::numeric_limits<float>::max();
            float hi = std::numeric_limits<float>::lowest();
            const std::size_t first = static_cast<std::size_t>(z) * slice;
            for (std::size_t i = 0; i < slice; ++i) {
                const float v = static_cast<float>(loadValue<T>(bytes, first + i));
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            lows[static_cast<std::size_t>(z)] = lo;
            highs[static_cast<std::size_t>(z)] = hi;
        }
    });
    return {*std::min_element(lows.begin(), lows.end()), *std::max_element(highs.begin(), highs.end())};
}

RawInfo infoFromName(const std::filesystem::path& path) {
    const auto info = parseRawFilename(path.filename().string());
    if (!info) {
        throw std::runtime_error("Cannot infer size and type from '" + path.filename().string() +
                                 "'. Expected a name like bonsai_256x256x256_uint8.raw");
    }
    return *info;
}

} // namespace

MemoryVolumeSource::MemoryVolumeSource(Volume volume) : volume_(std::move(volume)) {
    if (volume_.empty()) {
        throw std::invalid_argument("MemoryVolumeSource needs a non-empty volume");
    }
}

void MemoryVolumeSource::readRow(int x0, int y, int z, std::span<float> out) const {
    checkRow(volume_.dims(), x0, y, z, out.size());
    const auto voxels = volume_.voxels().subspan(volume_.index(x0, y, z), out.size());
    std::copy(voxels.begin(), voxels.end(), out.begin());
}

RawFileSource::RawFileSource(const std::filesystem::path& path) : RawFileSource(path, infoFromName(path)) {}

RawFileSource::RawFileSource(const std::filesystem::path& path, const RawInfo& info) : info_(info) {
    if (!info_.dims.valid()) {
        throw std::runtime_error("Invalid volume dimensions for '" + path.string() + "'");
    }
    file_ = MappedFile(path);
    const std::size_t expected = info_.dims.voxelCount() * voxelSizeBytes(info_.type);
    if (file_.size() != expected) {
        throw std::runtime_error("'" + path.string() + "' has " + std::to_string(file_.size()) + " bytes, expected " +
                                 std::to_string(expected));
    }

    // Same normalization as loadRaw(): uint8 / 255, other types min/max over the whole file.
    std::pair<float, float> range{0.0f, 255.0f};
    if (info_.type == VoxelType::UInt16) {
        range = scanMinMax<std::uint16_t>(file_.bytes().data(), info_.dims);
    } else if (info_.type == VoxelType::Float32) {
        range = scanMinMax<float>(file_.bytes().data(), info_.dims);
    }
    offset_ = range.first;
    const float extent = range.second - range.first;
    scale_ = extent > 0.0f ? 1.0f / extent : 0.0f;
}

void RawFileSource::readRow(int x0, int y, int z, std::span<float> out) const {
    checkRow(info_.dims, x0, y, z, out.size());
    const std::size_t first =
        (static_cast<std::size_t>(z) * static_cast<std::size_t>(info_.dims.y) + static_cast<std::size_t>(y)) *
            static_cast<std::size_t>(info_.dims.x) +
        static_cast<std::size_t>(x0);
    const std::byte* bytes = file_.bytes().data();
    switch (info_.type) {
    case VoxelType::UInt8:
        convertRow<std::uint8_t>(bytes, first, offset_, scale_, out);
        break;
    case VoxelType::UInt16:
        convertRow<std::uint16_t>(bytes, first, offset_, scale_, out);
        break;
    case VoxelType::Float32:
        convertRow<float>(bytes, first, offset_, scale_, out);
        break;
    }
}

} // namespace vs
