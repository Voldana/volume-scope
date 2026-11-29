#pragma once

#include "core/Volume.h"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace vs {

enum class VoxelType { UInt8, UInt16, Float32 };

[[nodiscard]] std::size_t voxelSizeBytes(VoxelType type) noexcept;

struct RawInfo {
    std::string name;
    Dims dims;
    VoxelType type = VoxelType::UInt8;
};

/// Parses the Open SciVis naming convention, e.g. "bonsai_256x256x256_uint8.raw".
/// Directories and the extension are ignored. Returns nullopt if the name does not match.
[[nodiscard]] std::optional<RawInfo> parseRawFilename(std::string_view filename);

/// Loads a headerless raw volume and normalizes it to [0, 1]:
/// uint8 is divided by 255, uint16 and float32 are min/max normalized.
/// Throws std::runtime_error if the file is missing or has the wrong size.
[[nodiscard]] Volume loadRaw(const std::filesystem::path& path, const RawInfo& info);

/// Same as above, with dimensions and type taken from the file name.
[[nodiscard]] Volume loadRaw(const std::filesystem::path& path);

/// Open SciVis file name for a volume, e.g. rawFilename("bonsai", {256, 256, 256}, UInt8)
/// gives "bonsai_256x256x256_uint8.raw", so loadRaw() can read the file back without extra metadata.
[[nodiscard]] std::string rawFilename(std::string_view name, Dims dims, VoxelType type);

/// Writes a volume (values in [0, 1]) as a headerless raw file. uint8 and uint16 are quantized
/// with rounding (values outside [0, 1] are clamped); float32 is written unchanged.
void saveRaw(const std::filesystem::path& path, const Volume& volume, VoxelType type);

} // namespace vs
