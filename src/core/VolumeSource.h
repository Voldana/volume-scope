#pragma once

#include "core/MappedFile.h"
#include "core/RawLoader.h"
#include "core/Volume.h"

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>

namespace vs {

/// Read-only access to a volume that may be far larger than RAM or GPU memory.
/// Values are normalized to [0, 1] exactly like loadRaw(). Implementations must be safe
/// to read from several threads at once.
class VolumeSource {
public:
    virtual ~VolumeSource() = default;

    [[nodiscard]] virtual Dims dims() const noexcept = 0;
    [[nodiscard]] virtual Spacing spacing() const noexcept { return {}; }
    [[nodiscard]] virtual const std::string& name() const noexcept = 0;
    /// Size of the data as stored by the source (on disk or in memory).
    [[nodiscard]] virtual std::size_t storedBytes() const noexcept = 0;

    /// Reads out.size() voxels of row (y, z), starting at x0.
    /// Requires 0 <= x0, x0 + out.size() <= dims().x, 0 <= y < dims().y and 0 <= z < dims().z.
    virtual void readRow(int x0, int y, int z, std::span<float> out) const = 0;
};

/// A volume that is already in memory (tests, procedural data, small files).
class MemoryVolumeSource final : public VolumeSource {
public:
    explicit MemoryVolumeSource(Volume volume);

    [[nodiscard]] Dims dims() const noexcept override { return volume_.dims(); }
    [[nodiscard]] Spacing spacing() const noexcept override { return volume_.spacing(); }
    [[nodiscard]] const std::string& name() const noexcept override { return volume_.name(); }
    [[nodiscard]] std::size_t storedBytes() const noexcept override { return volume_.sizeBytes(); }
    void readRow(int x0, int y, int z, std::span<float> out) const override;

private:
    Volume volume_;
};

/// A headerless raw file read through a memory mapping, so nothing is loaded up front.
/// uint16 and float32 files are scanned once for their min and max to normalize them.
class RawFileSource final : public VolumeSource {
public:
    RawFileSource(const std::filesystem::path& path, const RawInfo& info);
    /// Dimensions and type are taken from the Open SciVis file name.
    explicit RawFileSource(const std::filesystem::path& path);

    [[nodiscard]] Dims dims() const noexcept override { return info_.dims; }
    [[nodiscard]] const std::string& name() const noexcept override { return info_.name; }
    [[nodiscard]] std::size_t storedBytes() const noexcept override { return file_.size(); }
    void readRow(int x0, int y, int z, std::span<float> out) const override;

private:
    RawInfo info_;
    MappedFile file_;
    float offset_ = 0.0f; ///< normalized = (raw - offset) * scale
    float scale_ = 1.0f;
};

} // namespace vs
