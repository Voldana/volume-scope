#include "core/Bricking.h"

#include "core/Parallel.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace vs {
namespace {

int ceilDiv(int a, int b) {
    return (a + b - 1) / b;
}

} // namespace

BrickLayout::BrickLayout(Dims volume, int brickSize) : volume_(volume), brickSize_(brickSize) {
    if (!volume.valid()) {
        throw std::invalid_argument("BrickLayout: volume dimensions must be positive");
    }
    if (brickSize < 2) {
        throw std::invalid_argument("BrickLayout: brick size must be at least 2");
    }
    grid_ = {ceilDiv(volume.x, brickSize), ceilDiv(volume.y, brickSize), ceilDiv(volume.z, brickSize)};
}

void extractBrick(const VolumeSource& source, const BrickLayout& layout, int brick, std::span<std::uint16_t> out) {
    if (brick < 0 || brick >= layout.count()) {
        throw std::out_of_range("extractBrick: brick index out of range");
    }
    if (out.size() != layout.storedVoxels()) {
        throw std::length_error("extractBrick: output size does not match the stored brick size");
    }

    const Dims dims = layout.volume();
    const Dims b = layout.coords(brick);
    const int size = layout.brickSize();
    const int stored = layout.storedSize();
    // First stored voxel in volume coordinates (one apron voxel before the brick).
    const int x0 = b.x * size - BrickLayout::kApron;
    const int y0 = b.y * size - BrickLayout::kApron;
    const int z0 = b.z * size - BrickLayout::kApron;

    // Read each needed row once (clamped to the volume), then replicate edge voxels into the apron.
    const int readBegin = std::max(x0, 0);
    const int readEnd = std::min(x0 + stored, dims.x);
    std::vector<float> row(static_cast<std::size_t>(readEnd - readBegin));

    std::size_t o = 0;
    for (int lz = 0; lz < stored; ++lz) {
        const int z = std::clamp(z0 + lz, 0, dims.z - 1);
        for (int ly = 0; ly < stored; ++ly) {
            const int y = std::clamp(y0 + ly, 0, dims.y - 1);
            source.readRow(readBegin, y, z, row);
            for (int lx = 0; lx < stored; ++lx) {
                const int x = std::clamp(x0 + lx, 0, dims.x - 1);
                out[o++] = toUnorm16(row[static_cast<std::size_t>(x - readBegin)]);
            }
        }
    }
}

std::vector<BrickRange> computeBrickRanges(const VolumeSource& source, const BrickLayout& layout) {
    std::vector<BrickRange> ranges(static_cast<std::size_t>(layout.count()));
    const Dims dims = layout.volume();
    const int size = layout.brickSize();

    parallelFor(layout.count(), [&](int begin, int end) {
        std::vector<float> row;
        for (int brick = begin; brick < end; ++brick) {
            const Dims b = layout.coords(brick);
            // Apron included, clamped to the volume (clamped voxels repeat edge values anyway).
            const int xa = std::max(b.x * size - BrickLayout::kApron, 0);
            const int xb = std::min((b.x + 1) * size + BrickLayout::kApron, dims.x);
            const int ya = std::max(b.y * size - BrickLayout::kApron, 0);
            const int yb = std::min((b.y + 1) * size + BrickLayout::kApron, dims.y);
            const int za = std::max(b.z * size - BrickLayout::kApron, 0);
            const int zb = std::min((b.z + 1) * size + BrickLayout::kApron, dims.z);

            row.resize(static_cast<std::size_t>(xb - xa));
            float lo = std::numeric_limits<float>::max();
            float hi = std::numeric_limits<float>::lowest();
            for (int z = za; z < zb; ++z) {
                for (int y = ya; y < yb; ++y) {
                    source.readRow(xa, y, z, row);
                    const auto [rowLo, rowHi] = std::minmax_element(row.begin(), row.end());
                    lo = std::min(lo, *rowLo);
                    hi = std::max(hi, *rowHi);
                }
            }
            ranges[static_cast<std::size_t>(brick)] = {lo, hi};
        }
    });
    return ranges;
}

int lodFactor(Dims dims, int maxDim) {
    if (maxDim < 1) {
        throw std::invalid_argument("lodFactor: maxDim must be positive");
    }
    return std::max(1, ceilDiv(std::max({dims.x, dims.y, dims.z}), maxDim));
}

Volume makeLodVolume(const VolumeSource& source, int maxDim) {
    const Dims dims = source.dims();
    const int f = lodFactor(dims, maxDim);
    const Dims lod{ceilDiv(dims.x, f), ceilDiv(dims.y, f), ceilDiv(dims.z, f)};
    Volume result(lod, source.spacing());

    // Each output slice averages f source slices; rows are read whole, so access stays sequential.
    parallelFor(lod.z, [&](int begin, int end) {
        std::vector<float> row(static_cast<std::size_t>(dims.x));
        std::vector<double> sum(static_cast<std::size_t>(lod.x) * static_cast<std::size_t>(lod.y));
        std::vector<int> count(sum.size());
        for (int lz = begin; lz < end; ++lz) {
            std::fill(sum.begin(), sum.end(), 0.0);
            std::fill(count.begin(), count.end(), 0);
            for (int z = lz * f; z < std::min((lz + 1) * f, dims.z); ++z) {
                for (int y = 0; y < dims.y; ++y) {
                    source.readRow(0, y, z, row);
                    const std::size_t base = static_cast<std::size_t>(y / f) * static_cast<std::size_t>(lod.x);
                    for (int x = 0; x < dims.x; ++x) {
                        sum[base + static_cast<std::size_t>(x / f)] += row[static_cast<std::size_t>(x)];
                        ++count[base + static_cast<std::size_t>(x / f)];
                    }
                }
            }
            for (int ly = 0; ly < lod.y; ++ly) {
                for (int lx = 0; lx < lod.x; ++lx) {
                    const std::size_t i =
                        static_cast<std::size_t>(ly) * static_cast<std::size_t>(lod.x) + static_cast<std::size_t>(lx);
                    result.at(lx, ly, lz) = static_cast<float>(sum[i] / count[i]);
                }
            }
        }
    });
    result.setName(source.name() + " (preview)");
    return result;
}

} // namespace vs
