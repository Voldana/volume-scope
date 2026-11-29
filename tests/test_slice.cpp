#include "core/Procedural.h"
#include "core/RawLoader.h"
#include "core/Slice.h"
#include "core/VolumeSource.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace {

/// Every voxel holds a value unique to its coordinates, so mix-ups between axes are caught.
vs::Volume coordinateVolume(vs::Dims dims) {
    vs::Volume volume(dims);
    for (int z = 0; z < dims.z; ++z) {
        for (int y = 0; y < dims.y; ++y) {
            for (int x = 0; x < dims.x; ++x) {
                volume.at(x, y, z) = static_cast<float>(x + 10 * y + 100 * z) / 1000.0f;
            }
        }
    }
    return volume;
}

std::filesystem::path tempPath(const std::string& name) {
    auto dir = std::filesystem::temp_directory_path() / "volumescope_tests";
    std::filesystem::create_directories(dir);
    return dir / name;
}

} // namespace

TEST(Slice, AxialSliceHasYUpAndXAcross) {
    const vs::Volume volume = coordinateVolume({5, 4, 3});
    const vs::Slice slice = vs::extractSlice(volume, vs::SliceAxis::Z, 2);
    ASSERT_EQ(slice.width, 5);
    ASSERT_EQ(slice.height, 4);
    EXPECT_FLOAT_EQ(slice.at(0, 0), volume.at(0, 3, 2)); // Top row: largest y.
    EXPECT_FLOAT_EQ(slice.at(4, 3), volume.at(4, 0, 2));
}

TEST(Slice, CoronalAndSagittalSlicesHaveZUp) {
    const vs::Volume volume = coordinateVolume({5, 4, 3});
    const vs::Slice coronal = vs::extractSlice(volume, vs::SliceAxis::Y, 1);
    ASSERT_EQ(coronal.width, 5);
    ASSERT_EQ(coronal.height, 3);
    EXPECT_FLOAT_EQ(coronal.at(3, 0), volume.at(3, 1, 2));

    const vs::Slice sagittal = vs::extractSlice(volume, vs::SliceAxis::X, 4);
    ASSERT_EQ(sagittal.width, 4);
    ASSERT_EQ(sagittal.height, 3);
    EXPECT_FLOAT_EQ(sagittal.at(1, 2), volume.at(4, 1, 0));
}

TEST(Slice, SourceAndVolumeOverloadsAgreeOnEveryAxis) {
    const vs::Volume volume = vs::makeTestVolume({17, 11, 9});
    const vs::MemoryVolumeSource source(volume);
    for (const auto axis : {vs::SliceAxis::X, vs::SliceAxis::Y, vs::SliceAxis::Z}) {
        const int index = vs::sliceCount(volume.dims(), axis) / 2;
        EXPECT_EQ(vs::extractSlice(volume, axis, index).values, vs::extractSlice(source, axis, index).values);
    }
}

TEST(Slice, RejectsIndexOutsideTheVolume) {
    const vs::Volume volume(vs::Dims{4, 4, 2});
    EXPECT_THROW((void)vs::extractSlice(volume, vs::SliceAxis::Z, 2), std::out_of_range);
    EXPECT_THROW((void)vs::extractSlice(volume, vs::SliceAxis::X, -1), std::out_of_range);
}

TEST(Slice, GrayscaleWindowMapsLowToBlackAndHighToWhite) {
    vs::Slice slice{3, 1, {0.2f, 0.5f, 0.9f}};
    const auto pixels = vs::toGrayscaleRgba(slice, 0.2f, 0.8f);
    EXPECT_EQ(pixels[0], 0xFF000000u);
    EXPECT_EQ(pixels[1] & 0xFFu, 128u);
    EXPECT_EQ(pixels[2], 0xFFFFFFFFu); // Above the window: clamped to white.
    EXPECT_THROW((void)vs::toGrayscaleRgba(slice, 0.5f, 0.5f), std::invalid_argument);
}

TEST(SaveRaw, RoundTripsThroughLoadRaw) {
    const vs::Volume volume = vs::makeTestVolume({12, 10, 8});
    EXPECT_EQ(vs::rawFilename("test", volume.dims(), vs::VoxelType::UInt16), "test_12x10x8_uint16.raw");

    const auto path8 = tempPath(vs::rawFilename("roundtrip", volume.dims(), vs::VoxelType::UInt8));
    vs::saveRaw(path8, volume, vs::VoxelType::UInt8);
    const vs::Volume back8 = vs::loadRaw(path8);
    ASSERT_EQ(back8.dims(), volume.dims());
    for (std::size_t i = 0; i < volume.voxels().size(); ++i) {
        ASSERT_NEAR(back8.voxels()[i], volume.voxels()[i], 0.5f / 255.0f + 1e-6f);
    }

    // uint16 and float32 are min/max normalized on load, so compare after the same normalization.
    vs::Volume full = volume;
    full.at(0, 0, 0) = 0.0f;
    full.at(1, 0, 0) = 1.0f;
    const auto path16 = tempPath(vs::rawFilename("roundtrip", full.dims(), vs::VoxelType::UInt16));
    vs::saveRaw(path16, full, vs::VoxelType::UInt16);
    const vs::Volume back16 = vs::loadRaw(path16);
    for (std::size_t i = 0; i < full.voxels().size(); ++i) {
        ASSERT_NEAR(back16.voxels()[i], full.voxels()[i], 1.0f / 65535.0f);
    }
}

TEST(SaveRaw, RefusesEmptyVolume) {
    EXPECT_THROW(vs::saveRaw(tempPath("empty_1x1x1_uint8.raw"), vs::Volume{}, vs::VoxelType::UInt8),
                 std::invalid_argument);
}
