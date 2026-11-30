// volumescope_cli: headless processing for servers, scripts and containers (no window, no OpenGL).
//
//   volumescope_cli info   <volume.raw>
//   volumescope_cli slice  <volume.raw> <out.png> [--axis x|y|z] [--index N] [--low L] [--high H]
//   volumescope_cli filter <volume.raw> <out_dir> (--gaussian SIGMA | --median | --sobel) [--cpu]
//                          [--type uint8|uint16|float32]
//   volumescope_cli render <volume.raw> <out.png> [--preset N] [--width W] [--height H] [--yaw DEG]
//                          [--pitch DEG] [--distance D] [--density D] [--stream] [--cache-mb MB] [--no-shading]
//
// info and slice only read the voxels they need (memory-mapped) and never touch the GPU.

#include "app/OrbitCamera.h"
#include "core/Bricking.h"
#include "core/CpuFilters.h"
#include "core/RawLoader.h"
#include "core/Slice.h"
#include "core/TransferFunction.h"
#include "core/VolumeSource.h"
#include "gpu/Filters.h"
#include "gpu/Raymarcher.h"
#include "gpu/StreamingRenderer.h"
#include "gpu/TransferTexture.h"
#include "gpu/VolumeTexture.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* kUsage =
    "Usage:\n"
    "  volumescope_cli info   <volume.raw>\n"
    "  volumescope_cli slice  <volume.raw> <out.png> [--axis x|y|z] [--index N] [--low L] [--high H]\n"
    "  volumescope_cli filter <volume.raw> <out_dir> (--gaussian SIGMA | --median | --sobel) [--cpu]\n"
    "                         [--type uint8|uint16|float32]\n"
    "  volumescope_cli render <volume.raw> <out.png> [--preset N] [--width W] [--height H] [--yaw DEG]\n"
    "                         [--pitch DEG] [--distance D] [--density D] [--stream] [--cache-mb MB]\n"
    "                         [--no-shading]\n"
    "Volumes use the Open SciVis naming convention, e.g. bonsai_256x256x256_uint8.raw.\n";

constexpr double kMb = 1024.0 * 1024.0;

/// Positional arguments, "--key value" options and "--flag" switches.
struct Args {
    std::vector<std::string> positional;
    std::map<std::string, std::string> options;
    std::set<std::string> flags;

    [[nodiscard]] bool has(const std::string& flag) const { return flags.contains(flag); }
    [[nodiscard]] std::string get(const std::string& key, const std::string& fallback) const {
        const auto it = options.find(key);
        return it == options.end() ? fallback : it->second;
    }
    [[nodiscard]] float getFloat(const std::string& key, float fallback) const {
        const auto it = options.find(key);
        return it == options.end() ? fallback : std::stof(it->second);
    }
    [[nodiscard]] int getInt(const std::string& key, int fallback) const {
        const auto it = options.find(key);
        return it == options.end() ? fallback : std::stoi(it->second);
    }
};

Args parseArgs(int argc, char** argv, int first, const std::set<std::string>& knownFlags,
               const std::set<std::string>& knownOptions) {
    Args args;
    for (int i = first; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--", 0) != 0) {
            args.positional.push_back(arg);
        } else if (knownFlags.contains(arg)) {
            args.flags.insert(arg);
        } else if (knownOptions.contains(arg)) {
            if (i + 1 >= argc) {
                throw std::invalid_argument(arg + " needs a value");
            }
            args.options[arg] = argv[++i];
        } else {
            throw std::invalid_argument("Unknown option " + arg);
        }
    }
    return args;
}

void requirePositional(const Args& args, std::size_t count) {
    if (args.positional.size() != count) {
        throw std::invalid_argument("Expected " + std::to_string(count) + " file arguments");
    }
}

const char* typeName(vs::VoxelType type) {
    switch (type) {
    case vs::VoxelType::UInt8:
        return "uint8";
    case vs::VoxelType::UInt16:
        return "uint16";
    case vs::VoxelType::Float32:
        return "float32";
    }
    return "?";
}

vs::RawInfo infoFor(const std::filesystem::path& path) {
    const auto info = vs::parseRawFilename(path.filename().string());
    if (!info) {
        throw std::invalid_argument("Cannot infer size and type from '" + path.filename().string() + "'");
    }
    return *info;
}

void writePng(const std::filesystem::path& path, int width, int height, const std::vector<std::uint32_t>& rgba) {
    // RGBA8 packed little-endian: the bytes are already R, G, B, A in memory.
    if (stbi_write_png(path.string().c_str(), width, height, 4, rgba.data(), width * 4) == 0) {
        throw std::runtime_error("Failed to write '" + path.string() + "'");
    }
    std::printf("Wrote %s (%d x %d)\n", path.string().c_str(), width, height);
}

double secondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// ---------------------------------------------------------------------------

int commandInfo(const Args& args) {
    requirePositional(args, 1);
    const std::filesystem::path path = args.positional[0];
    const vs::RawInfo info = infoFor(path);
    const auto start = std::chrono::steady_clock::now();
    const vs::RawFileSource source(path, info);
    const vs::Dims dims = source.dims();

    std::printf("File:   %s\n", path.string().c_str());
    std::printf("Name:   %s\n", info.name.c_str());
    std::printf("Size:   %d x %d x %d voxels, %s, %.1f MB\n", dims.x, dims.y, dims.z, typeName(info.type),
                static_cast<double>(source.storedBytes()) / kMb);

    // One pass over the file gives the value range of every 32^3 brick.
    const vs::BrickLayout layout(dims, 32);
    const auto ranges = vs::computeBrickRanges(source, layout);
    std::printf("Bricks: %d of 32^3 (%d x %d x %d), scanned in %.2f s\n", layout.count(), layout.grid().x,
                layout.grid().y, layout.grid().z, secondsSince(start));
    const auto presets = vs::TransferFunction::presetNames();
    for (int p = 0; p < static_cast<int>(presets.size()); ++p) {
        const vs::TransferFunction transfer = vs::TransferFunction::preset(p);
        const auto empty = std::count_if(ranges.begin(), ranges.end(), [&](const vs::BrickRange& r) {
            return transfer.maxOpacity(r.min, r.max) <= 0.0f;
        });
        std::printf("  empty under %-9s %6lld bricks (%.0f%%): skipped by --stream\n", presets[p],
                    static_cast<long long>(empty), 100.0 * static_cast<double>(empty) / layout.count());
    }
    return 0;
}

int commandSlice(const Args& args) {
    requirePositional(args, 2);
    const std::filesystem::path path = args.positional[0];
    const vs::RawFileSource source(path, infoFor(path));

    const std::string axisName = args.get("--axis", "z");
    vs::SliceAxis axis = vs::SliceAxis::Z;
    if (axisName == "x") {
        axis = vs::SliceAxis::X;
    } else if (axisName == "y") {
        axis = vs::SliceAxis::Y;
    } else if (axisName != "z") {
        throw std::invalid_argument("--axis must be x, y or z");
    }
    const int index = args.getInt("--index", vs::sliceCount(source.dims(), axis) / 2);
    const vs::Slice slice = vs::extractSlice(source, axis, index);
    writePng(args.positional[1], slice.width, slice.height,
             vs::toGrayscaleRgba(slice, args.getFloat("--low", 0.0f), args.getFloat("--high", 1.0f)));
    return 0;
}

int commandFilter(const Args& args) {
    requirePositional(args, 2);
    const std::filesystem::path path = args.positional[0];
    const vs::RawInfo info = infoFor(path);
    const std::filesystem::path outDir = args.positional[1];

    const bool gaussian = args.options.contains("--gaussian");
    const int chosen = (gaussian ? 1 : 0) + (args.has("--median") ? 1 : 0) + (args.has("--sobel") ? 1 : 0);
    if (chosen != 1) {
        throw std::invalid_argument("Choose exactly one of --gaussian SIGMA, --median, --sobel");
    }
    vs::VoxelType outType = info.type;
    if (args.options.contains("--type")) {
        const auto parsed = vs::parseRawFilename("x_1x1x1_" + args.get("--type", "") + ".raw");
        if (!parsed) {
            throw std::invalid_argument("--type must be uint8, uint16 or float32");
        }
        outType = parsed->type;
    }

    auto start = std::chrono::steady_clock::now();
    const vs::Volume volume = vs::loadRaw(path, info);
    std::printf("Loaded %s in %.2f s\n", path.string().c_str(), secondsSince(start));

    const bool cpu = args.has("--cpu");
    std::string tag;
    vs::Volume result;
    float gpuMs = 0.0f;
    start = std::chrono::steady_clock::now();
    if (gaussian) {
        const float sigma = args.getFloat("--gaussian", 1.0f);
        tag = "gaussian";
        result = cpu ? vs::gaussianBlurCpu(volume, sigma, vs::CpuMode::Parallel)
                     : vs::gpu::gaussianBlurGpu(volume, sigma, &gpuMs);
    } else if (args.has("--median")) {
        tag = "median";
        result = cpu ? vs::median3Cpu(volume, vs::CpuMode::Parallel) : vs::gpu::median3Gpu(volume, &gpuMs);
    } else {
        tag = "sobel";
        result =
            cpu ? vs::sobelMagnitudeCpu(volume, vs::CpuMode::Parallel) : vs::gpu::sobelMagnitudeGpu(volume, &gpuMs);
    }
    const double totalMs = secondsSince(start) * 1000.0;
    if (cpu) {
        std::printf("Filter %s on the CPU (all threads): %.1f ms\n", tag.c_str(), totalMs);
    } else {
        std::printf("Filter %s on the GPU: %.2f ms kernels, %.1f ms including transfers\n", tag.c_str(),
                    static_cast<double>(gpuMs), totalMs);
    }

    std::filesystem::create_directories(outDir);
    const std::filesystem::path outPath = outDir / vs::rawFilename(info.name + "_" + tag, info.dims, outType);
    vs::saveRaw(outPath, result, outType);
    std::printf("Wrote %s\n", outPath.string().c_str());
    return 0;
}

int commandRender(const Args& args) {
    requirePositional(args, 2);
    const std::filesystem::path path = args.positional[0];
    const vs::RawInfo info = infoFor(path);
    const int width = args.getInt("--width", 1280);
    const int height = args.getInt("--height", 720);
    const int preset = args.getInt("--preset", 1);
    if (width <= 0 || height <= 0 || preset < 0 ||
        preset >= static_cast<int>(vs::TransferFunction::presetNames().size())) {
        throw std::invalid_argument("Invalid --width, --height or --preset");
    }

    constexpr float kDegrees = 3.14159265f / 180.0f;
    vs::OrbitCamera camera;
    camera.set(args.getFloat("--yaw", 35.0f) * kDegrees, args.getFloat("--pitch", 20.0f) * kDegrees,
               args.getFloat("--distance", 1.5f));
    vs::gpu::RenderParams params;
    params.eye = camera.eye();
    camera.basis(params.forward, params.right, params.up);
    params.aspect = static_cast<float>(width) / static_cast<float>(height);
    vs::gpu::fitVolume(params, info.dims, {});
    params.densityScale = args.getFloat("--density", 50.0f);
    params.brightness = 1.2f;
    params.shading = !args.has("--no-shading");

    const vs::TransferFunction transfer = vs::TransferFunction::preset(preset);
    const vs::gpu::TransferTexture transferTexture(transfer);
    std::vector<std::uint32_t> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
    const auto start = std::chrono::steady_clock::now();

    if (args.has("--stream")) {
        vs::gpu::StreamingConfig config;
        config.cacheBytes = static_cast<std::size_t>(args.getInt("--cache-mb", 256)) << 20;
        vs::gpu::StreamingRenderer streamer(std::make_shared<vs::RawFileSource>(path, info), transfer, config);
        streamer.resize(width, height);
        int frames = 0;
        do {
            (void)streamer.render(transferTexture.handle(), params, pixels);
            streamer.waitForLoads(); // Headless: no reason to render frames while bricks are being read.
            ++frames;
        } while (!streamer.settled() && frames < 1000);
        const auto& s = streamer.stats();
        std::printf("Streamed %.0f MB in %d frames (%.2f s): %s\n", static_cast<double>(s.bytesUploaded) / kMb, frames,
                    secondsSince(start),
                    streamer.converged() ? "full resolution" : "cache full, parts drawn from the preview");
    } else {
        const vs::Volume volume = vs::loadRaw(path, info);
        const vs::gpu::VolumeTexture texture(volume);
        vs::gpu::Raymarcher raymarcher;
        raymarcher.resize(width, height);
        const float ms = raymarcher.render(texture.handle(), transferTexture.handle(), params, pixels);
        std::printf("Rendered in %.2f ms (kernel), %.2f s including loading\n", static_cast<double>(ms),
                    secondsSince(start));
    }
    writePng(args.positional[1], width, height, pixels);
    return 0;
}

int run(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
        std::printf("%s", kUsage);
        return argc < 2 ? 1 : 0;
    }
    const std::string command = argv[1];
    if (command == "info") {
        return commandInfo(parseArgs(argc, argv, 2, {}, {}));
    }
    if (command == "slice") {
        return commandSlice(parseArgs(argc, argv, 2, {}, {"--axis", "--index", "--low", "--high"}));
    }
    if (command == "filter") {
        return commandFilter(parseArgs(argc, argv, 2, {"--median", "--sobel", "--cpu"}, {"--gaussian", "--type"}));
    }
    if (command == "render") {
        return commandRender(parseArgs(
            argc, argv, 2, {"--stream", "--no-shading"},
            {"--preset", "--width", "--height", "--yaw", "--pitch", "--distance", "--density", "--cache-mb"}));
    }
    throw std::invalid_argument("Unknown command '" + command + "'");
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "volumescope_cli: %s\n\n%s", error.what(), kUsage);
        return 1;
    }
}
