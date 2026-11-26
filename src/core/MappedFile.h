#pragma once

#include <cstddef>
#include <filesystem>
#include <span>

namespace vs {

/// Read-only memory mapping of a whole file. The operating system pages data in on demand,
/// so files larger than RAM can be read without loading them first. Move-only.
class MappedFile {
public:
    MappedFile() = default;
    /// Throws std::runtime_error if the file is missing, empty or cannot be mapped.
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile();

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return {data_, size_}; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    void release() noexcept;
    void swap(MappedFile& other) noexcept;

    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
#ifdef _WIN32
    void* file_ = nullptr;    // HANDLE
    void* mapping_ = nullptr; // HANDLE
#else
    int fd_ = -1;
#endif
};

} // namespace vs
