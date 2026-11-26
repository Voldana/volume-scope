#include "core/MappedFile.h"

#include <stdexcept>
#include <string>
#include <utility>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace vs {

#ifdef _WIN32

MappedFile::MappedFile(const std::filesystem::path& path) {
    const std::string name = path.string();
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Cannot open '" + name + "'");
    }
    file_ = file;

    LARGE_INTEGER size{};
    if (GetFileSizeEx(file, &size) == 0 || size.QuadPart <= 0) {
        release();
        throw std::runtime_error("'" + name + "' is empty or its size cannot be read");
    }
    size_ = static_cast<std::size_t>(size.QuadPart);

    mapping_ = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping_ == nullptr) {
        release();
        throw std::runtime_error("Cannot create a file mapping for '" + name + "'");
    }
    data_ = static_cast<const std::byte*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
    if (data_ == nullptr) {
        release();
        throw std::runtime_error("Cannot map '" + name + "' into memory");
    }
}

void MappedFile::release() noexcept {
    if (data_ != nullptr) {
        UnmapViewOfFile(data_);
    }
    if (mapping_ != nullptr) {
        CloseHandle(mapping_);
    }
    if (file_ != nullptr) {
        CloseHandle(file_);
    }
    data_ = nullptr;
    mapping_ = nullptr;
    file_ = nullptr;
    size_ = 0;
}

void MappedFile::swap(MappedFile& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(size_, other.size_);
    std::swap(file_, other.file_);
    std::swap(mapping_, other.mapping_);
}

#else

MappedFile::MappedFile(const std::filesystem::path& path) {
    const std::string name = path.string();
    fd_ = ::open(name.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("Cannot open '" + name + "'");
    }
    struct stat info{};
    if (::fstat(fd_, &info) != 0 || info.st_size <= 0) {
        release();
        throw std::runtime_error("'" + name + "' is empty or its size cannot be read");
    }
    size_ = static_cast<std::size_t>(info.st_size);
    void* data = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (data == MAP_FAILED) {
        release();
        throw std::runtime_error("Cannot map '" + name + "' into memory");
    }
    data_ = static_cast<const std::byte*>(data);
}

void MappedFile::release() noexcept {
    if (data_ != nullptr) {
        ::munmap(const_cast<std::byte*>(data_), size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
    data_ = nullptr;
    fd_ = -1;
    size_ = 0;
}

void MappedFile::swap(MappedFile& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(size_, other.size_);
    std::swap(fd_, other.fd_);
}

#endif

MappedFile::~MappedFile() {
    release();
}

MappedFile::MappedFile(MappedFile&& other) noexcept {
    swap(other);
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        release();
        swap(other);
    }
    return *this;
}

} // namespace vs
