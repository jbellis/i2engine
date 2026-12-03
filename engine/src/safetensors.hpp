#pragma once

#include "json_minimal.hpp"

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace i2m {

struct TensorInfo {
    std::string name;
    std::string dtype; // "BF16", "F32", "F16", "U8", "F8_E4M3", "I32", ...
    std::vector<int64_t> shape;
    size_t data_offset = 0; // relative to data section start
    size_t nbytes = 0;
    const uint8_t* ptr = nullptr;
};

class SafeTensorsFile {
public:
    SafeTensorsFile() = default;
    ~SafeTensorsFile() { close(); }

    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;

    SafeTensorsFile(SafeTensorsFile&& o) noexcept
        : fd_(o.fd_), map_(o.map_), file_size_(o.file_size_), data_start_(o.data_start_), tensors_(std::move(o.tensors_)) {
        o.fd_ = -1;
        o.map_ = nullptr;
        o.file_size_ = 0;
        o.data_start_ = nullptr;
    }

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("SafeTensors: failed to open " + path);
        struct stat st{};
        if (fstat(fd_, &st) != 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("SafeTensors: fstat failed on " + path);
        }
        file_size_ = static_cast<size_t>(st.st_size);
        if (file_size_ < 8) throw std::runtime_error("SafeTensors: file too small " + path);

        void* m = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (m == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("SafeTensors: mmap failed on " + path);
        }
        map_ = static_cast<const uint8_t*>(m);
        ::madvise(m, file_size_, MADV_SEQUENTIAL);

        uint64_t header_len = 0;
        std::memcpy(&header_len, map_, sizeof(uint64_t));
        if (8 + header_len > file_size_) {
            close();
            throw std::runtime_error("SafeTensors: invalid header length in " + path);
        }
        data_start_ = map_ + 8 + header_len;
        std::string_view header_sv(reinterpret_cast<const char*>(map_ + 8), header_len);
        JsonValue root = parse_json(header_sv);

        for (const auto& [name, val] : root.as_object()) {
            if (name == "__metadata__") continue;
            TensorInfo ti;
            ti.name = name;
            ti.dtype = val.at("dtype").as_string();
            for (const auto& d : val.at("shape").as_array()) {
                ti.shape.push_back(d.as_int());
            }
            const auto& offs = val.at("data_offsets").as_array();
            size_t begin = static_cast<size_t>(offs[0].as_int());
            size_t end = static_cast<size_t>(offs[1].as_int());
            ti.data_offset = begin;
            ti.nbytes = end - begin;
            ti.ptr = data_start_ + begin;
            tensors_.emplace(name, std::move(ti));
        }
    }

    void close() {
        if (map_) {
            ::munmap(const_cast<uint8_t*>(map_), file_size_);
            map_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        file_size_ = 0;
        data_start_ = nullptr;
        tensors_.clear();
    }

    bool has(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const TensorInfo& get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("SafeTensors: missing tensor " + name);
        }
        return it->second;
    }

    const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }

private:
    int fd_ = -1;
    const uint8_t* map_ = nullptr;
    size_t file_size_ = 0;
    const uint8_t* data_start_ = nullptr;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

} // namespace i2m
