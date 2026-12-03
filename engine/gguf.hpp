#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace inkling {

enum GGMLType : uint32_t {
    GGML_TYPE_F32   = 0,
    GGML_TYPE_F16   = 1,
    GGML_TYPE_Q4_0  = 2,
    GGML_TYPE_Q4_1  = 3,
    GGML_TYPE_Q5_0  = 6,
    GGML_TYPE_Q5_1  = 7,
    GGML_TYPE_Q8_0  = 8,
    GGML_TYPE_Q8_1  = 9,
    GGML_TYPE_Q2_K  = 10,
    GGML_TYPE_Q3_K  = 11,
    GGML_TYPE_Q4_K  = 12,
    GGML_TYPE_Q5_K  = 13,
    GGML_TYPE_Q6_K  = 14,
    GGML_TYPE_Q8_K  = 15,
    GGML_TYPE_IQ4_XS = 23,
    GGML_TYPE_BF16  = 30,
    GGML_TYPE_MXFP4 = 39,
    GGML_TYPE_NVFP4 = 40,
};

inline size_t ggml_type_block_size(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32:   return 1;
        case GGML_TYPE_F16:   return 1;
        case GGML_TYPE_BF16:  return 1;
        case GGML_TYPE_Q4_0:  return 32;
        case GGML_TYPE_Q8_0:  return 32;
        case GGML_TYPE_Q4_K:  return 256;
        case GGML_TYPE_Q6_K:  return 256;
        case GGML_TYPE_NVFP4: return 64;
        case GGML_TYPE_MXFP4: return 32;
        default: return 1;
    }
}

inline size_t ggml_type_byte_size(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32:   return 4;
        case GGML_TYPE_F16:   return 2;
        case GGML_TYPE_BF16:  return 2;
        case GGML_TYPE_Q4_0:  return 18;
        case GGML_TYPE_Q8_0:  return 34;
        case GGML_TYPE_Q4_K:  return 144;
        case GGML_TYPE_Q6_K:  return 210;
        case GGML_TYPE_NVFP4: return 36; // 4 UE4M3 scales + 32 packed bytes
        case GGML_TYPE_MXFP4: return 17;
        default: return 0;
    }
}

struct GGUFTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0; // relative to data_offset
    uint64_t abs_offset = 0;
    uint64_t nbytes = 0;
};

struct GGUFValue {
    uint32_t type = 0;
    int64_t i64 = 0;
    uint64_t u64 = 0;
    double f64 = 0.0;
    bool b = false;
    std::string str;
    std::vector<int64_t> arr_i;
    std::vector<double> arr_f;
    std::vector<bool> arr_b;
    std::vector<std::string> arr_s;
};

class GGUFFile {
public:
    int fd = -1;
    void* base = nullptr;
    size_t file_size = 0;
    uint64_t data_offset = 0;
    std::unordered_map<std::string, GGUFValue> kv;
    std::unordered_map<std::string, GGUFTensorInfo> tensors;
    std::vector<std::string> tensor_order;

    GGUFFile() = default;
    ~GGUFFile() { close_file(); }
    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    void close_file() {
        if (base && base != MAP_FAILED) {
            munmap(base, file_size);
            base = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    void open(const std::string& path, bool load_tokenizer_arrays = false) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open GGUF: " + path);
        struct stat st;
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        file_size = (size_t)st.st_size;
        base = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            base = nullptr;
            throw std::runtime_error("mmap failed: " + path);
        }
        madvise(base, file_size, MADV_WILLNEED);

        const uint8_t* p = (const uint8_t*)base;
        const uint8_t* end = p + file_size;
        auto read_pod = [&](auto& v) {
            if (p + sizeof(v) > end) throw std::runtime_error("GGUF truncated");
            std::memcpy(&v, p, sizeof(v));
            p += sizeof(v);
        };
        auto read_str = [&]() -> std::string {
            uint64_t len = 0;
            read_pod(len);
            if (p + len > end) throw std::runtime_error("GGUF string truncated");
            std::string s((const char*)p, (size_t)len);
            p += len;
            return s;
        };

        char magic[4];
        if (p + 4 > end) throw std::runtime_error("GGUF too small");
        std::memcpy(magic, p, 4);
        p += 4;
        if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("Not a GGUF file");

        uint32_t version = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        read_pod(version);
        read_pod(n_tensors);
        read_pod(n_kv);

        auto read_scalar = [&](uint32_t vt, GGUFValue& out, bool store) {
            out.type = vt;
            switch (vt) {
                case 0: { uint8_t x; read_pod(x); if (store) { out.u64 = x; out.i64 = x; } break; }
                case 1: { int8_t x; read_pod(x); if (store) { out.i64 = x; } break; }
                case 2: { uint16_t x; read_pod(x); if (store) { out.u64 = x; out.i64 = x; } break; }
                case 3: { int16_t x; read_pod(x); if (store) { out.i64 = x; } break; }
                case 4: { uint32_t x; read_pod(x); if (store) { out.u64 = x; out.i64 = x; } break; }
                case 5: { int32_t x; read_pod(x); if (store) { out.i64 = x; } break; }
                case 6: { float x; read_pod(x); if (store) { out.f64 = x; } break; }
                case 7: { uint8_t x; read_pod(x); if (store) { out.b = (x != 0); } break; }
                case 8: { std::string s = read_str(); if (store) out.str = std::move(s); break; }
                case 10: { uint64_t x; read_pod(x); if (store) { out.u64 = x; out.i64 = (int64_t)x; } break; }
                case 11: { int64_t x; read_pod(x); if (store) { out.i64 = x; } break; }
                case 12: { double x; read_pod(x); if (store) { out.f64 = x; } break; }
                default: throw std::runtime_error("Unsupported GGUF scalar type: " + std::to_string(vt));
            }
        };

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = read_str();
            uint32_t vt = 0;
            read_pod(vt);
            bool store = load_tokenizer_arrays || (key.rfind("tokenizer.ggml.", 0) != 0) ||
                         key == "tokenizer.ggml.eos_token_id" || key == "tokenizer.ggml.eot_token_id" ||
                         key == "tokenizer.ggml.bos_token_id" || key == "tokenizer.ggml.padding_token_id";
            GGUFValue val;
            val.type = vt;
            if (vt == 9) {
                uint32_t et = 0;
                uint64_t cnt = 0;
                read_pod(et);
                read_pod(cnt);
                if (store) {
                    if (et == 8) val.arr_s.reserve((size_t)cnt);
                    else if (et == 6 || et == 12) val.arr_f.reserve((size_t)cnt);
                    else if (et == 7) val.arr_b.reserve((size_t)cnt);
                    else val.arr_i.reserve((size_t)cnt);
                }
                for (uint64_t j = 0; j < cnt; ++j) {
                    GGUFValue elem;
                    read_scalar(et, elem, store);
                    if (store) {
                        if (et == 8) val.arr_s.push_back(std::move(elem.str));
                        else if (et == 6 || et == 12) val.arr_f.push_back(elem.f64);
                        else if (et == 7) val.arr_b.push_back(elem.b);
                        else val.arr_i.push_back(elem.i64);
                    }
                }
            } else {
                read_scalar(vt, val, store);
            }
            if (store) kv[std::move(key)] = std::move(val);
        }

        uint64_t alignment = 32;
        if (kv.count("general.alignment")) alignment = kv["general.alignment"].u64;

        std::vector<GGUFTensorInfo> list;
        list.reserve((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GGUFTensorInfo ti;
            ti.name = read_str();
            read_pod(ti.n_dims);
            for (uint32_t d = 0; d < ti.n_dims; ++d) read_pod(ti.ne[d]);
            read_pod(ti.type);
            read_pod(ti.offset);
            uint64_t nelems = ti.ne[0] * ti.ne[1] * ti.ne[2] * ti.ne[3];
            size_t bs = ggml_type_block_size(ti.type);
            size_t bsz = ggml_type_byte_size(ti.type);
            if (bsz > 0) ti.nbytes = (nelems / bs) * bsz;
            list.push_back(std::move(ti));
        }

        uint64_t cur = (uint64_t)(p - (const uint8_t*)base);
        data_offset = (cur + alignment - 1) / alignment * alignment;

        for (auto& ti : list) {
            ti.abs_offset = data_offset + ti.offset;
            tensor_order.push_back(ti.name);
            tensors[ti.name] = std::move(ti);
        }
    }

    const GGUFTensorInfo& get_tensor(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    bool has_tensor(const std::string& name) const {
        return tensors.find(name) != tensors.end();
    }

    const void* tensor_ptr(const std::string& name) const {
        const auto& ti = get_tensor(name);
        return (const uint8_t*)base + ti.abs_offset;
    }

    int64_t get_i64(const std::string& k, int64_t def = 0) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second.i64;
    }

    double get_f64(const std::string& k, double def = 0.0) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second.f64;
    }
};

} // namespace inkling
