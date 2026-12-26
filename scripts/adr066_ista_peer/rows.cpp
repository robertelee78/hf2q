// Qualification-only operand transport. No model loader, backend, or inference.
#include <ggml.h>
#include <nlohmann/json.hpp>
#include "build-provenance.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int64_t max_elements = (64 << 20) / sizeof(float);
constexpr int64_t tile_elements = 1 << 18;

int64_t number(const char * text) {
    int64_t value = -1;
    const char * end = text + std::strlen(text);
    auto r = std::from_chars(text, end, value);
    if (r.ec != std::errc{} || r.ptr != end || value < 0) {
        throw std::runtime_error("expected nonnegative integer");
    }
    return value;
}

const ggml_type_traits * traits(int64_t tag) {
    if (tag >= GGML_TYPE_COUNT) throw std::runtime_error("unknown GGML type");
    auto * t = ggml_get_type_traits(static_cast<ggml_type>(tag));
    if (!t->type_name || t->blck_size <= 0 || t->type_size <= 0 ||
            (!t->to_float && tag != GGML_TYPE_F32)) {
        throw std::runtime_error("type has no independent GGML to_float decoder");
    }
    return t;
}

void describe() {
    auto description = nlohmann::json::parse(build_provenance);
    description["types"] = nlohmann::json::object();
    for (int tag = 0; tag < GGML_TYPE_COUNT; ++tag) {
        auto * t = ggml_get_type_traits(static_cast<ggml_type>(tag));
        if (t->type_name && t->blck_size > 0 && t->type_size > 0 &&
                (t->to_float || tag == GGML_TYPE_F32)) {
            description["types"][std::to_string(tag)] = {
                {"name", t->type_name}, {"block_elements", t->blck_size},
                {"block_bytes", t->type_size}};
        }
    }
    std::cout << description.dump() << '\n';
}

void decode(int64_t tag, int64_t count) {
    auto * t = traits(tag);
    if (count <= 0 || count > max_elements || count % t->blck_size) {
        throw std::runtime_error("expected whole blocks within 64 MiB F32 bound");
    }
    const int64_t tile = std::max(t->blck_size,
                                 tile_elements / t->blck_size * t->blck_size);
    // vector storage has sufficient alignment for every packed GGML block.
    std::vector<uint64_t> packed((tile / t->blck_size * t->type_size + 7) / 8);
    std::vector<float> output(tag == GGML_TYPE_F32 ? 0 : tile);
    for (int64_t first = 0; first < count; first += tile) {
        const auto n = std::min(tile, count - first);
        const auto bytes = n / t->blck_size * t->type_size;
        std::cin.read(reinterpret_cast<char *>(packed.data()), bytes);
        if (std::cin.gcount() != static_cast<std::streamsize>(bytes)) {
            throw std::runtime_error("short packed operand");
        }
        if (tag == GGML_TYPE_F32) {
            std::cout.write(reinterpret_cast<const char *>(packed.data()), bytes);
        } else {
            t->to_float(packed.data(), output.data(), n);
            std::cout.write(reinterpret_cast<const char *>(output.data()), n * sizeof(float));
        }
        if (!std::cout) throw std::runtime_error("short decoded operand write");
    }
    if (std::cin.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("trailing packed operand bytes");
    }
}
} // namespace

int main(int argc, char ** argv) {
    try {
        static_assert(sizeof(float) == 4, "requires binary32");
        const uint32_t endian = 1;
        if (*reinterpret_cast<const uint8_t *>(&endian) != 1) {
            throw std::runtime_error("operand transport requires little endian host");
        }
        std::ios::sync_with_stdio(false);
        if (argc == 2 && std::string(argv[1]) == "--describe") {
            describe();
        } else if (argc == 4 && std::string(argv[1]) == "--decode") {
            decode(number(argv[2]), number(argv[3]));
        } else {
            throw std::runtime_error("usage: ista-peer-rows --describe | --decode TAG ELEMENTS < packed > f32le");
        }
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
