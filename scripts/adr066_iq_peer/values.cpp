// ADR-066 C10: compare reduced storage to audited C9a payloads, without inference.
#include <ggml.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>
#include <unistd.h>

namespace {
constexpr int64_t block = 256;
constexpr int64_t chunk_blocks = 4096;
constexpr int64_t tile_blocks = 16;
constexpr int64_t max_stride = 8 * 33; // eight fork MXFP8 groups per block

struct Payload {
    int fd;
    off_t offset;
    int64_t stride;

    void read(uint8_t * out, int64_t first, int64_t count) const {
        off_t pos = offset + first * stride;
        size_t left = count * stride;
        while (left) {
            const auto n = pread(fd, out, left, pos);
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::system_error(errno, std::generic_category(), "pread");
            }
            if (!n) throw std::runtime_error("truncated payload at byte " + std::to_string(pos));
            left -= n;
            pos += n;
            out += n;
        }
    }
};

struct Request {
    int64_t index, blocks;
    Payload source, target;
    ggml_to_float_t decode;
};

template<class T>
T number(const std::string & token) {
    T value;
    const char * end = token.data() + token.size();
    const auto result = std::from_chars(token.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 0) {
        throw std::runtime_error("expected a nonnegative integer");
    }
    return value;
}

Request parse(const std::string & line) {
    std::istringstream input(line);
    std::string index, src, src_offset, original, dst, dst_offset, reduced, size, extra;
    if (!(input >> index >> src >> src_offset >> original >> dst >> dst_offset >> reduced >> size) ||
        input >> extra) {
        throw std::runtime_error("expected index, source and target fd/offset/dtype, element count");
    }
    const auto values = number<int64_t>(size);
    if (!values || values % block) throw std::runtime_error("expected whole 256-element blocks");
    const bool fp4 = original == "MXFP4";
    ggml_type type;
    if (fp4 && reduced == "IQ2_XXS") type = GGML_TYPE_IQ2_XXS;
    else if (fp4 && reduced == "IQ2_S") type = GGML_TYPE_IQ2_S;
    else if (fp4 && reduced == "IQ3_XXS") type = GGML_TYPE_IQ3_XXS;
    else if (fp4 && reduced == "IQ3_S") type = GGML_TYPE_IQ3_S;
    else if (original == "MXFP8" && reduced == "Q5_K") type = GGML_TYPE_Q5_K;
    else if (original == "MXFP8" && reduced == "Q6_K") type = GGML_TYPE_Q6_K;
    else throw std::runtime_error("unsupported source/target pair");

    const auto * traits = ggml_get_type_traits(type);
    if (!traits->to_float || traits->blck_size != block || traits->type_size > max_stride) {
        throw std::runtime_error("unexpected peer codec");
    }
    Request r{number<int64_t>(index), values / block,
              {number<int>(src), number<off_t>(src_offset), fp4 ? 8 * 17 : 8 * 33},
              {number<int>(dst), number<off_t>(dst_offset), static_cast<int64_t>(traits->type_size)},
              traits->to_float};
    for (const auto & p : {r.source, r.target}) {
        if (r.blocks > (std::numeric_limits<off_t>::max() - p.offset) / p.stride) {
            throw std::runtime_error("payload extent overflow");
        }
    }
    return r;
}

struct Stats {
    int64_t changed = 0;
    double max_abs = 0, squared_error = 0, squared_reference = 0;

    void add(double x, double y) {
        const double error = x - y;
        changed += error != 0;
        max_abs = std::max(max_abs, std::abs(error));
        squared_error += error * error;
        squared_reference += x * x;
    }

    void merge(const Stats & s) {
        changed += s.changed;
        max_abs = std::max(max_abs, s.max_abs);
        squared_error += s.squared_error;
        squared_reference += s.squared_reference;
    }
};

// Decode C9a in binary64, including E8M0 0 and 254. The peer's type 43
// is not the fork's scaled 32-lane layout and must never decode this input.
constexpr double fp4[] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
const auto fp8 = [] {
    std::array<double, 256> table{};
    for (int i = 0; i < 127; ++i) {
        const int e = i >> 3;
        table[i] = e ? std::ldexp(8 + (i & 7), e - 10) : i / 512.;
        table[i + 128] = -table[i];
    }
    table[127] = table[255] = std::numeric_limits<double>::quiet_NaN();
    return table;
}();
constexpr auto scales = [] {
    std::array<double, 255> table{};
    double scale = 0x1p-127;
    for (auto & value : table) {
        value = scale;
        scale *= 2;
    }
    return table;
}();

template<bool is_fp4>
Stats compare_tile(const uint8_t * source, const float * target, int64_t values) {
    Stats low, high;
    for (int64_t i = 0; i < values; i += 32) {
        const auto exponent = *source++;
        if (exponent == 255) throw std::runtime_error("reserved E8M0 exponent");
        const double scale = scales[exponent];
        for (int j = 0; j < 16; ++j) {
            const auto code = source[j];
            if constexpr (is_fp4) {
                // GGUF byte j carries lanes j and j+16, not adjacent HF lanes.
                low.add(fp4[code & 15] * scale, target[i + j]);
                high.add(fp4[code >> 4] * scale, target[i + j + 16]);
            } else {
                low.add(fp8[code] * scale, target[i + j]);
                high.add(fp8[source[j + 16]] * scale, target[i + j + 16]);
            }
        }
        source += is_fp4 ? 16 : 32;
    }
    low.merge(high);
    // Any E4M3FN NaN or nonfinite peer value poisons the sum of squares.
    if (!std::isfinite(low.squared_error)) throw std::runtime_error("nonfinite decoded value");
    return low;
}

struct Scratch {
    uint8_t source[chunk_blocks * max_stride];
    alignas(64) uint8_t target[chunk_blocks * max_stride];
    alignas(64) float decoded[tile_blocks * block];
};

Stats measure(const Request & r, int64_t first, Scratch & buf) {
    const auto count = std::min(chunk_blocks, r.blocks - first);
    r.source.read(buf.source, first, count);
    r.target.read(buf.target, first, count);
    Stats result;
    for (int64_t i = 0; i < count; i += tile_blocks) {
        const auto values = std::min(tile_blocks, count - i) * block;
        r.decode(buf.target + i * r.target.stride, buf.decoded, values);
        const auto * src = buf.source + i * r.source.stride;
        result.merge(r.source.stride == 8 * 17 ? compare_tile<true>(src, buf.decoded, values)
                                              : compare_tile<false>(src, buf.decoded, values));
    }
    return result;
}

// Reuse workers across tensors. Schedule chunks dynamically, but fold bounded
// batches in file order so scheduling cannot affect the reported floating sums.
class Workers {
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable work, idle;
    const Request * request = nullptr;
    std::array<Stats, 1024> results;
    int64_t base = 0, next = 0, end = 0, running = 0;
    bool stopping = false;
    std::exception_ptr error;

    void run() {
        std::unique_ptr<Scratch> scratch;
        std::unique_lock lock(mutex);
        for (;;) {
            work.wait(lock, [&] { return stopping || next < end; });
            if (stopping) return;
            const auto slot = next++;
            ++running;
            lock.unlock();
            std::exception_ptr failure;
            try {
                if (!scratch) scratch.reset(new Scratch);
                results[slot] = measure(*request, (base + slot) * chunk_blocks, *scratch);
            } catch (...) {
                failure = std::current_exception();
            }
            lock.lock();
            if (failure) {
                error = failure;
                next = end;
            }
            if (--running == 0 && next == end) idle.notify_one();
        }
    }

public:
    ~Workers() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        work.notify_all();
        for (auto & t : threads) t.join();
    }

    Stats compare(const Request & r) {
        const auto chunks = 1 + (r.blocks - 1) / chunk_blocks;
        const auto limit = std::clamp(std::thread::hardware_concurrency(), 1u, 64u);
        const size_t count = std::min<int64_t>(chunks, limit);
        while (threads.size() < count) threads.emplace_back(&Workers::run, this);
        std::unique_lock lock(mutex);
        request = &r;
        Stats result;
        for (base = 0; base < chunks; base += end) {
            next = 0;
            end = std::min<int64_t>(chunks - base, results.size());
            work.notify_all();
            idle.wait(lock, [&] { return next == end && !running; });
            if (error) std::rethrow_exception(error);
            for (int64_t i = 0; i < end; ++i) result.merge(results[i]);
        }
        return result;
    }
};
} // namespace

int main(int argc, char **) {
    if (argc != 1) {
        std::cerr << "usage: iq-peer-values < records\n";
        return 2;
    }
    size_t line = 0;
    try {
        Workers workers;
        char buffer[256];
        while (std::cin.getline(buffer, sizeof(buffer))) {
            ++line;
            // getline counts the delimiter when it is present. Preserve embedded
            // NULs so a malformed token cannot truncate the record unnoticed.
            const auto length = std::cin.gcount() - (std::cin.eof() ? 0 : 1);
            const auto r = parse(std::string(buffer, length));
            const auto s = workers.compare(r);
            const nlohmann::json result = {
                {"index", r.index}, {"values", r.blocks * block}, {"changed", s.changed},
                {"max_abs", s.max_abs}, {"squared_error", s.squared_error},
                {"squared_reference", s.squared_reference},
            };
            if (!(std::cout << result.dump() << std::endl)) throw std::runtime_error("output failed");
        }
        if (!line || !std::cin.eof() || std::cin.bad()) throw std::runtime_error("empty or invalid input");
    } catch (const std::exception & e) {
        std::cerr << "iq-peer-values: record " << line << ": " << e.what() << '\n';
        return 1;
    }
}
