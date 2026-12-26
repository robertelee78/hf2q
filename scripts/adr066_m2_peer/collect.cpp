// Derived from b13708 tools/results/results.cpp, commit
// 237d04487aef89b40e1b564bda5843308ac71b48 (MIT, upstream LICENSE).
// Only decode scheduling/output selection and streaming storage differ.
/*
MIT License
Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include "common.h"
#include "arg.h"
#include "llama.h"
#include "nlohmann/json.hpp"
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using json = nlohmann::ordered_json;
static void require(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}
static uint32_t u32(std::istream & in) {
    unsigned char b[4];
    require(bool(in.read(reinterpret_cast<char *>(b), 4)), "truncated ledger");
    return uint32_t(b[0]) | uint32_t(b[1]) << 8 | uint32_t(b[2]) << 16 | uint32_t(b[3]) << 24;
}
int main(int argc, char ** argv) {
    try {
        // Private transport arguments precede '--'; remaining argv is stock common CLI.
        require(argc >= 6 && std::string(argv[4]) == "--", "usage: collector LEDGER RAW SCHEDULE -- COMMON_ARGS");
        const uint16_t endian = 1;
        require(*reinterpret_cast<const unsigned char *>(&endian) == 1 && sizeof(float) == 4 &&
                std::numeric_limits<float>::is_iec559, "requires little-endian IEEE F32 host");
        std::ifstream ledger(argv[1], std::ios::binary);
        char magic[8];
        require(bool(ledger.read(magic, 8)) && std::string(magic, 8) == "M2PEER1\n", "invalid ledger magic");
        const uint32_t count = u32(ledger), n_selected = u32(ledger);
        const uint32_t expected_ctx = u32(ledger), expected_batch = u32(ledger), expected_ubatch = u32(ledger);
        const uint32_t prompt_tokens = u32(ledger);
        require(count > 0 && count <= INT32_MAX && n_selected > 0 && n_selected <= count &&
                count <= expected_ctx && expected_ctx <= INT32_MAX &&
                expected_ubatch > 0 && expected_ubatch <= expected_batch && expected_batch <= expected_ctx &&
                prompt_tokens > 0 && prompt_tokens <= count,
                "invalid ledger geometry");
        ledger.seekg(0, std::ios::end);
        require(ledger.tellg() == std::streamoff(32 + 4 * (uint64_t(count) + n_selected)), "ledger extent mismatch");
        ledger.seekg(32);
        std::vector<llama_token> ids(count);
        for (auto & id : ids) {
            const uint32_t value = u32(ledger);
            require(value < 129280, "token ID outside required vocabulary");
            id = static_cast<llama_token>(value);
        }
        std::vector<uint32_t> positions(n_selected);
        uint32_t previous = 0;
        for (auto & position : positions) {
            position = u32(ledger);
            require(position > previous && position <= count, "positions must be increasing, unique, and in range");
            previous = position;
        }
        require(ledger.peek() == std::char_traits<char>::eof(), "extra ledger bytes");
        common_params params;
        params.escape = false;
        common_init();
        std::vector<char *> args{argv[0]};
        for (int i = 5; i < argc; ++i) args.push_back(argv[i]);
        require(common_params_parse(static_cast<int>(args.size()), args.data(), params, LLAMA_EXAMPLE_RESULTS),
                "stock common argument parsing failed (required server setting may be unsupported)");
        require(params.mmproj.path.empty() && params.prompt.empty() && !params.embedding && !params.check,
                "media, text parsing, embeddings and stock check mode are not supported");
        llama_backend_init();
        llama_numa_init(params.numa);
        {
            common_init_result_ptr init = common_init_from_params(params);
            llama_model * model = init->model();
            llama_context * ctx = init->context();
            require(model && ctx, "stock initialization failed");
            const auto vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
            require(vocab == 129280, "unexpected vocabulary (requires 129280)");
            require(llama_n_ctx(ctx) == expected_ctx && llama_n_batch(ctx) == expected_batch &&
                    llama_n_ubatch(ctx) == expected_ubatch, "resolved sizes differ from immutable binding");
            require(count <= llama_n_ctx(ctx), "ledger exceeds context; no shifting permitted");
            require(llama_get_causal_attn(ctx), "requires causal text decode");
            for (auto id : ids) require(id >= 0 && id < vocab, "token ID outside vocabulary");
            const auto batch_size = llama_n_batch(ctx);
            require(batch_size > 0, "invalid resolved batch size");
            std::ofstream raw(argv[2], std::ios::binary | std::ios::trunc);
            std::ofstream schedule(argv[3], std::ios::trunc);
            require(bool(raw) && bool(schedule), "cannot open output");
            json settings{{"type", "settings"}, {"n_ctx", llama_n_ctx(ctx)}, {"n_batch", batch_size},
                {"n_ubatch", llama_n_ubatch(ctx)}, {"cache_type_k", ggml_type_name(params.cache_type_k)},
                {"cache_type_v", ggml_type_name(params.cache_type_v)},
                {"flash_attn", llama_flash_attn_type_name(params.flash_attn_type)},
                {"internal_ubatch_schedule", "not exposed by published engine API"},
                {"vocab", vocab}};
            schedule << settings.dump() << '\n';
            size_t selected = 0;
            common_batch batch(ctx);
            for (uint32_t start = 0; start < count;) {
                const bool prefill = start < prompt_tokens;
                const uint32_t size = prefill ? std::min(batch_size, prompt_tokens - start) : 1;
                batch.clear();
                size_t next = selected;
                json outputs = json::array();
                for (uint32_t local = 0; local < size; ++local) {
                    const uint32_t position = start + local + 1;
                    const bool output = next < positions.size() && positions[next] == position;
                    batch.add(ids[start + local], start + local, 0, output);
                    if (output) {
                        outputs.push_back({{"position", position}, {"batch_index", local},
                                           {"output_index", next - selected}});
                        ++next;
                    }
                }
                require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode failed; no batch-size retry");
                for (const auto & output : outputs) {
                    // Positive index is the batch token index, NOT compact output rank:
                    // llama-context.cpp::output_resolve_row maps output_ids[index].
                    const float * row = llama_get_logits_ith(ctx, output.at("batch_index").get<int32_t>());
                    require(row != nullptr, "missing selected logits");
                    for (int32_t token = 0; token < vocab; ++token) require(std::isfinite(row[token]), "nonfinite raw logits");
                    raw.write(reinterpret_cast<const char *>(row), size_t(vocab) * sizeof(float));
                    require(bool(raw), "raw output write failed");
                }
                raw.flush();
                schedule << json{{"type", "piece"}, {"phase", prefill ? "prefill" : "continuation"},
                                 {"start", start}, {"count", size}, {"outputs", outputs}}.dump() << '\n';
                schedule.flush();
                require(bool(raw) && bool(schedule), "output flush failed");
                selected = next;
                start += size;
            }
            require(selected == positions.size(), "missing selected positions");
        }
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "m2-peer: " << error.what() << '\n';
        return 1;
    }
}
