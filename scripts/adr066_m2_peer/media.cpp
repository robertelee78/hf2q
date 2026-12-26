// Native prefix path against unchanged b13708 libmtmd/common/llama.
// Stock server mtmd setup and mtmd_helper_eval_chunks are the policy authority.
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
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "nlohmann/json.hpp"
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

using json = nlohmann::json;
static void require(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}
static void write_row(std::ofstream & raw, llama_context * ctx, int32_t batch_index, int32_t vocab) {
    const float * row = llama_get_logits_ith(ctx, batch_index);
    require(row != nullptr, "missing selected mtmd/continuation logits");
    for (int32_t i = 0; i < vocab; ++i) require(std::isfinite(row[i]), "nonfinite raw logits");
    raw.write(reinterpret_cast<const char *>(row), size_t(vocab) * sizeof(float));
    raw.flush();
    require(bool(raw), "raw output write failed");
}
int main(int argc, char ** argv) {
    try {
        require(argc >= 6, "usage: media-collector LEDGER RAW SCHEDULE [--inspect-prefix] -- COMMON_ARGS");
        const bool inspect_prefix = std::string(argv[4]) == "--inspect-prefix";
        const int separator = inspect_prefix ? 5 : 4;
        require(argc >= separator + 2 && std::string(argv[separator]) == "--", "missing common CLI separator");
        const uint16_t endian = 1;
        require(*reinterpret_cast<const unsigned char *>(&endian) == 1 && sizeof(float) == 4 &&
                std::numeric_limits<float>::is_iec559, "requires little-endian IEEE F32 host");
        std::ifstream ledger(argv[1]);
        json transport;
        ledger >> transport;
        require(transport.at("schema") == "hf2q/adr066-m2-peer-media-case-v1", "invalid media transport schema");
        const auto & frozen = transport.at("case");
        const auto & expected_settings = transport.at("settings");
        const auto & response = frozen.at("response_ids");
        const auto & positions = frozen.at("positions");
        require(response.is_array() && positions.is_array() && !response.empty() &&
                response.size() <= INT32_MAX && positions.size() == response.size(), "invalid response geometry");
        for (size_t i = 0; i < response.size(); ++i) {
            require(response[i].is_number_integer() && response[i] >= 0 && response[i] < 129280 &&
                    positions[i].is_number_integer() && positions[i] == i + 1, "all response positions must be present in order");
        }
        common_params params;
        params.escape = false;
        common_init();
        std::vector<char *> args{argv[0]};
        for (int i = separator + 1; i < argc; ++i) args.push_back(argv[i]);
        require(common_params_parse(static_cast<int>(args.size()), args.data(), params, LLAMA_EXAMPLE_SERVER),
                "stock server argument parsing failed");
        require(params.prompt.empty() && !params.embedding && !params.check && !params.no_mmproj &&
                params.mmproj.url.empty(), "incompatible prompt/embedding/projector setting");
        const std::string projector = frozen.at("mmproj").at("path");
        require(params.mmproj.path.empty() || std::filesystem::equivalent(params.mmproj.path, projector),
                "CLI projector differs from frozen projector");
        params.mmproj.path = projector;
        llama_backend_init();
        llama_numa_init(params.numa);
        {
            common_init_result_ptr init = common_init_from_params(params);
            llama_model * model = init->model();
            llama_context * ctx = init->context();
            require(model && ctx, "stock initialization failed");
            const auto vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
            require(vocab == 129280 && llama_get_causal_attn(ctx) && llama_get_memory(ctx),
                    "requires causal decoder with memory and vocabulary 129280");
            const auto n_batch = llama_n_batch(ctx);
            require(llama_n_ctx(ctx) == expected_settings.at("n_ctx").get<uint32_t>() &&
                    n_batch == expected_settings.at("n_batch").get<uint32_t>() &&
                    llama_n_ubatch(ctx) == expected_settings.at("n_ubatch").get<uint32_t>(),
                    "resolved sizes differ from immutable binding");
            const auto & tokenization = frozen.at("tokenization");
            const std::string marker = tokenization.at("media_marker");
            mtmd_context_params mparams = mtmd_context_params_default();
            // Exact server-context.cpp setup; no custom projector numerical policy.
            mparams.use_gpu = params.mmproj_use_gpu;
            mparams.device = params.mmproj_device;
            mparams.print_timings = false;
            mparams.n_threads = params.cpuparams.n_threads;
            mparams.flash_attn_type = params.flash_attn_type;
            mparams.warmup = params.warmup;
            mparams.image_min_tokens = params.image_min_tokens;
            mparams.image_max_tokens = params.image_max_tokens;
            mparams.batch_max_tokens = params.mtmd_batch_max_tokens;
            mparams.media_marker = marker.c_str();
            const auto usage = mtmd_get_memory_usage(projector.c_str(), mparams);
            // This path requires causal attention + memory above, so the server's
            // use_mixed_batch() is false. Reproduce its non-causal-image cap.
            if (usage.use_non_causal && usage.image_max_tokens > int(llama_n_ubatch(ctx))) {
                mparams.image_max_tokens = llama_n_ubatch(ctx);
                mparams.image_min_tokens = std::min(mparams.image_min_tokens, mparams.image_max_tokens);
            }
            std::unique_ptr<mtmd_context, decltype(&mtmd_free)> mctx(
                    mtmd_init_from_file(projector.c_str(), model, mparams), mtmd_free);
            require(bool(mctx), "stock mtmd initialization failed");
            std::vector<std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>> owned;
            std::vector<const mtmd_bitmap *> bitmaps;
            const auto opt = mtmd_helper_init_opt_default();
            for (const auto & media : frozen.at("media")) {
                std::ifstream file(media.at("path").get<std::string>(), std::ios::binary | std::ios::ate);
                require(bool(file) && file.tellg() > 0, "cannot read frozen image");
                std::vector<unsigned char> bytes(static_cast<size_t>(file.tellg()));
                file.seekg(0);
                require(bool(file.read(reinterpret_cast<char *>(bytes.data()), bytes.size())), "truncated frozen image");
                mtmd_helper_media_meta meta{};
                require(mtmd_helper_get_media_meta(bytes.data(), bytes.size(), opt, &meta) == 0 &&
                        meta.type == MTMD_HELPER_MEDIA_TYPE_IMAGE, "only still images supported; no audio/video path");
                auto bitmap = mtmd_helper_bitmap_init_from_buf(mctx.get(), bytes.data(), bytes.size(), false, opt);
                if (bitmap.video_ctx) mtmd_helper_video_free(bitmap.video_ctx);
                require(bitmap.bitmap && !bitmap.video_ctx && !mtmd_bitmap_is_audio(bitmap.bitmap), "image decode failed");
                owned.emplace_back(bitmap.bitmap, mtmd_bitmap_free);
                bitmaps.push_back(bitmap.bitmap);
            }
            const std::string prompt = frozen.at("prompt_utf8");
            mtmd_input_text text{prompt.data(), prompt.size(), tokenization.at("add_special").get<bool>(),
                                 tokenization.at("parse_special").get<bool>()};
            std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
                    mtmd_input_chunks_init(), mtmd_input_chunks_free);
            require(mtmd_tokenize(mctx.get(), chunks.get(), &text, bitmaps.data(), bitmaps.size()) == 0,
                    "native mtmd tokenization failed");
            json observed = json::array();
            int64_t n_past = 0;
            uint64_t n_tokens = 0;
            for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
                const auto chunk = mtmd_input_chunks_get(chunks.get(), i);
                const auto type = mtmd_input_chunk_get_type(chunk);
                const auto count = mtmd_input_chunk_get_n_tokens(chunk);
                const auto n_pos = mtmd_input_chunk_get_n_pos(chunk);
                require(type == MTMD_INPUT_CHUNK_TYPE_TEXT || type == MTMD_INPUT_CHUNK_TYPE_IMAGE, "non-image media chunk");
                json item{{"type", type == MTMD_INPUT_CHUNK_TYPE_TEXT ? "text" : "image"},
                          {"token_count", type == MTMD_INPUT_CHUNK_TYPE_TEXT ? count : 0},
                          {"embedding_count", type == MTMD_INPUT_CHUNK_TYPE_IMAGE ? count : 0},
                          {"start_n_past", n_past}, {"n_pos", n_pos}};
                if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                    size_t actual = 0;
                    const auto ids = mtmd_input_chunk_get_tokens_text(chunk, &actual);
                    require(actual == count && (actual == 0 || ids), "invalid native text chunk");
                    item["ids"] = json::array();
                    for (size_t j = 0; j < actual; ++j) item["ids"].push_back(ids[j]);
                }
                observed.push_back(item);
                require(n_pos >= 0, "negative native chunk position extent");
                n_past += n_pos;
                n_tokens += count;
            }
            if (inspect_prefix) {
                std::ofstream inspection(argv[3], std::ios::out | std::ios::trunc);
                inspection << json{{"schema", "hf2q/adr066-m2-native-prefix-inspection-v1"},
                    {"chunks", observed}, {"n_past", n_past}, {"n_tokens", n_tokens},
                    {"n_ctx", llama_n_ctx(ctx)}, {"n_batch", n_batch},
                    {"n_ubatch", llama_n_ubatch(ctx)},
                    {"evaluated", false}}.dump() << '\n';
                inspection.flush();
                require(bool(inspection), "prefix inspection write failed");
            } else {
            require(observed == frozen.at("chunks"), "native chunks/IDs/positions differ from frozen ledger");
            require(!observed.empty() && observed.back().at("type") == "text" &&
                    observed.back().at("token_count").get<size_t>() > 0,
                    "whole-prefix helper cannot return genuine final text logit: final native chunk is image/empty");
            require(uint64_t(n_past) + response.size() - 1 <= llama_n_ctx(ctx) &&
                    n_tokens + response.size() - 1 <= llama_n_ctx(ctx), "prefix/response exceeds context; no shifting");
            std::ofstream raw(argv[2], std::ios::binary | std::ios::trunc);
            std::ofstream schedule(argv[3], std::ios::trunc);
            require(bool(raw) && bool(schedule), "cannot open media output");
            schedule << json{{"type", "settings"}, {"n_ctx", llama_n_ctx(ctx)}, {"n_batch", n_batch},
                {"n_ubatch", llama_n_ubatch(ctx)}, {"vocab", vocab},
                {"cache_type_k", ggml_type_name(params.cache_type_k)}, {"cache_type_v", ggml_type_name(params.cache_type_v)},
                {"flash_attn", llama_flash_attn_type_name(params.flash_attn_type)},
                {"internal_ubatch_schedule", "not exposed by published engine API"},
                {"mtmd", {{"use_gpu", mparams.use_gpu}, {"device", mparams.device ? ggml_backend_dev_name(mparams.device) : "default"},
                           {"n_threads", mparams.n_threads}, {"warmup", mparams.warmup},
                           {"image_min_tokens", mparams.image_min_tokens}, {"image_max_tokens", mparams.image_max_tokens},
                           {"batch_max_tokens", mparams.batch_max_tokens}}}}.dump() << '\n';
            llama_pos new_n_past = 0;
            require(mtmd_helper_eval_chunks(mctx.get(), ctx, chunks.get(), 0, 0, n_batch, true, &new_n_past) == 0,
                    "stock whole-prefix mtmd helper failed");
            require(new_n_past == n_past, "native helper returned different positional extent");
            // The helper requests only its final text output. Negative -1 is the
            // public API's last output row, not a guessed positive batch index.
            write_row(raw, ctx, -1, vocab);
            schedule << json{{"type", "prefix"}, {"method", "mtmd_helper_eval_chunks"}, {"chunks", observed},
                {"start_n_past", 0}, {"new_n_past", new_n_past}, {"n_batch", n_batch}, {"logits_last", true},
                {"internal_submissions", "unobserved inside published mtmd helper"},
                {"output", {{"position", 1}, {"logits_query_index", -1}}}}.dump() << '\n';
            schedule.flush();
            common_batch batch(ctx);
            for (size_t i = 0; i + 1 < response.size(); ++i) {
                batch.clear();
                batch.add(response[i].get<llama_token>(), new_n_past, 0, true);
                require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "scalar forced response decode failed");
                write_row(raw, ctx, 0, vocab);
                schedule << json{{"type", "piece"}, {"phase", "continuation"}, {"response_input_index", i},
                    {"start_n_past", new_n_past}, {"count", 1},
                    {"outputs", json::array({{{"position", i + 2}, {"batch_index", 0}, {"output_index", 0}}})}}.dump() << '\n';
                schedule.flush();
                require(bool(schedule), "media schedule write failed");
                ++new_n_past;
            }
            require(bool(schedule), "media schedule write failed");
            }
        }
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "m2-peer-media: " << error.what() << '\n';
        return 1;
    }
}
