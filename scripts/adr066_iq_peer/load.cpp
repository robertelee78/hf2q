// ADR-066 C8b/C9d: developer-only CPU loader. Never create a decoding context,
// warm the vision encoder, or evaluate a graph.
#include <gguf.h>
#include <llama.h>
#include <mtmd.h>
#include <nlohmann/json.hpp>

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using nlohmann::json;

static auto header(const char * path) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> ctx(
        gguf_init_from_file(path, {true, nullptr}), gguf_free);
    if (!ctx) {
        throw std::runtime_error(std::string("cannot read GGUF: ") + path);
    }
    return ctx;
}

static int64_t key(const gguf_context * ctx, const char * name, gguf_type type) {
    const auto i = gguf_find_key(ctx, name);
    if (i < 0 || gguf_get_kv_type(ctx, i) != type) {
        throw std::runtime_error(std::string("missing or mistyped GGUF field: ") + name);
    }
    return i;
}

static json load_pair(const char * projector, std::vector<const char *> shards, const char * draft) {
    if (llama_supports_gpu_offload()) {
        throw std::runtime_error("expected a CPU-only build");
    }
    // The first split carries metadata only. Confirm no member could be
    // silently ignored and observe the wire codecs through the peer GGUF API.
    json types = json::object();
    for (const auto * path : shards) {
        auto ctx = header(path);
        if (path == shards.front() &&
            gguf_get_val_u16(ctx.get(), key(ctx.get(), "split.count", GGUF_TYPE_UINT16)) != shards.size()) {
            throw std::runtime_error("descriptor and GGUF split counts differ");
        }
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx.get()); ++i) {
            types[gguf_get_tensor_name(ctx.get(), i)] = ggml_type_name(gguf_get_tensor_type(ctx.get(), i));
        }
    }

    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.load_mode = draft ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    if (draft) {
        // The real C9d publication is close to the size of physical memory.
        // Map clean pages, without locking or repacking a second weight copy.
        if (!llama_supports_mmap()) {
            throw std::runtime_error("C9d requires CPU mmap");
        }
        params.use_extra_bufts = false;
    }
    params.lazy_mode = LLAMA_LAZY_MODE_OFF;
    params.vocab_only = false;
    params.no_alloc = false;
    params.check_tensors = true;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_splits(shards.data(), shards.size(), params), llama_model_free);
    if (!model || !llama_model_size(model.get())) {
        throw std::runtime_error("peer text weight load failed");
    }
    json metadata = json::object();
    for (auto name : {"general.architecture", "hf2q.quantization.profile", "deepseek41.engram.encoding",
                      "hf2q.imatrix.sha256", "hf2q.imatrix.origin_url", "hf2q.imatrix.bindings",
                      "hf2q.pair_generation", "hf2q.mmproj_sha256"}) {
        if (std::string(name).find("hf2q.imatrix.") == 0 &&
            metadata.at("hf2q.quantization.profile") == "deepseek41-mxfp4") {
            continue; // C9d passes through the original MXFP4 experts.
        }
        const auto n = llama_model_meta_val_str(model.get(), name, nullptr, 0);
        if (n <= 0) {
            throw std::runtime_error(std::string("missing loaded metadata: ") + name);
        }
        std::string value(n, '\0');
        llama_model_meta_val_str(model.get(), name, value.data(), value.size() + 1);
        metadata[name] = std::move(value);
    }

    auto clip = header(projector);
    auto vision = mtmd_context_params_default();
    vision.use_gpu = false;
    vision.warmup = false;
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> ctx(
        mtmd_init_from_file(projector, model.get(), vision), mtmd_free);
    if (!ctx || !mtmd_support_vision(ctx.get())) {
        throw std::runtime_error("peer paired vision projector load failed");
    }
    json result = {
        {"peer_version", llama_version()},
        {"layers", llama_model_n_layer(model.get())},
        {"embedding_length", llama_model_n_embd_inp(model.get())},
        {"model_bytes", llama_model_size(model.get())},
        {"metadata", std::move(metadata)},
        {"types", std::move(types)},
        {"projector_type", gguf_get_val_str(clip.get(), key(clip.get(), "clip.projector_type", GGUF_TYPE_STRING))},
        {"projector_generation", gguf_get_val_str(clip.get(), key(clip.get(), "hf2q.pair_generation", GGUF_TYPE_STRING))},
        {"projector_tensors", gguf_get_n_tensors(clip.get())},
    };
    if (draft) {
        auto meta = header(draft);
        std::unique_ptr<llama_model, decltype(&llama_model_free)> drafter(
            llama_model_load_from_file(draft, params), llama_model_free);
        if (!drafter || !llama_model_size(drafter.get())) {
            throw std::runtime_error("peer DSpark weight load failed");
        }
        result["drafter"] = {
            {"generation", gguf_get_val_str(meta.get(), key(meta.get(), "hf2q.pair_generation", GGUF_TYPE_STRING))},
            {"layers", llama_model_n_layer(drafter.get())},
            {"model_bytes", llama_model_size(drafter.get())},
            {"tensors", gguf_get_n_tensors(meta.get())},
        };
    }
    return result;
}

int main(int argc, char ** argv) {
    const bool reduced = argc > 1 && std::string(argv[1]) == "--reduced";
    const int first = reduced ? 3 : 1;
    if (argc < first + 3) {
        std::cerr << "usage: iq-peer-load [--reduced DSPARK] MMPROJ SHARD1 SHARD2 ...\n";
        return 2;
    }
    llama_backend_init();
    try {
        auto result = load_pair(argv[first], {argv + first + 1, argv + argc}, reduced ? argv[2] : nullptr);
        std::cout << result.dump() << '\n';
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
    return 0;
}
