// ADR-066 C6 developer-only reference fixtures. Never linked into hf2q.
// Peer: 74bca3950054eed1795f525cb9cf06bfe796492d (data/llama_cpp_pin.txt).
// generate_iq.sh binds peer source, linked libraries, flags and fixture hashes.
#include "ggml.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WIDTH 512
#define ROWS 4

static void write_file(const char *dir, const char *name, const void *data, size_t bytes) {
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/%s", dir, name) >= (int) sizeof(path)) exit(2);
    FILE *file = fopen(path, "wb");
    if (!file) { perror(path); exit(1); }
    if (fwrite(data, 1, bytes, file) != bytes || fclose(file)) { perror(path); exit(1); }
}

static void reference(enum ggml_type type, const float *input, const float *weights,
                      int experts, void *output) {
    const int rows = ROWS / experts;
    const size_t stride = ggml_row_size(type, WIDTH) * rows;
    for (int expert = 0; expert < experts; ++expert) {
        size_t written = ggml_quantize_chunk(type, input + expert * rows * WIDTH,
            (char *)output + expert * stride, 0, rows, WIDTH,
            weights ? weights + expert * WIDTH : NULL);
        if (written != stride) { fprintf(stderr, "wrong reference output size\n"); exit(1); }
    }
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <fixture-dir>\n", argv[0]); return 2; }
    // Binary fixtures are explicitly little-endian IEEE-754.
    const uint32_t endian = 1;
    if (*(const uint8_t *)&endian != 1 || sizeof(float) != 4) return 2;
    float input[WIDTH * ROWS], edges[WIDTH * ROWS], weights[WIDTH * 2];
    uint32_t state = 0x066c6001u;
    for (int i = 0; i < WIDTH * ROWS; ++i) {
        state = state * 1664525u + 1013904223u;
        // Exactly F16-representable, so the converter roundtrip cannot
        // obscure expert slicing or introduce a second byte authority.
        input[i] = ((int)((state >> 16) % 1536) - 768) / 256.0f;
        if (i < WIDTH) edges[i] = 0.0f;
        else if (i < 2 * WIDTH) edges[i] = (i % 7 == 0 ? -1 : 1) * 1e-9f;
        else if (i < 3 * WIDTH) edges[i] = (i % 8 == 0 ? -1.0f : 1.0f) * 0.5f;
        else edges[i] = i % 31 == 0 ? -16384.0f : (i % 11 == 0 ? -0.0f : input[i]);
    }
    for (int expert = 0; expert < 2; ++expert) {
        for (int i = 0; i < WIDTH; ++i) {
            weights[expert * WIDTH + i] = (i % 8 == (expert ? 7 : 0))
                ? 64.0f : (float)(1 + (i * 3 + expert) % 13) / 64.0f;
        }
    }
    write_file(argv[1], "iq_c6_input.bin", input, sizeof(input));
    write_file(argv[1], "iq_c6_edges_input.bin", edges, sizeof(edges));
    write_file(argv[1], "iq_c6_imatrix.bin", weights, sizeof(weights));
    const enum ggml_type types[] = {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
        GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S};
    const char *names[] = {"iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s"};
    for (int t = 0; t < 5; ++t) {
        enum ggml_type type = types[t];
        ggml_quantize_init(type);
        const size_t bytes = ggml_row_size(type, WIDTH) * ROWS;
        void *output = malloc(bytes);
        if (!output) return 1;
        char name[128];
        reference(type, input, weights, 1, output);
        snprintf(name, sizeof(name), "%s_c6_im_expected.bin", names[t]);
        write_file(argv[1], name, output, bytes);
        reference(type, edges, weights, 1, output);
        snprintf(name, sizeof(name), "%s_c6_edges_im_expected.bin", names[t]);
        write_file(argv[1], name, output, bytes);
        reference(type, input, weights, 2, output);
        snprintf(name, sizeof(name), "%s_c6_experts_expected.bin", names[t]);
        write_file(argv[1], name, output, bytes);
        // The zero-count expert convention in the peer loader is unit weights.
        float unobserved[WIDTH * 2];
        memcpy(unobserved, weights, sizeof(unobserved));
        for (int i = WIDTH; i < WIDTH * 2; ++i) unobserved[i] = 1.0f;
        reference(type, input, unobserved, 2, output);
        snprintf(name, sizeof(name), "%s_c6_unobserved_expected.bin", names[t]);
        write_file(argv[1], name, output, bytes);
        if (!ggml_quantize_requires_imatrix(type)) {
            reference(type, input, NULL, 1, output);
            snprintf(name, sizeof(name), "%s_c6_noim_expected.bin", names[t]);
            write_file(argv[1], name, output, bytes);
            reference(type, edges, NULL, 1, output);
            snprintf(name, sizeof(name), "%s_c6_edges_noim_expected.bin", names[t]);
            write_file(argv[1], name, output, bytes);
        }
        free(output);
    }
    ggml_quantize_free();
    return 0;
}
