// Probability arithmetic from b13708 server-common.cpp::get_token_probabilities
// and server-task.cpp::completion_token_output::logarithm. No inference engine.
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
#include "llama.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;
static void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}
int main(int argc, char ** argv) {
    try {
        require(argc == 3, "usage: probabilities RAW_F32LE N_TOP");
        constexpr size_t vocab = 129280, row_bytes = vocab * sizeof(float);
        const uint16_t endian = 1;
        require(*reinterpret_cast<const unsigned char *>(&endian) == 1 && sizeof(float) == 4 &&
                std::numeric_limits<float>::is_iec559, "requires little-endian IEEE F32");
        size_t used = 0;
        const unsigned long n_top = std::stoul(argv[2], &used);
        require(used == std::string(argv[2]).size() && n_top > 0 && n_top <= vocab, "invalid N_TOP");
        std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
        require(bool(input), "cannot open raw rows");
        const auto extent = input.tellg();
        require(extent > 0 && uint64_t(extent) % row_bytes == 0, "invalid raw row extent");
        input.seekg(0);
        json result{{"schema", "hf2q/adr066-m2-raw-toplogprobs-v1"}, {"vocab", vocab},
                    {"n_top", n_top}, {"rows", json::array()}};
        std::vector<float> logits(vocab);
        std::vector<llama_token_data> cur(vocab);
        for (uint64_t row = 0; row < uint64_t(extent) / row_bytes; ++row) {
            require(bool(input.read(reinterpret_cast<char *>(logits.data()), row_bytes)), "truncated raw row");
            size_t argmax = 0;
            for (size_t token = 0; token < vocab; ++token) {
                require(std::isfinite(logits[token]), "nonfinite raw logit");
                cur[token] = llama_token_data{llama_token(token), logits[token], 0.0f};
                if (logits[token] > logits[argmax]) argmax = token;
            }
            // Keep partial_sort and its tail permutation: even the float sum's
            // order must match the unchanged server's pre-sampling probabilities.
            std::partial_sort(cur.begin(), cur.begin() + n_top, cur.end(),
                [](const llama_token_data & a, const llama_token_data & b) { return a.logit > b.logit; });
            const float max_l = cur[0].logit;
            float cum_sum = 0.0f;
            for (auto & token : cur) {
                token.p = expf(token.logit - max_l);
                cum_sum += token.p;
            }
            for (auto & token : cur) token.p /= cum_sum;
            json top = json::array();
            for (size_t index = 0; index < n_top; ++index) {
                const float p = cur[index].p;
                const float logprob = p == 0.0f ? std::numeric_limits<float>::lowest() : std::log(p);
                top.push_back({{"id", cur[index].id}, {"logprob", logprob}});
            }
            result["rows"].push_back({{"row", row}, {"argmax", argmax}, {"top_logprobs", top}});
        }
        std::cout << result.dump() << '\n';
        require(bool(std::cout), "probability output failed");
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "m2-probabilities: " << error.what() << '\n';
        return 1;
    }
}
