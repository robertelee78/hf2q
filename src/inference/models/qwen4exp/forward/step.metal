#include <metal_stdlib>
using namespace metal;

// Several steps of graph.metal in one, for windows of few rows on newer GPUs.
// A file of its own: a GPU that cannot build it keeps the separate steps. The
// helpers here are those of graph.metal.
struct Params { uint rows, a, b, c; };

static inline float logistic(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float silu(float x) { return x * logistic(x); }

// q4_conv, q4_decay, q4_scan and q4_delta_out for a window of one row, with
// the same bits: every sum has the same lanes in the same order. A threadgroup
// has one value head, a SIMD group four of its columns.
kernel void q4_delta(device const float *x [[buffer(1)]], device const float *wc [[buffer(2)]],
                     device const float *history [[buffer(3)]], device float *tails [[buffer(4)]],
                     device const float *rates [[buffer(5)]], device const float *a_file [[buffer(6)]],
                     device const float *bias [[buffer(7)]], device const float *wn [[buffer(8)]],
                     device const packed_float4 *initial [[buffer(9)]],
                     device packed_float4 *state [[buffer(10)]], device float *out [[buffer(11)]],
                     uint head [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 qkv[3][32];
    threadgroup float ys[128];
    threadgroup float2 rate[1];
    uint base = (head * 128 + lane * 4) * 32 + sg;
    float4 s[4];
    for (uint i = 0; i < 4; ++i) s[i] = float4(initial[base + i * 32]);
    if (sg < 3) {
        // 16 heads of queries, 16 of keys, 32 of values. Two value heads share
        // a key head; the first one keeps its tails.
        uint first = (sg == 2 ? 32 + head : sg * 16 + head % 16) * 128 + lane * 4;
        float4 z;
        for (uint i = 0; i < 4; ++i) {
            uint c = first + i;
            float4 v = float4(history[c * 4 + 1], history[c * 4 + 2], history[c * 4 + 3], x[c]);
            float y = 0;
            for (uint k = 0; k < 4; ++k) y += v[k] * wc[c * 4 + k];
            z[i] = silu(y);
            if (sg == 2 || head < 16) for (uint k = 0; k < 4; ++k) tails[c * 4 + k] = v[k];
        }
        if (sg < 2) {
            float n = rsqrt(simd_sum(dot(z, z)) + 1e-6f);
            z *= sg == 0 ? n * 0.08838834764831845f : n;
        }
        qkv[sg][lane] = z;
    } else if (sg == 3 && lane == 0) {
        float a = rates[32 + head] + bias[head];
        float v = precise::exp(-abs(a));
        float u = 1.0f + v;
        float soft = a > 20.0f ? a : max(a, 0.0f) + (u == 1.0f ? v : precise::log(u) * (v / (u - 1.0f)));
        rate[0] = float2(precise::exp(a_file[head] * soft), logistic(rates[head]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 q = qkv[0][lane], k = qkv[1][lane], v = qkv[2][sg];
    float4 pred = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        s[i] *= rate[0].x;
        pred += k[i] * s[i];
    }
    float4 delta = (v - simd_sum(pred)) * rate[0].y;
    float4 y = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        s[i] += k[i] * delta;
        y += q[i] * s[i];
        state[base + i * 32] = packed_float4(s[i]);
    }
    y = simd_sum(y);
    if (lane == 0) for (uint i = 0; i < 4; ++i) ys[sg * 4 + i] = y[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float4 r = float4(ys[lane], ys[lane + 32], ys[lane + 64], ys[lane + 96]);
    r *= rsqrt(simd_sum(dot(r, r)) / 128.0f + 1e-6f);
    uint at = head * 128 + lane;
    for (uint j = 0; j < 4; ++j)
        out[at + j * 32] = r[j] * wn[lane + j * 32] * logistic(x[8192 + at + j * 32]);
}
