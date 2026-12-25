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

static inline float group_sum(float part, threadgroup float *cells, uint tid) {
    float s = simd_sum(part);
    if ((tid & 31) == 0) cells[tid / 32] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = simd_sum((tid & 31) < 8 ? cells[tid & 31] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// Weights of one matrix row, eight at a time from column k.
struct Q8 {
    static uint bytes(uint k) { return k / 32 * 34; }
    static float dot8(device const uchar *row, uint k, float4 a, float4 b) {
        device const uchar *p = row + bytes(k);
        device const packed_char4 *q = reinterpret_cast<device const packed_char4 *>(p + 2 + k % 32);
        float d = float(*reinterpret_cast<device const half *>(p));
        return d * (dot(float4(char4(q[0])), a) + dot(float4(char4(q[1])), b));
    }
};
struct Bf16 {
    static uint bytes(uint k) { return k * 2; }
    static float dot8(device const uchar *row, uint k, float4 a, float4 b) {
        device const bfloat4 *q = reinterpret_cast<device const bfloat4 *>(row + bytes(k));
        return dot(float4(q[0]), a) + dot(float4(q[1]), b);
    }
};

// q4_streams, the down product and q4_low + up product + q4_mix in two steps
// for windows of few rows. One threadgroup has one stream of one row and eight
// outputs, a SIMD group each. a: outputs. b: add the pending branch.
template <typename W>
kernel void q4_down(constant Params &p [[buffer(0)]], device const uchar *w [[buffer(1)]],
                    device const float *x [[buffer(2)]], device const float *coeff [[buffer(3)]],
                    device const float *branch [[buffer(4)]], device const float *wn [[buffer(5)]],
                    device float *out [[buffer(6)]], device float *norm [[buffer(7)]],
                    device float *down [[buffer(8)]], uint2 g [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float cells[8];
    threadgroup float4 shared[512];
    uint stream = g.y % 4, at = g.y * 2048 + tid;
    float scale = p.b ? coeff[g.y] : 0.0f;
    float v[8], sum = 0;
    for (uint j = 0; j < 8; ++j) {
        v[j] = x[at + j * 256];
        if (p.b) v[j] += scale * branch[g.y / 4 * 2048 + tid + j * 256];
        sum += v[j] * v[j];
    }
    float inv = rsqrt(group_sum(sum, cells, tid) / 2048.0f + 1e-6f);
    for (uint j = 0; j < 8; ++j) {
        float n = v[j] * inv * wn[stream * 2048 + tid + j * 256];
        reinterpret_cast<threadgroup float *>(shared)[tid + j * 256] = n;
        if (g.x == 0) {
            norm[at + j * 256] = n;
            if (p.b) out[at + j * 256] = v[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint i = g.x * 8 + sg;
    if (i >= p.a) return;
    device const uchar *row = w + (stream * p.a + i) * W::bytes(2048);
    float y = 0;
    for (uint k = lane * 64; k < lane * 64 + 64; k += 8) y += W::dot8(row, k, shared[k / 4], shared[k / 4 + 1]);
    y = simd_sum(y);
    if (lane == 0) down[g.y * p.a + i] = y;
}

// A SIMD group has two columns; four lanes share the product of one stream.
template <typename W>
kernel void q4_up(constant Params &p [[buffer(0)]], device const uchar *w [[buffer(1)]],
                  device const float *down [[buffer(2)]], device const float *norm [[buffer(3)]],
                  device float *coeff [[buffer(4)]], device float *out [[buffer(5)]],
                  uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 low[64];
    device const float *z = down + g.y * 4 * p.a + tid;
    reinterpret_cast<threadgroup float *>(low)[tid] = silu((z[0] + z[p.a] + z[2 * p.a] + z[3 * p.a]) * 0.25f);
    if (p.a > 256 && g.x == 0 && tid < 4) {
        z += 256;
        coeff[g.y * 4 + tid] = 2.0f * logistic((z[0] + z[p.a] + z[2 * p.a] + z[3 * p.a]) * 0.25f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint first = lane % 4 * 64, stream = lane / 4 % 4, col = g.x * 16 + sg * 2 + lane / 16;
    device const uchar *row = w + (stream * 2048 + col) * W::bytes(256);
    float y = 0;
    for (uint k = first; k < first + 64; k += 8) y += W::dot8(row, k, low[k / 4], low[k / 4 + 1]);
    y += simd_shuffle_xor(y, 1);
    y += simd_shuffle_xor(y, 2);
    y = logistic(y) * norm[(g.y * 4 + stream) * 2048 + col];
    y += simd_shuffle_xor(y, 4);
    y += simd_shuffle_xor(y, 8);
    if (lane % 16 == 0) out[g.y * 2048 + col] = y * 0.25f;
}

typedef decltype(q4_down<Q8>) DownKernel;
typedef decltype(q4_up<Q8>) UpKernel;
template [[host_name("q4_down_q8")]] kernel DownKernel q4_down<Q8>;
template [[host_name("q4_down_bf16")]] kernel DownKernel q4_down<Bf16>;
template [[host_name("q4_up_q8")]] kernel UpKernel q4_up<Q8>;
template [[host_name("q4_up_bf16")]] kernel UpKernel q4_up<Bf16>;
