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
    // The same in two steps, for several rows.
    struct Eight { float4 a, b; float d; };
    static Eight open(device const uchar *row, uint k) {
        device const uchar *p = row + bytes(k);
        device const packed_char4 *q = reinterpret_cast<device const packed_char4 *>(p + 2 + k % 32);
        return {float4(char4(q[0])), float4(char4(q[1])), float(*reinterpret_cast<device const half *>(p))};
    }
    static float dot8(thread const Eight &w, float4 a, float4 b) { return w.d * (dot(w.a, a) + dot(w.b, b)); }
};
struct Bf16 {
    static uint bytes(uint k) { return k * 2; }
    static float dot8(device const uchar *row, uint k, float4 a, float4 b) {
        device const bfloat4 *q = reinterpret_cast<device const bfloat4 *>(row + bytes(k));
        return dot(float4(q[0]), a) + dot(float4(q[1]), b);
    }
    struct Eight { float4 a, b; };
    static Eight open(device const uchar *row, uint k) {
        device const bfloat4 *q = reinterpret_cast<device const bfloat4 *>(row + bytes(k));
        return {float4(q[0]), float4(q[1])};
    }
    static float dot8(thread const Eight &w, float4 a, float4 b) { return dot(w.a, a) + dot(w.b, b); }
};

static inline float added(float x, float scale, float branch) { return x + scale * branch; }

// The kernels of mlx-native that this stands for have no fast math.
static inline float steered(float v, float dose, float direction) {
#pragma clang fp contract(off) reassociate(off)
    return v - fma(dose, direction, 0.0f);
}

// q4_streams, the down product and q4_low + up product + q4_mix in two steps
// for windows of few rows. One threadgroup has one stream of one row and eight
// outputs, a SIMD group each. a: outputs. b: add the pending branch. c: then
// take the steering of the layer before, as glp_projection_apply_f32 does.
template <typename W>
kernel void q4_down(constant Params &p [[buffer(0)]], device const uchar *w [[buffer(1)]],
                    device const float *x [[buffer(2)]], device const float *coeff [[buffer(3)]],
                    device const float *branch [[buffer(4)]], device const float *wn [[buffer(5)]],
                    device float *out [[buffer(6)]], device float *norm [[buffer(7)]],
                    device float *down [[buffer(8)]], device const float *steer [[buffer(9)]],
                    device const float *direction [[buffer(10)]], uint2 g [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float cells[8];
    threadgroup float4 shared[512];
    uint stream = g.y % 4, at = g.y * 2048 + tid;
    float scale = p.b ? coeff[g.y] : 0.0f, dose = p.c ? steer[g.y / 4] : 0.0f;
    float v[8], sum = 0;
    for (uint j = 0; j < 8; ++j) {
        v[j] = x[at + j * 256];
        if (p.b) v[j] += scale * branch[g.y / 4 * 2048 + tid + j * 256];
        if (p.c) v[j] = steered(v[j], dose, direction[stream * 2048 + tid + j * 256]);
        sum += v[j] * v[j];
    }
    float inv = rsqrt(group_sum(sum, cells, tid) / 2048.0f + 1e-6f);
    for (uint j = 0; j < 8; ++j) {
        float n = v[j] * inv * wn[stream * 2048 + tid + j * 256];
        reinterpret_cast<threadgroup float *>(shared)[tid + j * 256] = n;
        if (g.x == 0) {
            norm[at + j * 256] = n;
            if (p.b | p.c) out[at + j * 256] = v[j];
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

// glp_projection_coeff_f32 for one direction over the four streams, before the
// pending branch is added to them. a: there is one. b: no negative coefficient.
// A thread asks for all its values before the first sum: reading them one by one
// in the sum waited for memory 32 times and was most of what --glp cost.
kernel void q4_steer(constant Params &p [[buffer(0)]], device const float *x [[buffer(1)]],
                     device const float *coeff [[buffer(2)]], device const float *branch [[buffer(3)]],
                     device const float *probe [[buffer(4)]], device const float *bias [[buffer(5)]],
                     device const float *strength [[buffer(6)]], device float *out [[buffer(7)]],
                     uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(off) reassociate(off)
    threadgroup float cells[8];
    float v[32], d[32], add[8], scale[4], y = 0;
#pragma unroll
    for (uint k = 0; k < 32; ++k) {
        v[k] = x[row * 8192 + tid + k * 256];
        d[k] = probe[tid + k * 256];
    }
    if (p.a) {
#pragma unroll
        for (uint k = 0; k < 8; ++k) add[k] = branch[row * 2048 + tid + k * 256];
#pragma unroll
        for (uint s = 0; s < 4; ++s) scale[s] = coeff[row * 4 + s];
#pragma unroll
        for (uint k = 0; k < 32; ++k) v[k] = added(v[k], scale[k / 8], add[k % 8]);
    }
#pragma unroll
    for (uint k = 0; k < 32; ++k) y = fma(v[k], d[k], y);
    y = simd_sum(y);
    if (lane == 0) cells[sg] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    float sum = 0;
    for (uint i = 0; i < 8; ++i) sum += cells[i];
    float z = sum - bias[0];
    if (p.b) z = max(z, 0.0f);
    out[row] = strength[0] * z;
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

// q4_down in two steps with the same bits, for more than one row: the first
// normalizes every row once, the second reads the weights once for all rows.
kernel void q4_norm(constant Params &p [[buffer(0)]], device const float *x [[buffer(2)]],
                    device const float *coeff [[buffer(3)]], device const float *branch [[buffer(4)]],
                    device const float *wn [[buffer(5)]], device float *out [[buffer(6)]],
                    device float *norm [[buffer(7)]], device const float *steer [[buffer(9)]],
                    device const float *direction [[buffer(10)]], uint g [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float cells[8];
    uint stream = g % 4, at = g * 2048 + tid;
    float scale = p.b ? coeff[g] : 0.0f, dose = p.c ? steer[g / 4] : 0.0f;
    float v[8], sum = 0;
    for (uint j = 0; j < 8; ++j) {
        v[j] = x[at + j * 256];
        if (p.b) v[j] += scale * branch[g / 4 * 2048 + tid + j * 256];
        if (p.c) v[j] = steered(v[j], dose, direction[stream * 2048 + tid + j * 256]);
        sum += v[j] * v[j];
    }
    float inv = rsqrt(group_sum(sum, cells, tid) / 2048.0f + 1e-6f);
    for (uint j = 0; j < 8; ++j) {
        norm[at + j * 256] = v[j] * inv * wn[stream * 2048 + tid + j * 256];
        if (p.b | p.c) out[at + j * 256] = v[j];
    }
}
template <typename W, uint R>
kernel void q4_down_rows(constant Params &p [[buffer(0)]], device const uchar *w [[buffer(1)]],
                         device const float4 *norm [[buffer(7)]], device float *down [[buffer(8)]],
                         uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint i = g * 2 + sg, stream = i / p.a;
    if (stream > 3) return;
    device const uchar *row = w + i * W::bytes(2048);
    float y[R] = {};
    for (uint k = lane * 64; k < lane * 64 + 64; k += 8) {
        typename W::Eight q = W::open(row, k);
        for (uint r = 0; r < R; ++r) {
            device const float4 *x = norm + ((r * 4 + stream) * 2048 + k) / 4;
            y[r] += W::dot8(q, x[0], x[1]);
        }
    }
    for (uint r = 0; r < R; ++r) {
        float sum = simd_sum(y[r]);
        if (lane == 0) down[(r * 4 + stream) * p.a + i % p.a] = sum;
    }
}
typedef decltype(q4_down_rows<Q8, 1>) DownRows;
#define DOWN(R) template [[host_name("q4_down_q8_" #R)]] kernel DownRows q4_down_rows<Q8, R>; \
                template [[host_name("q4_down_bf16_" #R)]] kernel DownRows q4_down_rows<Bf16, R>;
DOWN(1) DOWN(2) DOWN(3) DOWN(4) DOWN(5) DOWN(6) DOWN(7) DOWN(8)

typedef decltype(q4_down<Q8>) DownKernel;
typedef decltype(q4_up<Q8>) UpKernel;
template [[host_name("q4_down_q8")]] kernel DownKernel q4_down<Q8>;
template [[host_name("q4_down_bf16")]] kernel DownKernel q4_down<Bf16>;
template [[host_name("q4_up_q8")]] kernel UpKernel q4_up<Q8>;
template [[host_name("q4_up_bf16")]] kernel UpKernel q4_up<Bf16>;

// out[R, a] = x[R, b] * w. One SIMD group per output, which reads its weights
// once for all rows. A row's sum does not depend on R. The number of rows is
// compiled in: with a loop to p.rows, four rows took 40% longer.
template <uint R>
kernel void q4_product_q8(constant Params &p [[buffer(0)]], device const uchar *w [[buffer(1)]],
                          device const float4 *x [[buffer(2)]], device float *out [[buffer(3)]],
                          uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint i = g * 2 + sg;
    if (i >= p.a) return;
    device const uchar *row = w + ulong(i) * Q8::bytes(p.b);
    float y[R] = {};
    for (uint k = lane * 8; k < p.b; k += 256) {
        device const uchar *block = row + Q8::bytes(k);
        device const packed_char4 *q = reinterpret_cast<device const packed_char4 *>(block + 2 + k % 32);
        float d = float(*reinterpret_cast<device const half *>(block));
        float4 q0 = float4(char4(q[0])), q1 = float4(char4(q[1]));
        for (uint r = 0; r < R; ++r) {
            device const float4 *v = x + (r * p.b + k) / 4;
            y[r] += d * (dot(q0, v[0]) + dot(q1, v[1]));
        }
    }
    for (uint r = 0; r < R; ++r) {
        float sum = simd_sum(y[r]);
        if (lane == 0) out[r * p.a + i] = sum;
    }
}
typedef decltype(q4_product_q8<1>) ProductKernel;
template [[host_name("q4_product_q8_1")]] kernel ProductKernel q4_product_q8<1>;
template [[host_name("q4_product_q8_2")]] kernel ProductKernel q4_product_q8<2>;
template [[host_name("q4_product_q8_3")]] kernel ProductKernel q4_product_q8<3>;
template [[host_name("q4_product_q8_4")]] kernel ProductKernel q4_product_q8<4>;
template [[host_name("q4_product_q8_5")]] kernel ProductKernel q4_product_q8<5>;
template [[host_name("q4_product_q8_6")]] kernel ProductKernel q4_product_q8<6>;
template [[host_name("q4_product_q8_7")]] kernel ProductKernel q4_product_q8<7>;
template [[host_name("q4_product_q8_8")]] kernel ProductKernel q4_product_q8<8>;

// Below every score, as in graph.metal.
constant float LOWEST = -FLT_MAX / 4;

// q4_attend for few rows in two steps. A SIMD group has one query head and
// KEYS keys, so the parts of a row depend on its own key count only. A
// threadgroup has the eight query heads of one key head. a: committed rows.
// b: use the selection.
constant uint KEYS = 32, PARTS = 65;
static inline uint attended(constant Params &p, uint count) {
    return p.b ? min(count / 4, 512u) * 4 + count % 4 : count;
}
kernel void q4_attend_parts(constant Params &p [[buffer(0)]], device const float *q [[buffer(1)]],
                      device const bfloat *keys [[buffer(2)]], device const bfloat *values [[buffer(3)]],
                      device const uint *blocks [[buffer(4)]], device float *parts [[buffer(5)]],
                      device float2 *weights [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = g.y / 2, side = g.y % 2, head = row * 16 + side * 8 + sg, count = p.a + row + 1;
    uint len = attended(p, count), complete = p.b ? len - count % 4 : count;
    device const uint *pick = blocks + row * 512;
    float2x4 x, o = float2x4(0.0f);
    for (uint i = 0; i < 8; ++i) x[i / 4][i % 4] = q[head * 256 + lane + i * 32] * 0.0625f;
    float top = LOWEST, sum = 0;
    uint first = g.x * KEYS, end = min(first + KEYS, len);
    for (uint i = first; i < end; i += 4) {
        uint n = min(end - i, 4u);
        uint col = !p.b ? i : i < complete ? pick[i / 4] * 4 : count - count % 4;
        float4 score = LOWEST;
        float2x4 v[4];
        for (uint j = 0; j < 4; ++j) {
            ulong at = (ulong(col + min(j, n - 1)) * 2 + side) * 256 + lane;
            device const bfloat *k = keys + at, *w = values + at;
            score[j] = dot(x[0], float4(float(k[0]), float(k[32]), float(k[64]), float(k[96])))
                     + dot(x[1], float4(float(k[128]), float(k[160]), float(k[192]), float(k[224])));
            v[j] = float2x4(float4(float(w[0]), float(w[32]), float(w[64]), float(w[96])),
                            float4(float(w[128]), float(w[160]), float(w[192]), float(w[224])));
        }
        score = simd_sum(score);
        for (uint j = n; j < 4; ++j) score[j] = LOWEST;
        float next = max(top, max(max(score.x, score.y), max(score.z, score.w)));
        float old = exp(top - next);
        float4 e = exp(score - next);
        for (uint j = n; j < 4; ++j) e[j] = 0;
        top = next;
        sum = sum * old + e.x + e.y + e.z + e.w;
        for (uint h = 0; h < 2; ++h)
            o[h] = o[h] * old + e.x * v[0][h] + e.y * v[1][h] + e.z * v[2][h] + e.w * v[3][h];
    }
    uint at = head * PARTS + g.x;
    for (uint i = 0; i < 8; ++i) parts[at * 256 + i * 32 + lane] = o[i / 4][i % 4];
    if (lane == 0) weights[at] = float2(top, sum);
}

// Add the parts of one head and row, and gate the result.
kernel void q4_attend_sum(constant Params &p [[buffer(0)]], device const float *parts [[buffer(1)]],
                          device const float2 *weights [[buffer(2)]], device const float *gate [[buffer(3)]],
                          device float *out [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                          uint i [[thread_index_in_threadgroup]]) {
    uint head = g.y * 16 + g.x;
    uint n = (attended(p, p.a + g.y + 1) + KEYS - 1) / KEYS;
    weights += head * PARTS;
    parts += head * PARTS * 256 + i;
    float top = LOWEST, sum = 0, y = 0;
    for (uint k = 0; k < n; ++k) top = max(top, weights[k].x);
    for (uint k = 0; k < n; ++k) {
        float e = exp(weights[k].x - top);
        sum += e * weights[k].y;
        y += e * parts[k * 256];
    }
    out[head * 256 + i] = y / sum * logistic(gate[g.y * 9216 + g.x * 512 + 256 + i]);
}

// A lane has 16 of the 256 weights of a block: eight bytes, whose low halves
// belong to the columns from `low` on and whose high halves to those from
// `high` on. All eight weights share a scale.
struct Columns { float4 low[2], high[2]; float2 sum; };
struct Q4K {
    static constant uint SIZE = 144, HIGH = 32;
    static uint low(uint part) { return part / 4 * 64 + part % 4 * 8; }
    static float dot16(device const uchar *b, uint part, uint2 low, uint2 high, thread const Columns &x) {
        uint j = part / 4 * 2;
        device const uchar *s = b + 4;
        uint2 scale, least;
        if (j < 4) {
            scale = uint2(s[j], s[j + 1]) & 63;
            least = uint2(s[j + 4], s[j + 5]) & 63;
        } else {
            uint2 rest = uint2(s[j + 4], s[j + 5]);
            scale = (rest & 15) | ((uint2(s[j - 4], s[j - 3]) & 0xc0) >> 2);
            least = (rest >> 4) | ((uint2(s[j], s[j + 1]) & 0xc0) >> 2);
        }
        float2 d = float2(*reinterpret_cast<device const half2 *>(b));
        float2 y = float2(metal::dot(float4(as_type<uchar4>(low.x)), x.low[0]) + metal::dot(float4(as_type<uchar4>(low.y)), x.low[1]),
                          metal::dot(float4(as_type<uchar4>(high.x)), x.high[0]) + metal::dot(float4(as_type<uchar4>(high.y)), x.high[1]));
        return d.x * metal::dot(float2(scale), y) - d.y * metal::dot(float2(least), x.sum);
    }
    static float dot(device const uchar *b, uint part, thread const Columns &x) {
        uint2 q = *reinterpret_cast<device const uint2 *>(b + 16 + part * 8);
        return dot16(b, part, q & 0x0f0f0f0f, (q >> 4) & 0x0f0f0f0f, x);
    }
};
// Q4_K with a fifth bit for every weight before the other four.
struct Q5K {
    static constant uint SIZE = 176, HIGH = 32;
    static uint low(uint part) { return Q4K::low(part); }
    static float dot(device const uchar *b, uint part, thread const Columns &x) {
        uint2 q = *reinterpret_cast<device const uint2 *>(b + 48 + part * 8);
        uint2 top = *reinterpret_cast<device const uint2 *>(b + 16 + part % 4 * 8) >> (part / 4 * 2);
        uint2 low = (q & 0x0f0f0f0f) | ((top & 0x01010101) << 4);
        uint2 high = ((q >> 4) & 0x0f0f0f0f) | (((top >> 1) & 0x01010101) << 4);
        return Q4K::dot16(b, part, low, high, x);
    }
};
struct Q6K {
    static constant uint SIZE = 210, HIGH = 64;
    static uint low(uint part) { return part / 8 * 128 + part % 8 * 8; }
    static float dot(device const uchar *b, uint part, thread const Columns &x) {
        uint2 q = as_type<uint2>(ushort4(*reinterpret_cast<device const packed_ushort4 *>(b + part * 8)));
        uint2 top = as_type<uint2>(ushort4(*reinterpret_cast<device const packed_ushort4 *>(b + 128 + part / 8 * 32 + part % 4 * 8)));
        top >>= part % 8 / 4 * 2;
        uint2 low = (q & 0x0f0f0f0f) | ((top & 0x03030303) << 4);
        uint2 high = ((q >> 4) & 0x0f0f0f0f) | (((top >> 4) & 0x03030303) << 4);
        device const char *s = reinterpret_cast<device const char *>(b + 192) + Q6K::low(part) / 16;
        float2 y = float2(metal::dot(float4(as_type<uchar4>(low.x)), x.low[0]) + metal::dot(float4(as_type<uchar4>(low.y)), x.low[1]),
                          metal::dot(float4(as_type<uchar4>(high.x)), x.high[0]) + metal::dot(float4(as_type<uchar4>(high.y)), x.high[1]));
        float d = float(*reinterpret_cast<device const half *>(b + 208));
        return d * metal::dot(float2(s[0], s[4]), y - 32.0f * x.sum);
    }
};

// `part`: 16 columns of x, counted over all blocks of a row.
template <typename W> static inline Columns columns(device const float *x, uint part) {
    device const float4 *low = reinterpret_cast<device const float4 *>(x + part / 16 * 256 + W::low(part % 16));
    device const float4 *high = low + W::HIGH / 4;
    Columns v = {{low[0], low[1]}, {high[0], high[1]}, 0.0f};
    v.sum = float2(dot(v.low[0] + v.low[1], 1.0f), dot(v.high[0] + v.high[1], 1.0f));
    return v;
}

// For few rows: both products of an expert and their SwiGLU. One SIMD group
// per output. a: bytes of one expert.
template <typename W>
kernel void q4_gate_up(constant Params &p [[buffer(0)]], device const uchar *gate [[buffer(1)]],
                       device const uchar *up [[buffer(2)]], device const float *x [[buffer(3)]],
                       device const uint *ids [[buffer(4)]], device float *out [[buffer(5)]],
                       uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint i = g.x * 2 + sg;
    ulong at = ulong(ids[g.y]) * p.a + i * 8 * W::SIZE;
    float2 y = 0.0f;
    for (uint part = lane; part < 128; part += 32) {
        Columns v = columns<W>(x + g.y / 8 * 2048, part);
        ulong block = at + part / 16 * W::SIZE;
        y += float2(W::dot(gate + block, part % 16, v), W::dot(up + block, part % 16, v));
    }
    y = simd_sum(y);
    if (lane == 0) out[g.y * 512 + i] = silu(y.x) * y.y;
}

// For few rows: the down product of all eight experts, and q4_sum.
template <typename W>
kernel void q4_down_sum(constant Params &p [[buffer(0)]], device const uchar *down [[buffer(1)]],
                        device const float *x [[buffer(2)]], device const uint *ids [[buffer(3)]],
                        device const float *weights [[buffer(4)]], device const float *shared [[buffer(5)]],
                        device const float *logits [[buffer(6)]], device float *out [[buffer(7)]],
                        uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint i = g.x * 2 + sg;
    float y = 0;
    for (uint r = g.y * 8; r < g.y * 8 + 8; ++r) {
        Columns v = columns<W>(x + r * 512, lane);
        device const uchar *b = down + ulong(ids[r]) * p.a + (i * 2 + lane / 16) * W::SIZE;
        y += weights[r] * W::dot(b, lane % 16, v);
    }
    y = simd_sum(y);
    if (lane == 0) out[g.y * 2048 + i] = y + logistic(logits[g.y * 257 + 256]) * shared[g.y * 2048 + i];
}

typedef decltype(q4_gate_up<Q4K>) GateUpKernel;
typedef decltype(q4_down_sum<Q4K>) DownSumKernel;
template [[host_name("q4_gate_up_q4k")]] kernel GateUpKernel q4_gate_up<Q4K>;
template [[host_name("q4_gate_up_q5k")]] kernel GateUpKernel q4_gate_up<Q5K>;
template [[host_name("q4_down_sum_q4k")]] kernel DownSumKernel q4_down_sum<Q4K>;
template [[host_name("q4_down_sum_q5k")]] kernel DownSumKernel q4_down_sum<Q5K>;
template [[host_name("q4_down_sum_q6k")]] kernel DownSumKernel q4_down_sum<Q6K>;
