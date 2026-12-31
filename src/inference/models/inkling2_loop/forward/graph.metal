// Kernels of the writing graph: rows of up to four conversations. A row reads
// and writes only the buffers of its own conversation, and its arithmetic does
// not depend on the other rows.
//
// In a window with several rows of a conversation, all new rows go to the
// `fresh` buffer. A row reads the rows before it there and older ones in the
// caches. The first row of a conversation is certain and also goes into its
// caches; a guessed one is copied there once it turns out right.
#include <metal_stdlib>
using namespace metal;
// The gates and the status flag must see values that are not finite. The
// default of a runtime compile lets the compiler assume there are none.
#pragma METAL fp math_mode(safe)

constant uint IG_W = 2304, IG_KV = 1024, IG_LOCAL = 1024, IG_CHUNK = 1024, IG_PARTS = 128, IG_SHARES = 16;

constant uint IG_ROWS = 16; // as in Rust
struct InkRows {
    uint rows, capacity, global_mode, mode;
    uint fresh;    // rows of the fresh buffer; 0 writes into the caches
    uint start[IG_ROWS]; // position of each row in its conversation
    uint lane[IG_ROWS];  // whose caches the row uses
    uint back[IG_ROWS];  // rows of its conversation before it in this window
};
// Fresh planes, one after the other: K, V, both inputs, both writers.
constant uint IG_FRESH[6] = {0, 1024, 2048, 3072, 4096, 6400};
inline device bfloat *ig_fresh(constant InkRows &p, device bfloat *fresh, uint plane) {
    return fresh + p.fresh * IG_FRESH[plane];
}

inline float ig_b(float x) { return float(bfloat(x)); }
// On the bits, so that no compile option can remove the test.
inline bool ig_bad(float x) { return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u; }
inline void ig_flag(device atomic_uint *status, uint bit) {
    atomic_fetch_or_explicit(status, bit, memory_order_relaxed);
}
// Zero, or NaN for a value that is not finite. Added where an infinite value
// would vanish in a norm, a softmax or a sigmoid, so that it reaches a flag.
inline float ig_fault(float x) { return ig_bad(x) ? NAN : 0.0f; }
inline float ig_clip(float squares, float limit) {
    return min(1.0f, limit / (precise::sqrt(squares) + 1e-6f)) + ig_fault(squares);
}
template<bool Maximum>
inline float ig_group(float x, threadgroup float *t, uint tid) {
    x = Maximum ? simd_max(x) : simd_sum(x);
    if (tid % 32 == 0) t[tid / 32] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float y = tid % 32 < 8 ? t[tid % 32] : (Maximum ? -INFINITY : 0.0f);
    const float z = Maximum ? simd_max(y) : simd_sum(y);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return z;
}
inline float ig_scale(float squares, threadgroup float *t, uint tid) {
    const float sum = ig_group<false>(squares, t, tid);
    return precise::rsqrt(sum / float(IG_W) + 1e-6f) + ig_fault(sum);
}

struct InkDepth {
    uint rows;
    uint sources; // planes to blend; 0 takes the first plane as it is
    uint gated;   // the first plane is the stage buffer, after its message gate
    uint queries; // distinct state queries; a path beyond them uses the last
    uint message; // message query of the first path
    uint narrow;  // write BF16, not F32
};

// Softmax blend of RMS-normalized planes; 9 of the row's values per thread.
inline void ig_mix(thread device const float *const *planes, uint n, uint at,
                   device const float *query, threadgroup float *t, uint tid, thread float *y) {
    float x[5][9], score[5], peak = -INFINITY, sum = 0;
    for (uint j = 0; j < n; ++j) {
        float squares = 0;
        for (uint i = 0; i < 9; ++i) {
            x[j][i] = planes[j][at + i * 256 + tid];
            squares += x[j][i] * x[j][i];
        }
        const float scale = ig_scale(squares, t, tid);
        float dot = 0;
        for (uint i = 0; i < 9; ++i) {
            x[j][i] *= scale;
            dot += query[i * 256 + tid] * x[j][i];
        }
        score[j] = ig_group<false>(dot, t, tid);
        score[j] += ig_fault(score[j]);
        peak = max(peak, score[j]);
    }
    for (uint j = 0; j < n; ++j) {
        score[j] = precise::exp((score[j] - peak) * (1.0f / 48.0f));
        sum += score[j];
    }
    for (uint i = 0; i < 9; ++i) {
        y[i] = 0;
        for (uint j = 0; j < n; ++j) y[i] = fma(score[j] / sum, x[j][i], y[i]);
    }
}

// The message gate in three dispatches, so that many thread groups share the
// controller. The stage buffer holds the state of each path and row, then for
// each of them the message, both scales and the 64 controller outputs.
constant uint IG_SCALES = IG_W, IG_MIDDLE = IG_W + 8, IG_SIDE = IG_W + 72;
template<typename T> inline T ig_side(T stage, uint rows, uint path, uint row) {
    return stage + 3 * rows * IG_W + (path * rows + row) * IG_SIDE;
}

// Blend of the earlier blocks and blend of the message, with their scales.
kernel void inkling_graph_message(
        constant InkDepth &p [[buffer(0)]],
        device const float *s0 [[buffer(1)]], device const float *s1 [[buffer(2)]],
        device const float *s2 [[buffer(3)]], device const float *s3 [[buffer(4)]],
        device const float *s4 [[buffer(5)]],
        device const float *m0 [[buffer(6)]], device const float *m1 [[buffer(7)]],
        device const float *query [[buffer(8)]], device const float *message_query [[buffer(9)]],
        device float *stage [[buffer(10)]],
        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows) return;
    const uint path = g.x, at = g.y * IG_W;
    threadgroup float t[8];
    float x[9], m[9];
    device const float *planes[5] = {s0, s1, s2, s3, s4};
    ig_mix(planes, p.sources, at, query + min(path, p.queries - 1) * IG_W, t, tid, x);
    device const float *messages[5] = {m0, m1, m0, m0, m0};
    ig_mix(messages, 2, at, message_query + (p.message + path) * IG_W, t, tid, m);
    float a = 0, b = 0;
    for (uint i = 0; i < 9; ++i) { a += x[i] * x[i]; b += m[i] * m[i]; }
    const float sx = ig_scale(a, t, tid), sm = ig_scale(b, t, tid);
    device float *state = stage + (path * p.rows + g.y) * IG_W;
    device float *side = ig_side(stage, p.rows, path, g.y);
    for (uint i = 0; i < 9; ++i) {
        state[i * 256 + tid] = x[i];
        side[i * 256 + tid] = m[i];
    }
    if (tid == 0) { side[IG_SCALES] = sx; side[IG_SCALES + 1] = sm; }
}

// Four of the 64 controller outputs per thread group.
kernel void inkling_graph_control(
        constant InkDepth &p [[buffer(0)]],
        device const bfloat *d0 [[buffer(1)]], device const bfloat *d1 [[buffer(2)]],
        device const bfloat *d2 [[buffer(3)]], device float *stage [[buffer(4)]],
        uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.z >= p.rows) return;
    const uint path = g.y, sg = tid / 32, lane = tid % 32;
    threadgroup float partial[8 * 4];
    device const float *x = stage + (path * p.rows + g.z) * IG_W + tid;
    device float *side = ig_side(stage, p.rows, path, g.z);
    device const float *m = side + tid;
    const float sx = side[IG_SCALES], sm = side[IG_SCALES + 1];
    device const bfloat *down = path == 0 ? d0 : path == 1 ? d1 : d2;
    for (uint k = 0; k < 4; ++k) {
        device const bfloat *w = down + (g.x * 4 + k) * 2 * IG_W + tid;
        float sum = 0;
        for (uint i = 0; i < 9; ++i) sum = fma(float(w[i * 256]), x[i * 256] * sx, sum);
        for (uint i = 0; i < 9; ++i) sum = fma(float(w[IG_W + i * 256]), m[i * 256] * sm, sum);
        sum = simd_sum(sum);
        if (lane == 0) partial[sg * 4 + k] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4) {
        float sum = 0;
        for (uint i = 0; i < 8; ++i) sum += partial[i * 4 + tid];
        side[IG_MIDDLE + g.x * 4 + tid] = sum;
    }
}

// Forget and gain of 256 channels per thread group, on the state in place.
kernel void inkling_graph_forget(
        constant InkDepth &p [[buffer(0)]],
        device const bfloat *f0 [[buffer(1)]], device const bfloat *f1 [[buffer(2)]],
        device const bfloat *f2 [[buffer(3)]],
        device const bfloat *g0 [[buffer(4)]], device const bfloat *g1 [[buffer(5)]],
        device const bfloat *g2 [[buffer(6)]],
        device float *stage [[buffer(7)]], device atomic_uint *status [[buffer(8)]],
        uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.z >= p.rows) return;
    const uint path = g.y, c = g.x * 256 + tid;
    device float *state = stage + (path * p.rows + g.z) * IG_W;
    device const float *side = ig_side(stage, p.rows, path, g.z);
    device const float4 *middle = (device const float4 *)(side + IG_MIDDLE);
    device const bfloat4 *f = (device const bfloat4 *)((path == 0 ? f0 : path == 1 ? f1 : f2) + c * 64);
    device const bfloat4 *h = (device const bfloat4 *)((path == 0 ? g0 : path == 1 ? g1 : g2) + c * 64);
    float4 u = 0, v = 0;
    for (uint k = 0; k < 16; ++k) {
        const float4 y = middle[k];
        u = fma(float4(f[k]), y, u);
        v = fma(float4(h[k]), y, v);
    }
    const float drop = (u.x + u.y) + (u.z + u.w), add = (v.x + v.y) + (v.z + v.w);
    state[c] = (1.0f - precise::tanh(drop)) * state[c] + precise::tanh(add) * side[c];
    // tanh would turn an infinite projection into a finite gate.
    if (ig_bad(drop) || ig_bad(add)) ig_flag(status, 1u << 8);
}

// Sums over the row of N values at once: thread layout and order of ig_group.
template<uint N> inline void ig_groups(thread float (&v)[N], threadgroup float *t, uint tid) {
    for (uint j = 0; j < N; ++j) {
        const float s = simd_sum(v[j]);
        if (tid % 32 == 0) t[j * 8 + tid / 32] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < N; ++j) v[j] = simd_sum(tid % 32 < 8 ? t[j * 8 + tid % 32] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
template<uint N> inline void ig_scales(thread float (&v)[N], threadgroup float *t, uint tid) {
    ig_groups<N>(v, t, tid);
    for (uint j = 0; j < N; ++j) v[j] = precise::rsqrt(v[j] / float(IG_W) + 1e-6f) + ig_fault(v[j]);
}
// Nine values of a row, for one of 256 threads.
#define IG_LOAD(to, from) for (uint i = 0; i < 9; ++i) to[i] = (from)[i * 256 + tid]

// The input of one path of a half visit: blend of the earlier blocks, or the
// gated state, then the learned RMS norm. Outputs are path-major. The sums are
// those of ig_mix, but all planes are loaded at once, also those beyond
// `sources`, and share the barriers. One by one would take twice as long.
kernel void inkling_graph_depth(
        constant InkDepth &p [[buffer(0)]],
        device const float *s0 [[buffer(1)]], device const float *s1 [[buffer(2)]],
        device const float *s2 [[buffer(3)]], device const float *s3 [[buffer(4)]],
        device const float *s4 [[buffer(5)]], device const float *query [[buffer(6)]],
        device const bfloat *n0 [[buffer(7)]], device const bfloat *n1 [[buffer(8)]],
        device const bfloat *n2 [[buffer(9)]],
        device uchar *dest [[buffer(10)]], device atomic_uint *status [[buffer(11)]],
        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows) return;
    const uint path = g.x, at = g.y * IG_W, to = (path * p.rows + g.y) * IG_W;
    threadgroup float t[40];
    float x[9], w[9];
    device const bfloat *norm = path == 0 ? n0 : path == 1 ? n1 : n2;
    IG_LOAD(w, norm);
    if (p.sources && !p.gated) {
        const uint n = p.sources;
        float y[5][9], q[9], s[5], score[5];
        device const float *ask = query + min(path, p.queries - 1) * IG_W;
        IG_LOAD(q, ask);
        IG_LOAD(y[0], s0 + at);
        IG_LOAD(y[1], s1 + at);
        IG_LOAD(y[2], s2 + at);
        IG_LOAD(y[3], s3 + at);
        IG_LOAD(y[4], s4 + at);
        for (uint j = 0; j < 5; ++j) {
            s[j] = 0;
            for (uint i = 0; i < 9; ++i) s[j] += y[j][i] * y[j][i];
        }
        ig_scales<5>(s, t, tid);
        for (uint j = 0; j < 5; ++j) {
            score[j] = 0;
            for (uint i = 0; i < 9; ++i) {
                y[j][i] *= s[j];
                score[j] += q[i] * y[j][i];
            }
        }
        ig_groups<5>(score, t, tid);
        float peak = -INFINITY, sum = 0;
        for (uint j = 0; j < 5; ++j) if (j < n) {
            score[j] += ig_fault(score[j]);
            peak = max(peak, score[j]);
        }
        for (uint j = 0; j < 5; ++j) if (j < n) {
            score[j] = precise::exp((score[j] - peak) * (1.0f / 48.0f));
            sum += score[j];
        }
        for (uint i = 0; i < 9; ++i) {
            x[i] = 0;
            for (uint j = 0; j < 5; ++j) if (j < n) x[i] = fma(score[j] / sum, y[j][i], x[i]);
        }
    } else {
        IG_LOAD(x, s0 + (p.gated ? to : at));
    }
    bool bad = false;
    float squares[1] = {0};
    for (uint i = 0; i < 9; ++i) squares[0] += x[i] * x[i];
    ig_scales<1>(squares, t, tid);
    for (uint i = 0; i < 9; ++i) {
        const uint c = i * 256 + tid;
        const float y = ig_b((x[i] * squares[0]) * w[i]);
        bad |= ig_bad(y);
        if (p.narrow) ((device bfloat *)dest)[to + c] = bfloat(y);
        else ((device float *)dest)[to + c] = y;
    }
    if (bad) ig_flag(status, 1u << 8);
}

// Clipped and scaled query, and relative-position factors, of one head.
kernel void inkling_graph_query(
        constant InkRows &p [[buffer(0)]],
        device const float *q [[buffer(1)]], device const float *rel [[buffer(2)]],
        device const bfloat *qs [[buffer(3)]], device const bfloat *rs [[buffer(4)]],
        device bfloat *query [[buffer(5)]], device bfloat *relative [[buffer(6)]],
        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows) return;
    const uint head = g.y * 24 + g.x, pos = p.start[g.y];
    const float tau = p.global_mode && pos >= 8192 ?
        1.0f + 0.1f * precise::log(float(pos + 1) / 8192.0f) : 1.0f;
    float x[4], squares = 0;
    for (uint i = 0; i < 4; ++i) {
        const uint j = tid + i * 32;
        x[i] = ig_b(q[head * 128 + j]) * float(qs[g.x * 128 + j]);
        squares += x[i] * x[i];
    }
    const float scale = ig_clip(simd_sum(squares), 22.62741699797f);
    for (uint i = 0; i < 4; ++i)
        query[head * 128 + tid + i * 32] = bfloat(ig_b(x[i] * scale) * tau);
    const float y = tid < 16 ? ig_b(rel[head * 16 + tid]) * float(rs[g.x * 16 + tid]) : 0;
    const float gain = ig_clip(simd_sum(y * y), 8.0f);
    if (tid < 16) relative[head * 16 + tid] = bfloat(ig_b(y * gain) * tau);
}

// Causal convolution over the row and the three before it. Static taps run
// from the oldest to the newest; the first dynamic tap is the current row.
// `raw` is this row's own plane; the `back` rows before it are in front of it.
inline float ig_conv(uint pos, uint c, uint width, float now, device const bfloat *history,
                     device const float *raw, uint back,
                     device const bfloat *taps, device const float *coeff) {
    // All four are loaded at once; those before the start count for nothing.
    float x[4], w[4];
    for (uint lag = 0; lag < 4; ++lag) {
        const float sample = lag == 0 ? now
            : lag <= back ? ig_b(*(raw + c - lag * width))
            : float(history[((pos - lag) & 3) * width + c]);
        float tap = float(taps[(coeff ? lag : 3 - lag) * width + c]);
        if (coeff) tap += ig_b(coeff[(c / 128) * 4 + lag]);
        x[lag] = sample;
        w[lag] = tap;
    }
    float sum = 0;
    if (coeff) {
        for (uint lag = 0; lag < 4; ++lag) if (lag <= pos) sum += w[lag] * x[lag];
    } else {
        for (uint lag = 4; lag-- > 0;) if (lag <= pos) sum += w[lag] * x[lag];
    }
    return ig_b((sum + now) / (coeff ? 3.0f : 2.2360679775f));
}

// Key or value of one shared head, straight into the conversation's cache.
kernel void inkling_graph_kv(
        constant InkRows &p [[buffer(0)]],
        device const float *key [[buffer(1)]], device const float *value [[buffer(2)]],
        device const bfloat *kt [[buffer(3)]], device const bfloat *vt [[buffer(4)]],
        device const float *dk [[buffer(5)]], device const float *dv [[buffer(6)]],
        device bfloat *k0 [[buffer(7)]], device bfloat *k1 [[buffer(8)]],
        device bfloat *k2 [[buffer(9)]], device bfloat *k3 [[buffer(10)]],
        device bfloat *v0 [[buffer(11)]], device bfloat *v1 [[buffer(12)]],
        device bfloat *v2 [[buffer(13)]], device bfloat *v3 [[buffer(14)]],
        device bfloat *a0 [[buffer(15)]], device bfloat *a1 [[buffer(16)]],
        device bfloat *a2 [[buffer(17)]], device bfloat *a3 [[buffer(18)]],
        device bfloat *b0 [[buffer(19)]], device bfloat *b1 [[buffer(20)]],
        device bfloat *b2 [[buffer(21)]], device bfloat *b3 [[buffer(22)]],
        device bfloat *fresh [[buffer(23)]],
        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows) return;
    const bool is_key = g.x < 8;
    device bfloat *caches[8] = {k0, k1, k2, k3, v0, v1, v2, v3};
    device bfloat *rings[8] = {a0, a1, a2, a3, b0, b1, b2, b3};
    const uint own = (is_key ? 0 : 4) + p.lane[g.y];
    device bfloat *cache = caches[own], *ring = rings[own];
    device const float *raw = (is_key ? key : value) + g.y * IG_KV;
    device const float *coeff = p.global_mode ? (is_key ? dk : dv) + g.y * 32 : nullptr;
    const uint pos = p.start[g.y], base = (g.x % 8) * 128 + tid;
    ulong slot = p.global_mode ? pos : pos % IG_LOCAL, last = pos & 3;
    device bfloat *out = ring;
    device bfloat *kept = cache + slot * IG_KV + base, *kept_input = ring + last * IG_KV + base;
    const bool both = p.fresh && p.back[g.y] == 0;
    if (p.fresh) {
        cache = ig_fresh(p, fresh, is_key ? 0 : 1);
        out = ig_fresh(p, fresh, is_key ? 2 : 3);
        slot = last = g.y;
    }
    float x[4], squares = 0;
    for (uint i = 0; i < 4; ++i) {
        const uint c = base + 32 * i;
        const float now = ig_b(raw[c]);
        x[i] = ig_conv(pos, c, IG_KV, now, ring, raw, p.back[g.y], is_key ? kt : vt, coeff);
        out[last * IG_KV + c] = bfloat(now);
        if (both) kept_input[32 * i] = bfloat(now);
        squares += x[i] * x[i];
    }
    squares = simd_sum(squares);
    const float gain = is_key ? ig_clip(squares, 22.62741699797f) :
        precise::rsqrt(squares / 128.0f + 1e-6f) + ig_fault(squares);
    for (uint i = 0; i < 4; ++i) {
        const bfloat now = bfloat(x[i] * gain);
        cache[slot * IG_KV + base + 32 * i] = now;
        if (both) kept[32 * i] = now;
    }
}

inline float ig_gate(float pv, float gate) {
    const float x = ig_b(gate);
    return ig_b(ig_b(pv) * (1.0f / (1.0f + precise::exp(-x)) + ig_fault(x)));
}
inline uint ig_keys(constant InkRows &p, uint row) {
    return p.global_mode ? p.start[row] + 1 : min(p.start[row] + 1, IG_LOCAL);
}

// Score of one key. The 32 threads of a SIMD group hold the head's 128 values.
inline float ig_score(device const bfloat *at, float4 query, float relative,
                      device const bfloat *table, uint age, uint lane) {
    float4 x;
    for (uint c = 0; c < 4; ++c) x[c] = float(at[lane + c * 32]);
    const float scaled = ig_b(ig_b(simd_sum(dot(query, x))) * 0.08838834764831845f);
    float bias = 0;
    if (age < 1024)
        bias = ig_b(simd_sum(lane < 16 ? relative * float(table[lane * 1024 + age]) : 0.0f));
    return ig_b(scaled + bias);
}

// The scores of a local window, for the attention after it. Several groups
// share the keys of a head, which one group would score one after another.
kernel void inkling_graph_score(
        constant InkRows &p [[buffer(0)]],
        device const bfloat *q [[buffer(1)]], device const bfloat *rel [[buffer(2)]],
        device const bfloat *table [[buffer(3)]],
        device const bfloat *k0 [[buffer(6)]], device const bfloat *k1 [[buffer(7)]],
        device const bfloat *k2 [[buffer(8)]], device const bfloat *k3 [[buffer(9)]],
        device float *scratch [[buffer(14)]], device bfloat *fresh [[buffer(16)]],
        uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows) return;
    const uint n = ig_keys(p, g.y), share = IG_LOCAL / IG_SHARES;
    const uint head = g.y * 24 + g.x, sg = tid / 32, lane = tid % 32;
    device const bfloat *keys[4] = {k0, k1, k2, k3};
    device const bfloat *key = keys[p.lane[g.y]] + (g.x / 3) * 128 + lane;
    const uint end = p.start[g.y] + 1, begin = end - n;
    const uint edge = p.fresh ? p.start[g.y] - p.back[g.y] : UINT_MAX;
    device const bfloat *added = ig_fresh(p, fresh, 0) + (g.x / 3) * 128 + lane
        + ulong(g.y - p.back[g.y]) * IG_KV;
    device float *scores = scratch + head * IG_LOCAL;
    float4 query;
    for (uint c = 0; c < 4; ++c) query[c] = float(q[head * 128 + lane + c * 32]);
    const float relative = lane < 16 ? float(rel[head * 16 + lane]) : 0;
    constexpr uint run = 4; // keys that a thread loads at once
    for (uint i = g.z * share + sg; i < min(n, (g.z + 1) * share); i += 8 * run) {
        float x[run], bias[run];
        for (uint j = 0; j < run; ++j) {
            const uint pos = begin + min(i + 8 * j, n - 1);
            device const bfloat *at = pos >= edge ? added + (pos - edge) * IG_KV
                                                  : key + (pos % IG_LOCAL) * IG_KV;
            x[j] = dot(query, float4(float(at[0]), float(at[32]), float(at[64]), float(at[96])));
            bias[j] = lane < 16 ? relative * float(table[lane * 1024 + (end - 1 - pos)]) : 0.0f;
        }
        for (uint j = 0; j < run; ++j) {
            const float scaled = ig_b(ig_b(simd_sum(x[j])) * 0.08838834764831845f);
            const float score = ig_b(scaled + ig_b(simd_sum(bias[j])));
            if (lane == 0 && i + 8 * j < n) scores[i + 8 * j] = score;
        }
    }
}

// One head of one row of a local window, whose scores are in `scratch`: the
// sums of the attention below for a single part, term by term.
kernel void inkling_graph_local(
        constant InkRows &p [[buffer(0)]],
        device const float *sink [[buffer(4)]], device const float *gate [[buffer(5)]],
        device const bfloat *v0 [[buffer(10)]], device const bfloat *v1 [[buffer(11)]],
        device const bfloat *v2 [[buffer(12)]], device const bfloat *v3 [[buffer(13)]],
        device const float *scratch [[buffer(14)]], device float *out [[buffer(15)]],
        device bfloat *fresh [[buffer(16)]],
        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows) return;
    const uint n = ig_keys(p, g.y), head = g.y * 24 + g.x, sg = tid / 32, lane = tid % 32;
    device const bfloat *values[4] = {v0, v1, v2, v3};
    device const bfloat *value = values[p.lane[g.y]] + (g.x / 3) * 128 + lane;
    device const float *scores = scratch + head * IG_LOCAL;
    threadgroup float t[8];
    threadgroup float tile[IG_LOCAL];
    const float s = tid == 0 ? ig_b(sink[head]) + ig_fault(ig_b(sink[head])) : -INFINITY;
    float x[4], top = s;
    for (uint i = 0; i < 4; ++i) {
        x[i] = i * 256 + tid < n ? scores[i * 256 + tid] : -INFINITY;
        top = max(top, x[i]);
    }
    top = ig_group<true>(top, t, tid);
    float sum = tid == 0 ? precise::exp(s - top) : 0;
    for (uint i = 0; i < 4; ++i) {
        const float y = precise::exp(x[i] - top);
        tile[i * 256 + tid] = y;
        if (i * 256 + tid < n) sum += y;
    }
    const float total = ig_group<false>(sum, t, tid);
    // Positions from `edge` on are rows of this window.
    const uint first = p.start[g.y] + 1 - n;
    const uint edge = p.fresh ? p.start[g.y] - p.back[g.y] : UINT_MAX;
    device const bfloat *added = ig_fresh(p, fresh, 1) + (g.x / 3) * 128 + lane
        + ulong(g.y - p.back[g.y]) * IG_KV;
    float4 acc = 0;
    // A thread loads a run of rows at once; one after the other, it would
    // wait for each.
    constexpr uint run = 16;
    for (uint i = sg; i < n; i += 8 * run) {
        float4 y[run];
        float w[run];
        for (uint j = 0; j < run; ++j) {
            const uint k = i + 8 * j, pos = first + min(k, n - 1);
            device const bfloat *at = pos >= edge ? added + (pos - edge) * IG_KV
                                                  : value + (pos % IG_LOCAL) * IG_KV;
            y[j] = float4(float(at[0]), float(at[32]), float(at[64]), float(at[96]));
            w[j] = k < n ? tile[k] : 0.0f;
        }
        for (uint j = 0; j < run; ++j) if (i + 8 * j < n) acc = fma(float4(w[j]), y[j], acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = 0; c < 4; ++c) tile[sg * 128 + lane + c * 32] = acc[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 128) return;
    float pv = 0;
    for (uint i = 0; i < 8; ++i) pv += tile[i * 128 + tid];
    out[head * 128 + tid] = ig_gate(pv / total, gate[head * 128 + tid]);
}

// One head of one row of a global visit against every parts-th block of 1024
// keys. The number of parts follows from this row's own history. A single
// part is the result; several leave their peak, sum and blend for the fold.
kernel void inkling_graph_attention(
        constant InkRows &p [[buffer(0)]],
        device const bfloat *q [[buffer(1)]], device const bfloat *rel [[buffer(2)]],
        device const bfloat *table [[buffer(3)]],
        device const float *sink [[buffer(4)]], device const float *gate [[buffer(5)]],
        device const bfloat *k0 [[buffer(6)]], device const bfloat *k1 [[buffer(7)]],
        device const bfloat *k2 [[buffer(8)]], device const bfloat *k3 [[buffer(9)]],
        device const bfloat *v0 [[buffer(10)]], device const bfloat *v1 [[buffer(11)]],
        device const bfloat *v2 [[buffer(12)]], device const bfloat *v3 [[buffer(13)]],
        device float *scratch [[buffer(14)]], device float *out [[buffer(15)]],
        device bfloat *fresh [[buffer(16)]],
        uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows) return;
    const uint n = ig_keys(p, g.y), chunks = (n + IG_CHUNK - 1) / IG_CHUNK;
    const uint parts = min(chunks, IG_PARTS);
    if (g.z >= parts) return;
    device const bfloat *keys[4] = {k0, k1, k2, k3};
    device const bfloat *values[4] = {v0, v1, v2, v3};
    device const bfloat *key = keys[p.lane[g.y]] + (g.x / 3) * 128;
    device const bfloat *value = values[p.lane[g.y]] + (g.x / 3) * 128;
    // Positions from `edge` on are rows of this window.
    const uint edge = p.fresh ? p.start[g.y] - p.back[g.y] : UINT_MAX;
    const uint first_row = g.y - p.back[g.y];
    device const bfloat *new_key = ig_fresh(p, fresh, 0) + (g.x / 3) * 128;
    device const bfloat *new_value = ig_fresh(p, fresh, 1) + (g.x / 3) * 128;
    const uint head = g.y * 24 + g.x, sg = tid / 32, lane = tid % 32;
    const uint end = p.start[g.y] + 1, begin = end - n;
    threadgroup float t[8];
    threadgroup float tile[IG_CHUNK];
    float4 query, acc = 0;
    for (uint c = 0; c < 4; ++c) query[c] = float(q[head * 128 + lane + c * 32]);
    const float relative = lane < 16 ? float(rel[head * 16 + lane]) : 0;
    float peak = -INFINITY, total = 0;
    for (uint chunk = g.z; chunk < chunks; chunk += parts) {
        const uint first = begin + chunk * IG_CHUNK, m = min(IG_CHUNK, end - first);
        for (uint i = sg; i < m; i += 8) {
            const uint pos = first + i;
            device const bfloat *at = pos >= edge
                ? new_key + ulong(first_row + pos - edge) * IG_KV
                : key + ulong(pos) * IG_KV;
            const float score = ig_score(at, query, relative, table, end - 1 - pos, lane);
            if (lane == 0) tile[i] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool has_sink = chunk == 0 && tid == 0;
        const float s = has_sink ? ig_b(sink[head]) + ig_fault(ig_b(sink[head])) : -INFINITY;
        float top = max(peak, s);
        for (uint i = tid; i < m; i += 256) top = max(top, tile[i]);
        top = ig_group<true>(top, t, tid);
        float sum = has_sink ? precise::exp(s - top) : 0;
        for (uint i = tid; i < m; i += 256) {
            tile[i] = precise::exp(tile[i] - top);
            sum += tile[i];
        }
        const float shrink = precise::exp(peak - top);
        total = total * shrink + ig_group<false>(sum, t, tid);
        acc *= shrink;
        peak = top;
        for (uint i = sg; i < m; i += 8) {
            const uint pos = first + i;
            device const bfloat *at = pos >= edge
                ? new_value + ulong(first_row + pos - edge) * IG_KV
                : value + ulong(pos) * IG_KV;
            float4 x;
            for (uint c = 0; c < 4; ++c) x[c] = float(at[lane + c * 32]);
            acc = fma(float4(tile[i]), x, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint c = 0; c < 4; ++c) tile[sg * 128 + lane + c * 32] = acc[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *part = scratch + (ulong(head) * IG_PARTS + g.z) * 130;
    if (tid < 128) {
        float pv = 0;
        for (uint i = 0; i < 8; ++i) pv += tile[i * 128 + tid];
        if (parts == 1) out[head * 128 + tid] = ig_gate(pv / total, gate[head * 128 + tid]);
        else part[2 + tid] = pv;
    }
    if (parts > 1 && tid == 0) { part[0] = peak; part[1] = total; }
}

// The mode is the number of keys in a block of the attention before it.
kernel void inkling_graph_fold(
        constant InkRows &p [[buffer(0)]],
        device const float *scratch [[buffer(1)]], device const float *gate [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows) return;
    const uint parts = min((ig_keys(p, g.y) + p.mode - 1) / p.mode, IG_PARTS);
    if (parts == 1) return;
    const uint head = g.y * 24 + g.x;
    device const float *part = scratch + ulong(head) * IG_PARTS * 130;
    // Every thread has the peak of one part, and then sums all of them.
    threadgroup float peaks[4];
    threadgroup float weights[IG_PARTS];
    const float own = tid < parts ? part[tid * 130] : -INFINITY;
    const float group = simd_max(own);
    if (tid % 32 == 0) peaks[tid / 32] = group;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float peak = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
    weights[tid] = precise::exp(own - peak);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0, pv = 0;
    constexpr uint run = 16; // parts that a thread loads at once
    for (uint i = 0; i < parts; i += run) {
        float w[run], a[run], b[run];
        for (uint j = 0; j < run; ++j) {
            const uint k = min(i + j, parts - 1);
            w[j] = weights[k];
            a[j] = part[k * 130 + 1];
            b[j] = part[k * 130 + 2 + tid];
        }
        for (uint j = 0; j < run; ++j) if (i + j < parts) {
            total += w[j] * a[j];
            pv += w[j] * b[j];
        }
    }
    out[head * 128 + tid] = ig_gate(pv / total, gate[head * 128 + tid]);
}

// Convolution of a half visit's output and its residual. Mode 0 adds the
// residual, 1 replaces it, 2 adds it and rounds.
kernel void inkling_graph_writer(
        constant InkRows &p [[buffer(0)]],
        device const float *raw [[buffer(1)]], device const bfloat *taps [[buffer(2)]],
        device const float *live [[buffer(3)]], device float *result [[buffer(4)]],
        device bfloat *h0 [[buffer(5)]], device bfloat *h1 [[buffer(6)]],
        device bfloat *h2 [[buffer(7)]], device bfloat *h3 [[buffer(8)]],
        device atomic_uint *status [[buffer(9)]], device bfloat *fresh [[buffer(10)]],
        uint2 g [[thread_position_in_grid]]) {
    if (g.x >= IG_W || g.y >= p.rows) return;
    device bfloat *rings[4] = {h0, h1, h2, h3};
    device bfloat *ring = rings[p.lane[g.y]];
    const uint i = g.y * IG_W + g.x, pos = p.start[g.y];
    const float now = ig_b(raw[i]);
    const float y = ig_conv(pos, g.x, IG_W, now, ring, raw + g.y * IG_W, p.back[g.y], taps, nullptr);
    // Modes 0 and 1 end the attention, 2 ends the experts.
    if (p.fresh) ig_fresh(p, fresh, p.mode == 2 ? 5 : 4)[i] = bfloat(now);
    if (!p.fresh || p.back[g.y] == 0) ring[(pos & 3) * IG_W + g.x] = bfloat(now);
    const float z = p.mode == 1 ? y : p.mode == 2 ? ig_b(live[i] + y) : live[i] + y;
    // Nothing reads the last visit of a row without scores.
    if (ig_bad(z)) ig_flag(status, 1u << 10);
    result[i] = z;
}

struct InkDose {
    float alpha, norm; // squared length of the direction
    uint project;      // remove the component, or else add the direction
    uint keep_norm;    // then give the row its old length back
    uint writer;       // steer the convolution before the residual is added
};
struct InkSteer { InkRows rows; InkDose dose; };

// Steer one row. Each of 256 threads holds nine of its values.
inline void ig_steer(constant InkDose &s, device const float *direction, thread float *y,
                     threadgroup float *t, uint tid) {
    float dot = 0;
    for (uint i = 0; i < 9; ++i) dot += y[i] * direction[i * 256 + tid];
    const float scale = s.project ? -s.alpha * ig_group<false>(dot, t, tid) / s.norm : s.alpha;
    if (s.keep_norm && scale != 0.0f) {
        float ratio = 1.0f, before = 0, after = 0;
        for (uint i = 0; i < 9; ++i) {
            const float v = y[i] + scale * direction[i * 256 + tid];
            before += y[i] * y[i];
            after += v * v;
        }
        before = ig_group<false>(before, t, tid);
        after = ig_group<false>(after, t, tid);
        // A length of 1e-6 or less has no direction worth keeping, and one whose
        // square is beyond F32 is not known.
        const bool finite = all((as_type<uint2>(float2(before, after)) & 0x7f800000u) != 0x7f800000u);
        if (finite && before > 1e-12f && after > 1e-12f) ratio = sqrt(before) / sqrt(after);
        for (uint i = 0; i < 9; ++i) y[i] = ig_b((y[i] + scale * direction[i * 256 + tid]) * ratio);
        return;
    }
    for (uint i = 0; i < 9; ++i) y[i] = ig_b(y[i] + scale * direction[i * 256 + tid]);
}

// The last writer of a visit with a control vector at this visit.
kernel void inkling_graph_steer(
        constant InkSteer &s [[buffer(0)]],
        device const float *raw [[buffer(1)]], device const bfloat *taps [[buffer(2)]],
        device const float *live [[buffer(3)]], device float *result [[buffer(4)]],
        device bfloat *h0 [[buffer(5)]], device bfloat *h1 [[buffer(6)]],
        device bfloat *h2 [[buffer(7)]], device bfloat *h3 [[buffer(8)]],
        device const float *direction [[buffer(9)]], device atomic_uint *status [[buffer(10)]],
        device bfloat *fresh [[buffer(11)]],
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constant InkRows &p = s.rows;
    if (row >= p.rows) return;
    threadgroup float t[8];
    device bfloat *rings[4] = {h0, h1, h2, h3};
    device bfloat *ring = rings[p.lane[row]];
    const uint pos = p.start[row];
    device bfloat *out = p.fresh ? ig_fresh(p, fresh, 5) + row * IG_W : ring + (pos & 3) * IG_W;
    float y[9];
    for (uint i = 0; i < 9; ++i) {
        const uint c = i * 256 + tid;
        const float now = ig_b(raw[row * IG_W + c]);
        y[i] = ig_conv(pos, c, IG_W, now, ring, raw + row * IG_W, p.back[row], taps, nullptr);
        out[c] = bfloat(now);
        if (p.back[row] == 0) ring[(pos & 3) * IG_W + c] = bfloat(now);
        if (!s.dose.writer) y[i] = ig_b(live[row * IG_W + c] + y[i]);
    }
    ig_steer(s.dose, direction, y, t, tid);
    for (uint i = 0; i < 9; ++i) {
        const uint at = row * IG_W + i * 256 + tid;
        result[at] = s.dose.writer ? ig_b(live[at] + y[i]) : y[i];
        if (ig_bad(result[at])) ig_flag(status, 1u << 10);
    }
}

// The same for the rows of a prompt tile, in place. Its writer has already
// added the residual, unless the convolution is what is steered, and has tested
// what it wrote, but not what comes out here.
kernel void inkling_tile_steer(
        constant InkDose &s [[buffer(0)]], device float *result [[buffer(1)]],
        device const float *live [[buffer(2)]], device const float *direction [[buffer(3)]],
        device atomic_uint *status [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float t[8];
    float y[9];
    for (uint i = 0; i < 9; ++i) y[i] = result[row * IG_W + i * 256 + tid];
    ig_steer(s, direction, y, t, tid);
    bool bad = false;
    for (uint i = 0; i < 9; ++i) {
        const uint at = row * IG_W + i * 256 + tid;
        const float x = s.writer ? ig_b(live[at] + y[i]) : y[i];
        bad |= ig_bad(x);
        result[at] = x;
    }
    if (bad) ig_flag(status, 1u);
}

struct InkHead { uint rows, stride, valid; };

// Soft cap of the scores. Flags a score that is not finite: the cap would
// turn an infinite one into an ordinary 30.
kernel void inkling_graph_cap(
        constant InkHead &p [[buffer(0)]], device float *scores [[buffer(1)]],
        device atomic_uint *status [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.valid || g.y >= p.rows) return;
    device float *x = scores + ulong(g.y) * p.stride + g.x;
    if (ig_bad(*x)) ig_flag(status, 1u << 9);
    *x = precise::tanh(*x / 30.0f) * 30.0f;
}
