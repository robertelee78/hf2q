// The steps between the products of a prompt tile whose projections are stored
// as BF16. Arithmetic and roundings are those of inkling_state_queries, _kv,
// _writer and _commit, which round the F32 projections when they read them.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#define IL_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

struct InkPlanes { uint start, rows, global, boundary, ffn; };

inline float il_b(float x) { return float(bfloat(x)); }
inline bool il_bad(bfloat x) { return (as_type<ushort>(x) & 0x7f80) == 0x7f80; }
// Zero, or NaN for a value that is not finite: an infinite sum would make a
// row of zeros, which no flag reports.
inline float il_fault(float x) {
    return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u ? NAN : 0.0f;
}
inline float il_clip(float squares, float limit) {
    return min(1.0f, limit / (precise::sqrt(squares) + 1e-6f)) + il_fault(squares);
}
inline void il_report(device atomic_uint *status, bool bad) {
    if (bad) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}

kernel void inkling_tile_queries(
        constant InkPlanes &p [[buffer(0)]],
        device const bfloat *q [[buffer(1)]], device const bfloat *rel [[buffer(2)]],
        device const bfloat *qs [[buffer(3)]], device const bfloat *rs [[buffer(4)]],
        device bfloat *query [[buffer(5)]], device bfloat *relative [[buffer(6)]],
        device atomic_uint *status [[buffer(7)]],
        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint head = g.y * 24 + g.x, pos = p.start + g.y;
    const float tau = p.global && pos >= 8192 ?
        1.0f + 0.1f * precise::log(float(pos + 1) / 8192.0f) : 1.0f;
    float x[4], squares = 0;
    IL_UNROLL (uint i = 0; i < 4; ++i) {
        const uint j = tid + i * 32;
        x[i] = float(q[head * 128 + j]) * float(qs[g.x * 128 + j]);
        squares += x[i] * x[i];
    }
    const float scale = il_clip(simd_sum(squares), 22.62741699797f);
    bool bad = false;
    IL_UNROLL (uint i = 0; i < 4; ++i) {
        const bfloat y = bfloat(il_b(x[i] * scale) * tau);
        bad |= il_bad(y);
        query[head * 128 + tid + i * 32] = y;
    }
    const uint j = head * 16 + tid;
    const float y = tid < 16 ? float(rel[j]) * float(rs[g.x * 16 + tid]) : 0;
    const float gain = il_clip(simd_sum(y * y), 8.0f);
    if (tid < 16) {
        const bfloat z = bfloat(il_b(y * gain) * tau);
        bad |= il_bad(z);
        relative[j] = z;
    }
    il_report(status, bad);
}

// The sum of a sample and the three before it, weighted by the taps.
template <typename T>
inline float il_conv(constant InkPlanes &p, uint row, uint c, uint width, device const T *raw,
        device const bfloat *history, device const bfloat *taps, device const bfloat *coeff, bool dynamic) {
    const uint pos = p.start + row, n = min(4u, pos + 1);
    float sum = 0;
    for (uint j = 0; j < n; ++j) {
        const uint lag = dynamic ? j : n - j - 1;
        const float sample = lag <= row ? il_b(float(raw[(row - lag) * width + c])) :
            float(history[((pos - lag) & 3) * width + c]);
        float tap = float(taps[(dynamic ? lag : 3 - lag) * width + c]);
        if (dynamic) tap += float(coeff[(row * 8 + c / 128) * 4 + lag]);
        sum += tap * sample;
    }
    return il_b((sum + il_b(float(raw[row * width + c]))) / (dynamic ? 3.0f : 2.2360679775f));
}

kernel void inkling_tile_kv(
        constant InkPlanes &p [[buffer(0)]],
        device const bfloat *key [[buffer(1)]], device const bfloat *value [[buffer(2)]],
        device const bfloat *kh [[buffer(3)]], device const bfloat *vh [[buffer(4)]],
        device const bfloat *kt [[buffer(5)]], device const bfloat *vt [[buffer(6)]],
        device const bfloat *dk [[buffer(7)]], device const bfloat *dv [[buffer(8)]],
        device bfloat *keys [[buffer(9)]], device bfloat *values [[buffer(10)]],
        device atomic_uint *status [[buffer(11)]],
        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const bool is_k = g.x < 8;
    const uint base = (g.x % 8) * 128 + tid;
    float x[4], squares = 0;
    IL_UNROLL (uint i = 0; i < 4; ++i) {
        x[i] = il_conv(p, g.y, base + 32 * i, 1024, is_k ? key : value, is_k ? kh : vh,
            is_k ? kt : vt, is_k ? dk : dv, p.global != 0);
        squares += x[i] * x[i];
    }
    squares = simd_sum(squares);
    const float gain = is_k ? il_clip(squares, 22.62741699797f) :
        precise::rsqrt(squares / 128.0f + 1e-6f) + il_fault(squares);
    device bfloat *dst = is_k ? keys : values;
    bool bad = false;
    IL_UNROLL (uint i = 0; i < 4; ++i) {
        const bfloat y = bfloat(x[i] * gain);
        bad |= il_bad(y);
        dst[g.y * 1024 + base + 32 * i] = y;
    }
    il_report(status, bad);
}

// The convolution of a half visit's output, added to what came in. At a
// boundary that is kept apart, and after the experts the sum is rounded.
template <typename T> kernel void inkling_tile_writer(
        constant InkPlanes &p [[buffer(0)]], device const T *raw [[buffer(1)]],
        device const bfloat *taps [[buffer(2)]], device const bfloat *history [[buffer(3)]],
        device const float *live [[buffer(4)]], device float *save [[buffer(5)]],
        device float *result [[buffer(6)]], device atomic_uint *status [[buffer(7)]],
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    bool bad = false;
    IL_UNROLL (uint c = tid; c < 2304; c += 256) {
        const uint i = row * 2304 + c;
        const float x = live[i];
        const float writer = il_conv(p, row, c, 2304, raw, history, taps, history, false);
        const float y = p.boundary ? writer : p.ffn ? il_b(x + writer) : x + writer;
        if (p.boundary) save[i] = x;
        result[i] = y;
        bad |= (as_type<uint>(y) & 0x7f800000u) == 0x7f800000u;
    }
    il_report(status, bad);
}
#define IL_WRITER(T) template [[host_name("inkling_tile_writer_" #T)]] kernel void inkling_tile_writer<T>( \
    constant InkPlanes &, device const T *, device const bfloat *, device const bfloat *,                   \
    device const float *, device float *, device float *, device atomic_uint *, uint, uint);
IL_WRITER(bfloat) IL_WRITER(float)

// Group 0 to 3: what the last rows leave in the short histories. The others:
// a row of keys and values, the last row first. A ring has no place for more
// rows than it holds.
kernel void inkling_tile_commit(
        constant InkPlanes &p [[buffer(0)]], device const bfloat4 *k [[buffer(1)]],
        device const bfloat4 *v [[buffer(2)]], device const bfloat *rk [[buffer(3)]],
        device const bfloat *rv [[buffer(4)]], device const bfloat *ra [[buffer(5)]],
        device const float *rf [[buffer(6)]], device bfloat4 *keys [[buffer(7)]],
        device bfloat4 *values [[buffer(8)]], device bfloat *kh [[buffer(9)]],
        device bfloat *vh [[buffer(10)]], device bfloat *ah [[buffer(11)]],
        device bfloat *fh [[buffer(12)]],
        uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint back = g < 4 ? g : g - 4;
    if (back >= p.rows) return;
    const uint row = p.rows - 1 - back, pos = p.start + row;
    if (g < 4) {
        const uint slot = pos & 3;
        IL_UNROLL (uint c = tid; c < 2304; c += 256) {
            if (c < 1024) {
                kh[slot * 1024 + c] = rk[row * 1024 + c];
                vh[slot * 1024 + c] = rv[row * 1024 + c];
            }
            ah[slot * 2304 + c] = ra[row * 2304 + c];
            fh[slot * 2304 + c] = bfloat(rf[row * 2304 + c]);
        }
        return;
    }
    const ulong slot = p.global ? pos : pos & 1023;
    keys[slot * 256 + tid] = k[row * 256 + tid];
    values[slot * 256 + tid] = v[row * 256 + tid];
}
