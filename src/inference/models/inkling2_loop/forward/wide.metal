// Prompt tiles of up to 1024 rows. Unlike the one-row kernels, attention
// rounds a weight to BF16 before the division by the sum of the weights, not
// after it, and sums in another order. Other values round where theirs do.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
// The masks use infinities and the norm reports values that are not finite.
// The default of a runtime compile lets the compiler assume neither exists.
#pragma METAL fp math_mode(safe)

struct InkTile {
    uint start, rows, capacity, global_mode;
};
constant int ITA_Q = 32, ITA_C = 64, ITA_D = 128, ITA_W = 1024;
constant int ITA_AGES = ITA_Q + ITA_C; // one spare column keeps it even
#define ITA_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

inline float ita_b(float x) { return float(bfloat(x)); }
// On the bits, so that no compile option can remove the test.
inline bool ita_bad(float x) { return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u; }

// One head of 32 consecutive queries against 64 keys per step.
// q, k and v are allocated in whole blocks: a last partial block reads
// finite padding, which the position mask gives weight zero. A rollback
// zeroes what it leaves behind the end of the history for that reason.
kernel void inkling_tile_attention(
        constant InkTile &p [[buffer(0)]],
        device bfloat *q [[buffer(1)]], device bfloat *rel [[buffer(2)]],
        device const bfloat *table [[buffer(3)]],
        device const float *sink [[buffer(4)]], device const float *gate [[buffer(5)]],
        device bfloat *prior_k [[buffer(6)]], device bfloat *prior_v [[buffer(7)]],
        device bfloat *k [[buffer(8)]], device bfloat *v [[buffer(9)]],
        device float *out [[buffer(10)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int per = ITA_Q / 8;
    const int head = g.x, first = g.y * ITA_Q, rows = p.rows, start = p.start;
    const int tid = sg * 32 + lane;
    const bool global = p.global_mode != 0;
    threadgroup float store[ITA_Q * ITA_D]; // scores in the loop, then the result
    threadgroup bfloat probability[ITA_Q * ITA_C];
    threadgroup bfloat profile[16 * ITA_AGES];
    threadgroup bfloat bias[ITA_Q * ITA_AGES];
    threadgroup float scale[ITA_Q];
    threadgroup int moved[8]; // last step that rescaled, by SIMD group

    q += (first * 24 + head) * ITA_D;
    rel += (first * 24 + head) * 16;
    const int kv = (head / 3) * ITA_D;
    float peak[per], total[per];
    ITA_UNROLL (int j = 0; j < per; ++j) {
        const int row = first + j * 8 + sg;
        peak[j] = row < rows ? ita_b(sink[row * 24 + head]) : 0.0f;
        total[j] = 1.0f; // the sink's own term
    }

    auto tq = tensor(q, dextents<int32_t, 2>(ITA_D, ITA_Q), array<int, 2>({1, 24 * ITA_D}));
    auto tr = tensor(rel, dextents<int32_t, 2>(16, ITA_Q), array<int, 2>({1, 24 * 16}));
    auto tt = tensor(profile, dextents<int32_t, 2>(ITA_AGES, 16));
    auto tb = tensor(bias, dextents<int32_t, 2>(ITA_AGES, ITA_Q));
    auto ts = tensor(store, dextents<int32_t, 2>(ITA_C, ITA_Q));
    auto tp = tensor(probability, dextents<int32_t, 2>(ITA_C, ITA_Q));
    matmul2d<matmul2d_descriptor(ITA_Q, ITA_C, ITA_D, false, true, false,
        matmul2d_descriptor::mode::multiply), execution_simdgroups<8>> dots;
    matmul2d<matmul2d_descriptor(ITA_Q, ITA_AGES, 16, false, false, false,
        matmul2d_descriptor::mode::multiply), execution_simdgroups<8>> profiles;
    matmul2d<matmul2d_descriptor(ITA_Q, ITA_D, ITA_C, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<8>> blend;
    auto tv0 = tensor(v, dextents<int32_t, 2>(ITA_D, ITA_C), array<int, 2>({1, 1024}));
    auto acc = blend.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    ITA_UNROLL (ushort i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    if (lane == 0) moved[sg] = -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int low = start + first, high = start + min(first + ITA_Q, rows) - 1;
    int step = 0;
    for (int part = 0; part < 2; ++part) {
        // The ring's slots stay in slot order; age comes from the slot.
        const bool ring = part == 0 && !global;
        const int length = part ? high - start + 1 : (global ? start : min(start, ITA_W));
        for (int at = 0; at < length; at += ITA_C, ++step) {
            // Never read past the end of a history that is not whole blocks.
            const int base = part || at + ITA_C <= int(p.capacity) ? at : int(p.capacity) - ITA_C;
            const int origin = part ? start : 0;
            if (ring) {
                const int last = (start - 1) & (ITA_W - 1);
                const int back = last >= base && last < base + ITA_C ? 0
                    : (last - (base + ITA_C - 1)) & (ITA_W - 1);
                if (low - (start - 1 - back) >= ITA_W) continue;
            } else if (!global && low - (origin + base + ITA_C - 1) >= ITA_W) {
                continue;
            }
            // Column c of the profile is the age `youngest + c`.
            const int youngest = low - (origin + base + ITA_C - 1);
            const bool near = ring || youngest < ITA_W;
            if (near) {
                for (int i = tid; i < 16 * ITA_AGES; i += 256) {
                    const int age = youngest + i % ITA_AGES;
                    const bool inside = ring || (age >= 0 && age < ITA_W);
                    profile[i] = inside ? table[(i / ITA_AGES) * ITA_W + (age & (ITA_W - 1))] : bfloat(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                profiles.run(tr, tt, tb);
            }
            auto tk = tensor((part ? k : prior_k) + base * 1024 + kv,
                dextents<int32_t, 2>(ITA_D, ITA_C), array<int, 2>({1, 1024}));
            dots.run(tq, tk, ts);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ITA_UNROLL (int j = 0; j < per; ++j) {
                const int local = j * 8 + sg, row = first + local, pos = start + row;
                float s[2];
                float m = -INFINITY;
                ITA_UNROLL (int i = 0; i < 2; ++i) {
                    const int c = i * 32 + lane;
                    int age = pos - (origin + base + c);
                    bool live = row < rows && c + base >= at;
                    if (ring) {
                        age &= ITA_W - 1;
                        live = live && pos - age < start && pos - age >= 0;
                    } else {
                        live = live && age >= 0 && (part || base + c < start) && (global || age < ITA_W);
                    }
                    float x = ita_b(ita_b(store[local * ITA_C + c]) * 0.08838834764831845f);
                    if (near) x += float(bias[local * ITA_AGES + local + ITA_C - 1 - c]);
                    s[i] = live ? ita_b(x) : -INFINITY;
                    m = max(m, s[i]);
                }
                m = simd_max(m);
                float shrink = 1.0f;
                if (m > peak[j] + 16.0f) {
                    shrink = precise::exp(peak[j] - m);
                    peak[j] = m;
                    if (lane == 0) moved[sg] = step;
                }
                float sum = 0;
                ITA_UNROLL (int i = 0; i < 2; ++i) {
                    const float e = precise::exp(s[i] - peak[j]);
                    probability[local * ITA_C + i * 32 + lane] = bfloat(e);
                    sum += e;
                }
                total[j] = total[j] * shrink + simd_sum(sum);
                if (lane == 0) scale[local] = shrink;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_any(moved[lane & 7] == step)) {
                ITA_UNROLL (ushort i = 0; i < acc.get_capacity(); ++i)
                    if (acc.is_valid_element(i)) acc[i] *= scale[acc.get_multidimensional_index(i)[1]];
            }
            auto tv = tensor((part ? v : prior_v) + base * 1024 + kv,
                dextents<int32_t, 2>(ITA_D, ITA_C), array<int, 2>({1, 1024}));
            blend.run(tp, tv, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    ITA_UNROLL (int j = 0; j < per; ++j)
        if (lane == 0) scale[j * 8 + sg] = 1.0f / total[j];
    auto result = tensor(store, dextents<int32_t, 2>(ITA_D, ITA_Q));
    acc.store(result);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < ITA_Q * ITA_D; i += 256) {
        const int local = i / ITA_D, row = first + local;
        if (row >= rows) break;
        const uint to = (row * 24 + head) * ITA_D + i % ITA_D;
        const float sigmoid = 1.0f / (1.0f + precise::exp(-ita_b(gate[to])));
        out[to] = ita_b(ita_b(store[i] * scale[local]) * sigmoid);
    }
}

constant uint ITW = 2304;
struct InkRows {
    uint rows, sources, queries, width, columns;
};

inline float ita_group(float x, threadgroup float *t, uint tid) {
    x = simd_sum(x);
    if (tid % 32 == 0) t[tid / 32] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float y = simd_sum(tid % 32 < 8 ? t[tid % 32] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return y;
}
inline float ita_scale(float squares, threadgroup float *t, uint tid) {
    return precise::rsqrt(ita_group(squares, t, tid) / float(ITW) + 1e-6f);
}

// Softmax blend of the RMS-normalized sources of one row, for each query.
kernel void inkling_tile_mix(
        constant InkRows &p [[buffer(0)]],
        device const float *a [[buffer(1)]], device const float *b [[buffer(2)]],
        device const float *c [[buffer(3)]], device const float *d [[buffer(4)]],
        device const float *e [[buffer(5)]], device const float *query [[buffer(6)]],
        device float2 *stats [[buffer(7)]], device float *dest [[buffer(8)]],
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.rows || p.sources > 5) return;
    threadgroup float t[8];
    device const float *planes[5] = {a, b, c, d, e};
    float x[5][9], scale[5];
    for (uint j = 0; j < p.sources; ++j) {
        float squares = 0;
        for (uint i = 0; i < 9; ++i) {
            x[j][i] = planes[j][row * ITW + i * 256 + tid];
            squares += x[j][i] * x[j][i];
        }
        scale[j] = ita_scale(squares, t, tid);
    }
    for (uint q = 0; q < p.queries; ++q) {
        const uint to = q * p.rows + row;
        float score[5], peak = -INFINITY, sum = 0;
        for (uint j = 0; j < p.sources; ++j) {
            float dot = 0;
            for (uint i = 0; i < 9; ++i) dot += query[q * ITW + i * 256 + tid] * (x[j][i] * scale[j]);
            score[j] = ita_group(dot, t, tid);
            if (tid == 0) stats[to * p.sources + j] = float2(scale[j], score[j]);
            peak = max(peak, score[j]);
        }
        for (uint j = 0; j < p.sources; ++j) {
            score[j] = precise::exp((score[j] - peak) * (1.0f / 48.0f));
            sum += score[j];
        }
        for (uint i = 0; i < 9; ++i) {
            float y = 0;
            for (uint j = 0; j < p.sources; ++j) y = fma(score[j] / sum, x[j][i] * scale[j], y);
            dest[to * ITW + i * 256 + tid] = y;
        }
    }
}

// Normalized state and message side by side, the input of the message gate.
kernel void inkling_tile_pair(
        constant InkRows &p [[buffer(0)]],
        device const float *state [[buffer(1)]], device const float *message [[buffer(2)]],
        device float *pair [[buffer(3)]],
        uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g >= 2 * p.rows) return;
    threadgroup float t[8];
    device const float *x = (g & 1 ? message : state) + (g / 2) * ITW;
    float squares = 0;
    for (uint i = tid; i < ITW; i += 256) squares += x[i] * x[i];
    const float scale = ita_scale(squares, t, tid);
    for (uint i = tid; i < ITW; i += 256) pair[g * ITW + i] = x[i] * scale;
}

// F32 [rows,width] by BF16 [columns,width] to F32 [rows,columns], without
// rounding. Both widths are multiples of 64; x is allocated in blocks of 64.
kernel void inkling_tile_project(
        constant InkRows &p [[buffer(0)]],
        device float *x [[buffer(1)]], device bfloat *w [[buffer(2)]], device float *y [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]]) {
    const int across = p.columns / 64;
    const int first = (group / across) * 32, column = (group % across) * 64;
    const int k = p.width, n = p.columns;
    if (first >= int(p.rows)) return;
    matmul2d<matmul2d_descriptor(32, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<8>> mm;
    auto x0 = tensor(x, dextents<int32_t, 2>(64, 32), array<int, 2>({1, k}));
    auto w0 = tensor(w, dextents<int32_t, 2>(64, 64), array<int, 2>({1, k}));
    auto acc = mm.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();
    ITA_UNROLL (ushort i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (int at = 0; at < k; at += 64) {
        auto tx = tensor(x + first * k + at, dextents<int32_t, 2>(64, 32), array<int, 2>({1, k}));
        auto tw = tensor(w + column * k + at, dextents<int32_t, 2>(64, 64), array<int, 2>({1, k}));
        mm.run(tx, tw, acc);
    }
    auto ty = tensor(y + first * n + column,
        dextents<int32_t, 2>(64, min(32, int(p.rows) - first)), array<int, 2>({1, n}));
    acc.store(ty);
}

// The learned RMS norm, after the message gate when there is a message.
kernel void inkling_tile_norm(
        constant InkRows &p [[buffer(0)]],
        device const float *state [[buffer(1)]], device const bfloat *gamma [[buffer(2)]],
        device bfloat *dest [[buffer(3)]], device atomic_uint *status [[buffer(4)]],
        device const float *message [[buffer(5)]], device const float *forget [[buffer(6)]],
        device const float *gain [[buffer(7)]],
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float t[8];
    float x[9], squares = 0;
    bool bad = false;
    for (uint i = 0; i < 9; ++i) {
        const uint at = row * ITW + i * 256 + tid;
        x[i] = state[at];
        if (p.sources == 2) {
            const float f = forget[at], g = gain[at];
            // tanh would turn an infinite projection into a finite gate.
            bad |= ita_bad(f) || ita_bad(g);
            x[i] = (1.0f - precise::tanh(f)) * x[i] + precise::tanh(g) * message[at];
        }
        squares += x[i] * x[i];
    }
    const float scale = ita_scale(squares, t, tid);
    for (uint i = 0; i < 9; ++i) {
        const float y = ita_b((x[i] * scale) * float(gamma[i * 256 + tid]));
        bad |= ita_bad(y);
        dest[row * ITW + i * 256 + tid] = bfloat(y);
    }
    if (bad) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}
