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
    uint start, rows, capacity, skip;
};
constant int ITA_Q = 16, ITA_C = 32, ITA_D = 128, ITA_W = 1024;
constant int ITA_APART = 32 * ITA_C; // keys between two waits
constant float ITA_NEVER = -FLT_MAX; // below every BF16 score, so its weight is zero
#define ITA_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

inline float ita_b(float x) { return float(bfloat(x)); }
// On the bits, so that no compile option can remove the test.
inline bool ita_bad(float x) { return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u; }

// Attention of one head for 16 consecutive queries, read 32 keys at a time by
// one SIMD group that keeps queries, scores and weights in its registers.
//
// Every lane holds the same part of a 16-row tile: rows `ita_row` and
// `ita_row + 8`, and of every 16 columns the four from `ita_column` on. Element
// i lies in the second row when i & 4 is set. inkling_tile_layout tests this.
inline short ita_row(ushort lane) { return ((lane >> 2) & 4) | ((lane >> 1) & 3); }
inline short ita_column(ushort lane) { return (((lane >> 2) & 2) | (lane & 1)) * 4; }
inline short ita_column(ushort lane, int i) { return (i / 8) * 16 + ita_column(lane) + i % 4; }
inline float ita_row_max(float x) {
    x = max(x, simd_shuffle_xor(x, 1));
    return max(x, simd_shuffle_xor(x, 8));
}
inline float ita_row_sum(float x) {
    x += simd_shuffle_xor(x, 1);
    return x + simd_shuffle_xor(x, 8);
}

typedef matmul2d<matmul2d_descriptor(ITA_Q, ITA_C, ITA_D, false, true, false,
    matmul2d_descriptor::mode::multiply), execution_simdgroup> ita_dots;
typedef matmul2d<matmul2d_descriptor(ITA_Q, ITA_D, ITA_C, false, false, false,
    matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> ita_blend;
typedef dextents<int32_t, 2> ita_shape;
typedef tensor<device bfloat, ita_shape, tensor_inline> ita_plane;

struct ita_rows {
    int row[2];
    bool filled[2];
    float peak[2], total[2];
    float4 states[2][4];
};
// Keys base..base + 32, of which those before `at` were read already.
// Position 0 of the buffer is position `origin` of the history.
struct ita_block {
    int base, at, origin;
    bool ring, own;
};

// The functions that take registers of the tensor units must be inlined: as a
// call, the compiler of macOS 27.2 gave wrong values. Some forms of the global
// kernel gave wrong scores, on macOS 27.3 and with other source on 27.2.1, as
// if read before the product had finished; a barrier between the two repaired
// those tried on both. The elements are copied out before any decision and
// written without one.
//
// One block for both rows of the lane. FAR: every row sees all its keys, past
// the last learned distance and so without a bias.
template <bool FAR, bool GLOBAL, typename Query, typename Sum>
METAL_FUNC void ita_step(thread ita_dots &dots, thread ita_blend &blend, thread Query &query,
        thread Sum &acc, thread ita_rows &rows, device bfloat *k, device bfloat *v,
        device const bfloat *table, const ita_block b, const int start, const ushort lane) {
    const array<int, 2> across = {1, 1024};
    ita_plane keys(k + b.base * 1024, ita_shape(ITA_D, ITA_C), across);
    ita_plane values(v + b.base * 1024, ita_shape(ITA_D, ITA_C), across);
    auto score = dots.template get_destination_cooperative_tensor<Query, ita_plane, float>();
    dots.run(query, keys, score);
    simdgroup_barrier(mem_flags::mem_none);
    float x[ITA_C / 2], top[2] = {ITA_NEVER, ITA_NEVER}, shrink[2], sum[2] = {0, 0};
    ITA_UNROLL (int i = 0; i < ITA_C / 2; ++i) x[i] = score[i];
    ITA_UNROLL (int i = 0; i < ITA_C / 2; ++i) {
        const int r = (i >> 2) & 1;
        x[i] = ita_b(ita_b(x[i]) * 0.08838834764831845f);
        if (!FAR) {
            const int c = b.base + ita_column(lane, i), pos = start + rows.row[r];
            int age = pos - (b.origin + c);
            bool live = rows.filled[r] && c >= b.at;
            if (b.ring) {
                age &= ITA_W - 1;
                live = live && pos - age < start && pos - age >= 0;
            } else {
                live = live && age >= 0 && (b.own || c < start) && (GLOBAL || age < ITA_W);
            }
            if (live && age < ITA_W) {
                float bias = 0;
                ITA_UNROLL (int j = 0; j < 16; ++j)
                    bias += rows.states[r][j / 4][j % 4] * float(table[j * ITA_W + age]);
                x[i] = ita_b(x[i] + ita_b(bias));
            }
            x[i] = live ? x[i] : ITA_NEVER;
        }
        top[r] = max(top[r], x[i]);
    }
    ITA_UNROLL (int r = 0; r < 2; ++r) {
        top[r] = ita_row_max(top[r]);
        const bool moved = top[r] > rows.peak[r] + 16.0f;
        shrink[r] = moved ? fast::exp(rows.peak[r] - top[r]) : 1.0f;
        rows.peak[r] = moved ? top[r] : rows.peak[r];
    }
    auto weight = dots.template get_destination_cooperative_tensor<Query, ita_plane, bfloat>();
    ITA_UNROLL (int i = 0; i < ITA_C / 2; ++i) {
        const int r = (i >> 2) & 1;
        const float e = fast::exp(x[i] - rows.peak[r]);
        weight[i] = bfloat(e);
        sum[r] += e;
    }
    ITA_UNROLL (int r = 0; r < 2; ++r)
        rows.total[r] = rows.total[r] * shrink[r] + ita_row_sum(sum[r]);
    ITA_UNROLL (int i = 0; i < ITA_D / 2; ++i) acc[i] *= shrink[(i >> 2) & 1];
    auto left = blend.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(weight);
    blend.run(left, values, acc);
}

// `count` blocks are read. From the one with number `at` on, their place is
// `gap` blocks further.
struct ita_span {
    int count, at, gap;
};
// Which blocks of the ring hold a key for the row at position `low` or a later
// one. The others are the oldest: they follow the newest key in slot order.
inline ita_span ita_ring_span(const int start, const int low) {
    const int blocks = (min(start, ITA_W) + ITA_C - 1) / ITA_C, newest = (start - 1) & (ITA_W - 1);
    const int at = start > ITA_W ? (newest / ITA_C + 1) % (ITA_W / ITA_C) : 0;
    // Of the newest key in the oldest block. In each block after it, it is 32 less.
    const int age = low - start + 1 + ((newest - at * ITA_C - ITA_C + 1) & (ITA_W - 1));
    const int gap = low - start + 1 >= ITA_W ? blocks
        : age < ITA_W ? 0 : min((age - ITA_W) / ITA_C + 1, max(blocks - 1, 0));
    const int wrapped = at + gap - blocks;
    return {blocks - gap, wrapped > 0 ? 0 : at, wrapped > 0 ? wrapped : gap};
}

// Which blocks of the tile's own keys the rows from `first` to `last` see.
inline ita_span ita_own_span(const int first, const int last) {
    const int before = max(first - ITA_W + 1, 0) / ITA_C;
    return {last / ITA_C + 1 - before, 0, before};
}

// All buffers of rows but sink and gate are allocated in whole blocks: a last
// partial block reads finite padding, which the position mask gives weight zero. A rollback
// zeroes what it leaves behind the end of the history for that reason.
// WAIT: the four SIMD groups of a threadgroup, whose rows start at `group`, wait for each
// other now and then, so that they read a block of keys while it is still in the cache.
// They do so only for blocks that all of them read in the same loop, and not at all if
// one of them has no rows.
template <bool GLOBAL, bool FIRST, bool WAIT, typename T>
METAL_FUNC void ita_attend(constant InkTile &p, device bfloat *q, device const bfloat *rel,
        device const bfloat *table, device const T *sink, device const T *gate,
        device bfloat *prior_k, device bfloat *prior_v, device bfloat *k, device bfloat *v,
        device T *out, const int head, const int first, const int group, const ushort lane) {
    const int count = p.rows, start = p.start;
    if (first >= count) return;
    ita_dots dots;
    ita_blend blend;
    auto query = dots.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    query.load(ita_plane(q + (first * 24 + head) * ITA_D, ita_shape(ITA_D, ITA_Q),
        array<int, 2>({1, 24 * ITA_D})));
    typedef remove_addrspace_t<decltype(query)> Query;
    typedef remove_addrspace_t<decltype(blend.template get_left_input_cooperative_tensor<
        bfloat, bfloat, float>(declval<thread decltype(dots.template
            get_destination_cooperative_tensor<Query, ita_plane, bfloat>()) &>()))> Left;
    auto acc = blend.template get_destination_cooperative_tensor<Left, ita_plane, float>();
    ITA_UNROLL (int i = 0; i < ITA_D / 2; ++i) acc[i] = 0.0f;

    ita_rows rows;
    ITA_UNROLL (int r = 0; r < 2; ++r) {
        rows.row[r] = first + ita_row(lane) + r * 8;
        rows.filled[r] = rows.row[r] < count;
        const int at = (rows.filled[r] ? rows.row[r] : first) * 24 + head;
        rows.peak[r] = ita_b(sink[at]);
        rows.total[r] = 1.0f; // the sink's own term
        ITA_UNROLL (int i = 0; i < 4; ++i)
            rows.states[r][i] = float4(((device const bfloat4 *)(rel + at * 16))[i]);
    }

    const int kv = (head / 3) * ITA_D;
    const bool four = WAIT && group + 3 * ITA_Q < count;
    const int low = start + first, high = start + min(first + ITA_Q, count) - 1;
    if (GLOBAL) {
        // The tile's own keys lie behind the history (inkling_tile_append), so one
        // pass reads both. Keys past the last learned distance need no mask and
        // no bias. The first tile of a text has few of them, and its kernel is
        // faster without a loop for them.
        const int far = FIRST ? 0 : max(low - ITA_W + 1, 0) / ITA_C * ITA_C;
        const int all_far = start + group - ITA_W + 1 - ITA_C, last = start + group + ITA_Q - 1;
        int at = 0;
        if (!FIRST) for (; at < far; at += ITA_C) {
            if (four && at <= all_far && at % ITA_APART == 0) threadgroup_barrier(mem_flags::mem_none);
            ita_step<true, GLOBAL>(dots, blend, query, acc, rows, prior_k + kv, prior_v + kv,
                table, {at, at, 0, false, true}, start, lane);
        }
        for (; at <= high; at += ITA_C) {
            // After a history, waits for the few near keys cost more than they give.
            if (FIRST && four && at <= last && at % ITA_APART == 0) threadgroup_barrier(mem_flags::mem_none);
            const int base = min(at, int(p.capacity) - ITA_C);
            ita_step<false, GLOBAL>(dots, blend, query, acc, rows, prior_k + kv, prior_v + kv,
                table, {base, at, 0, false, true}, start, lane);
        }
    } else {
        // The blocks in the window are counted before the loop. With a
        // `continue` for the others inside it, an M5 Max on macOS 27.3 now and
        // then left the tile's own keys out of 16 rows of a head.
        for (int part = 0; part < 2; ++part) {
            // The ring's slots stay in slot order; age comes from the slot.
            const ita_span span = part ? ita_own_span(first, high - start) : ita_ring_span(start, low);
            int shared = four ? span.count : 0;
            if (four) ITA_UNROLL (int i = 0; i < 4; ++i) {
                const int f = group + i * ITA_Q;
                shared = min(shared, (part ? ita_own_span(f, f + ITA_Q - 1) : ita_ring_span(start, start + f)).count);
            }
            for (int j = 0; j < span.count; ++j) {
                if (j < shared && j % (ITA_APART / ITA_C) == 0) threadgroup_barrier(mem_flags::mem_none);
                const int at = (j + (j >= span.at ? span.gap : 0)) * ITA_C;
                // Never read past the end of a history that is not whole blocks.
                const int base = part || at + ITA_C <= int(p.capacity) ? at : int(p.capacity) - ITA_C;
                ita_step<false, GLOBAL>(dots, blend, query, acc, rows, (part ? k : prior_k) + kv,
                    (part ? v : prior_v) + kv, table, {base, at, part ? start : 0, part == 0, part == 1},
                    start, lane);
            }
        }
    }

    const float scale[2] = {1.0f / rows.total[0], 1.0f / rows.total[1]};
    float sums[ITA_D / 2];
    ITA_UNROLL (int i = 0; i < ITA_D / 2; ++i) sums[i] = acc[i];
    // The projection of the output finds one that is not finite: such an input makes
    // its whole row so. A test here would cost a fifth of a local visit.
    ITA_UNROLL (int i = 0; i < ITA_D / 2; ++i) {
        const int r = (i >> 2) & 1;
        if (!rows.filled[r]) continue;
        const int to = (rows.row[r] * 24 + head) * ITA_D + ita_column(lane, i);
        const float sigmoid = 1.0f / (1.0f + precise::exp(-ita_b(gate[to])));
        out[to] = T(ita_b(ita_b(sums[i] * scale[r]) * sigmoid));
    }
}

// Four SIMD groups take 64 rows of one head.
#define ITA_KERNEL(NAME, GLOBAL, FIRST, WAIT, T)                                                   \
kernel void NAME(                                                                                  \
        constant InkTile &p [[buffer(0)]],                                                         \
        device bfloat *q [[buffer(1)]], device const bfloat *rel [[buffer(2)]],                    \
        device const bfloat *table [[buffer(3)]],                                                  \
        device const T *sink [[buffer(4)]], device const T *gate [[buffer(5)]],                    \
        device bfloat *prior_k [[buffer(6)]], device bfloat *prior_v [[buffer(7)]],                \
        device bfloat *k [[buffer(8)]], device bfloat *v [[buffer(9)]],                            \
        device T *out [[buffer(10)]],                                                              \
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],       \
        ushort sg [[simdgroup_index_in_threadgroup]]) {                                            \
    const int first = p.skip + g.y * 64;                                                           \
    ita_attend<GLOBAL, FIRST, WAIT, T>(p, q, rel, table, sink, gate, prior_k, prior_v, k, v, out,  \
        g.x, first + sg * ITA_Q, first, lane);                                                     \
}
// Sink, gate and output are F32, or BF16 (_b) where the projections store it.
ITA_KERNEL(inkling_tile_global, true, false, false, float)
ITA_KERNEL(inkling_tile_global_wait, true, false, true, float)
ITA_KERNEL(inkling_tile_global_first, true, true, false, float)
ITA_KERNEL(inkling_tile_global_first_wait, true, true, true, float)
ITA_KERNEL(inkling_tile_local, false, false, false, float)
ITA_KERNEL(inkling_tile_local_wait, false, false, true, float)
ITA_KERNEL(inkling_tile_global_b, true, false, false, bfloat)
ITA_KERNEL(inkling_tile_global_wait_b, true, false, true, bfloat)
ITA_KERNEL(inkling_tile_global_first_b, true, true, false, bfloat)
ITA_KERNEL(inkling_tile_global_first_wait_b, true, true, true, bfloat)
ITA_KERNEL(inkling_tile_local_b, false, false, false, bfloat)
ITA_KERNEL(inkling_tile_local_wait_b, false, false, true, bfloat)

// Puts a tile's keys and values behind the history of a global visit, and zeros
// after them to the end of the block: a zero weight does not hide a NaN.
kernel void inkling_tile_append(
        constant InkTile &p [[buffer(0)]],
        device const bfloat4 *k [[buffer(1)]], device const bfloat4 *v [[buffer(2)]],
        device bfloat4 *prior_k [[buffer(3)]], device bfloat4 *prior_v [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint to = p.start + row;
    if (to >= p.capacity) return;
    const bool filled = row < p.rows;
    const ulong from = (filled ? row : 0) * 256 + lane;
    prior_k[ulong(to) * 256 + lane] = select(bfloat4(0), k[from], filled);
    prior_v[ulong(to) * 256 + lane] = select(bfloat4(0), v[from], filled);
}

// How many elements of the attention's tiles a lane does not find where
// ita_row and ita_column say.
kernel void inkling_tile_layout(
        device atomic_uint *wrong [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {
    ita_dots dots;
    ita_blend blend;
    auto score = dots.template get_destination_cooperative_tensor<ita_plane, ita_plane, float>();
    auto value = blend.template get_destination_cooperative_tensor<ita_plane, ita_plane, float>();
    // The layout may depend on the type of the elements.
    auto weight = dots.template get_destination_cooperative_tensor<ita_plane, ita_plane, bfloat>();
    uint count = score.get_capacity() != ITA_C / 2 || value.get_capacity() != ITA_D / 2
        || weight.get_capacity() != ITA_C / 2;
    for (int i = 0; i < ITA_D / 2; ++i) {
        const int column = ita_column(lane, i), row = ita_row(lane) + ((i >> 2) & 1) * 8;
        const auto a = value.get_multidimensional_index(i);
        count += a[0] != column || a[1] != row;
        if (i >= ITA_C / 2) continue;
        const auto b = score.get_multidimensional_index(i);
        const auto c = weight.get_multidimensional_index(i);
        count += b[0] != column || b[1] != row || c[0] != column || c[1] != row;
    }
    atomic_fetch_add_explicit(wrong, count, memory_order_relaxed);
}

constant uint ITW = 2304;
struct InkRows {
    uint rows, sources, query, width, columns;
};

// Sums over the threadgroup's 256 lanes, all N at once.
template <int N>
METAL_FUNC void ita_group(thread float (&x)[N], threadgroup float *t, uint tid) {
    ITA_UNROLL (int i = 0; i < N; ++i) {
        x[i] = simd_sum(x[i]);
        if (tid % 32 == 0) t[i * 8 + tid / 32] = x[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ITA_UNROLL (int i = 0; i < N; ++i)
        x[i] = simd_sum(tid % 32 < 8 ? t[i * 8 + tid % 32] : 0.0f);
}
inline float ita_scale(float squares) { return precise::rsqrt(squares / float(ITW) + 1e-6f); }

// Softmax blend of the RMS-normalized sources of one row for query `p.query`.
// The number of sources is fixed when the kernel is built: with a count read at
// run time the same work takes twice as long.
template <int N>
METAL_FUNC void ita_mix(constant InkRows &p, thread device const float *(&planes)[5],
        device const float *query, device float2 *stats, device float *dest,
        device atomic_uint *status, uint row, uint tid, threadgroup float *t) {
    float x[N][9], scale[N], score[N];
    ITA_UNROLL (int j = 0; j < N; ++j) {
        scale[j] = 0;
        ITA_UNROLL (uint i = 0; i < 9; ++i) {
            x[j][i] = planes[j][row * ITW + i * 256 + tid];
            scale[j] += x[j][i] * x[j][i];
        }
    }
    ita_group(scale, t, tid);
    ITA_UNROLL (int j = 0; j < N; ++j) {
        scale[j] = ita_scale(scale[j]);
        score[j] = 0;
        ITA_UNROLL (uint i = 0; i < 9; ++i)
            score[j] += query[p.query * ITW + i * 256 + tid] * (x[j][i] * scale[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ita_group(score, t, tid);
    const uint to = p.query * p.rows + row;
    float peak = -INFINITY, sum = 0;
    ITA_UNROLL (int j = 0; j < N; ++j) {
        if (tid == 0) {
            stats[to * N + j] = float2(scale[j], score[j]);
            if (ita_bad(scale[j]) || ita_bad(score[j]) || scale[j] <= 0)
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        peak = max(peak, score[j]);
    }
    ITA_UNROLL (int j = 0; j < N; ++j) {
        score[j] = precise::exp((score[j] - peak) * (1.0f / 48.0f));
        sum += score[j];
    }
    bool bad = false;
    ITA_UNROLL (uint i = 0; i < 9; ++i) {
        float y = 0;
        ITA_UNROLL (int j = 0; j < N; ++j) y = fma(score[j] / sum, x[j][i] * scale[j], y);
        bad |= ita_bad(y);
        dest[to * ITW + i * 256 + tid] = y;
    }
    if (bad) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}
#define ITA_MIX(NAME, N)                                                                           \
kernel void NAME(                                                                                  \
        constant InkRows &p [[buffer(0)]],                                                         \
        device const float *a [[buffer(1)]], device const float *b [[buffer(2)]],                  \
        device const float *c [[buffer(3)]], device const float *d [[buffer(4)]],                  \
        device const float *e [[buffer(5)]], device const float *query [[buffer(6)]],              \
        device float2 *stats [[buffer(7)]], device float *dest [[buffer(8)]],                      \
        device atomic_uint *status [[buffer(9)]],                                                  \
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
    threadgroup float t[8 * N];                                                                    \
    device const float *planes[5] = {a, b, c, d, e};                                               \
    ita_mix<N>(p, planes, query, stats, dest, status, row, tid, t);                                \
}
ITA_MIX(inkling_tile_mix_5, 5)

typedef matmul2d<matmul2d_descriptor(16, 32, 64, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> ita_product;
typedef tensor<device float, ita_shape, tensor_inline> ita_floats;

// F32 [rows,width] by BF16 [columns,width] to F32 [rows,columns], without
// rounding. Both widths are multiples of 64; x is allocated in blocks of 64.
// `sum` receives 16 rows of 32 columns over blocks `at` to `end` of the width.
template <typename Sum>
METAL_FUNC void ita_project(thread ita_product &mm, thread Sum &sum, device float *x,
        device bfloat *w, const int k, int at, const int end) {
    ITA_UNROLL (ushort i = 0; i < sum.get_capacity(); ++i)
        if (sum.is_valid_element(i)) sum[i] = 0.0f;
    for (; at < end; ++at) {
        ita_floats tx(x + at * 64, ita_shape(64, 16), array<int, 2>({1, k}));
        ita_plane tw(w + at * 64, ita_shape(64, 32), array<int, 2>({1, k}));
        mm.run(tx, tw, sum);
    }
}

// Many columns: each of the four SIMD groups makes a tile.
kernel void inkling_tile_up(
        constant InkRows &p [[buffer(0)]],
        device float *x [[buffer(1)]], device bfloat *w [[buffer(2)]], device float *y [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int k = p.width, n = p.columns, tile = group * 4 + sg;
    const int first = tile / (n / 32) * 16, column = tile % (n / 32) * 32;
    if (first >= int(p.rows)) return;
    ita_product mm;
    auto sum = mm.template get_destination_cooperative_tensor<ita_floats, ita_plane, float>();
    ita_project(mm, sum, x + first * k, w + column * k, k, 0, k / 64);
    ita_floats out(y + first * n + column, ita_shape(32, min(16, int(p.rows) - first)),
        array<int, 2>({1, n}));
    sum.store(out);
}

// Few columns of a wide row would leave most of the GPU idle: eight SIMD
// groups share the width of a tile and add their parts.
kernel void inkling_tile_down(
        constant InkRows &p [[buffer(0)]],
        device float *x [[buffer(1)]], device bfloat *w [[buffer(2)]], device float *y [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const int k = p.width, n = p.columns, blocks = k / 64;
    const int first = int(group) / (n / 32) * 16, column = int(group) % (n / 32) * 32;
    if (first >= int(p.rows)) return;
    threadgroup float parts[8][16 * 32];
    ita_product mm;
    auto sum = mm.template get_destination_cooperative_tensor<ita_floats, ita_plane, float>();
    ita_project(mm, sum, x + first * k, w + column * k, k, blocks * sg / 8, blocks * (sg + 1) / 8);
    auto part = tensor(parts[sg], ita_shape(32, 16));
    sum.store(part);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int row = sg; row < 16 && first + row < int(p.rows); row += 8) {
        float total = 0;
        ITA_UNROLL (int i = 0; i < 8; ++i) total += parts[i][row * 32 + lane];
        y[(first + row) * n + column + lane] = total;
    }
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
    float x[9], squares[1] = {0};
    bool bad = false;
    ITA_UNROLL (uint i = 0; i < 9; ++i) {
        const uint at = row * ITW + i * 256 + tid;
        x[i] = state[at];
        if (p.sources == 2) {
            const float f = forget[at], g = gain[at];
            // tanh would turn an infinite projection into a finite gate.
            bad |= ita_bad(f) || ita_bad(g);
            x[i] = (1.0f - precise::tanh(f)) * x[i] + precise::tanh(g) * message[at];
        }
        squares[0] += x[i] * x[i];
    }
    ita_group(squares, t, tid);
    const float scale = ita_scale(squares[0]);
    ITA_UNROLL (uint i = 0; i < 9; ++i) {
        const float y = ita_b((x[i] * scale) * float(gamma[i * 256 + tid]));
        bad |= ita_bad(y);
        dest[row * ITW + i * 256 + tid] = bfloat(y);
    }
    if (bad) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}

// The raw key, value and writers of row `query`, one after the other and
// rounded as in the caches. `width` is that of a key.
template <typename T> kernel void inkling_tile_trail(
        constant InkRows &p [[buffer(0)]],
        device const T *key [[buffer(1)]], device const T *value [[buffer(2)]],
        device const T *attention [[buffer(3)]], device const float *experts [[buffer(4)]],
        device bfloat *dest [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    const uint both = 2 * p.width;
    const bool kv = i < both;
    const uint width = kv ? p.width : ITW, at = kv ? i : i - both;
    if (at >= 2 * width) return;
    const uint from = p.query * width + at % width;
    dest[i] = at < width ? bfloat((kv ? key : attention)[from])
        : kv ? bfloat(value[from]) : bfloat(experts[from]);
}
#define ITA_TRAIL(T) template [[host_name("inkling_tile_trail_" #T)]] kernel void inkling_tile_trail<T>( \
    constant InkRows &, device const T *, device const T *, device const T *, device const float *,    \
    device bfloat *, uint);
ITA_TRAIL(float) ITA_TRAIL(bfloat)

// The key and value of row `query`, one after the other.
kernel void inkling_tile_ring(
        constant InkRows &p [[buffer(0)]],
        device const bfloat *key [[buffer(1)]], device const bfloat *value [[buffer(2)]],
        device bfloat *dest [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= 2 * p.width) return;
    dest[i] = (i < p.width ? key : value)[p.query * p.width + i % p.width];
}

// One row's sources, normalized, kept by the 256 threads that read them.
template <int N>
METAL_FUNC void ita_read(thread device const float *(&planes)[5], thread float (&x)[N][9],
        thread float (&scale)[N], uint row, uint tid, threadgroup float *t) {
    ITA_UNROLL (int j = 0; j < N; ++j) {
        scale[j] = 0;
        ITA_UNROLL (uint i = 0; i < 9; ++i) {
            x[j][i] = planes[j][row * ITW + i * 256 + tid];
            scale[j] += x[j][i] * x[j][i];
        }
    }
    ita_group(scale, t, tid);
    ITA_UNROLL (int j = 0; j < N; ++j) scale[j] = ita_scale(scale[j]);
}
// The blends of those sources for Q queries, as ita_mix makes them one by one.
template <int N, int Q>
METAL_FUNC bool ita_blends(thread float (&x)[N][9], thread float (&scale)[N], device const float *query,
        thread float (&y)[Q][9], uint tid, threadgroup float *t) {
    float score[N * Q];
    ITA_UNROLL (int q = 0; q < Q; ++q) ITA_UNROLL (int j = 0; j < N; ++j) {
        score[q * N + j] = 0;
        ITA_UNROLL (uint i = 0; i < 9; ++i)
            score[q * N + j] += query[q * ITW + i * 256 + tid] * (x[j][i] * scale[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ita_group(score, t, tid);
    bool bad = false;
    ITA_UNROLL (int j = 0; j < N; ++j) bad |= ita_bad(scale[j]) || scale[j] <= 0;
    ITA_UNROLL (int q = 0; q < Q; ++q) {
        float peak = -INFINITY, sum = 0;
        ITA_UNROLL (int j = 0; j < N; ++j) {
            bad |= ita_bad(score[q * N + j]);
            peak = max(peak, score[q * N + j]);
        }
        ITA_UNROLL (int j = 0; j < N; ++j) {
            score[q * N + j] = precise::exp((score[q * N + j] - peak) * (1.0f / 48.0f));
            sum += score[q * N + j];
        }
        ITA_UNROLL (uint i = 0; i < 9; ++i) {
            y[q][i] = 0;
            ITA_UNROLL (int j = 0; j < N; ++j)
                y[q][i] = fma(score[q * N + j] / sum, x[j][i] * scale[j], y[q][i]);
            bad |= ita_bad(y[q][i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return bad;
}
// Everything before the gates of an attention visit that has messages: the four
// messages, the Q blends of the depth stack, and the three gates' inputs.
template <int N, int Q> kernel void inkling_tile_fore(
        constant InkRows &p [[buffer(0)]],
        device const float *a [[buffer(1)]], device const float *b [[buffer(2)]],
        device const float *c [[buffer(3)]], device const float *d [[buffer(4)]],
        device const float *e [[buffer(5)]], device const float *query [[buffer(6)]],
        device const float *first [[buffer(7)]], device const float *second [[buffer(8)]],
        device const float *asks [[buffer(9)]],
        device float *live [[buffer(10)]], device float *messages [[buffer(11)]],
        device float *pair0 [[buffer(12)]], device float *pair1 [[buffer(13)]], device float *pair2 [[buffer(14)]],
        device atomic_uint *status [[buffer(15)]],
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float t[8 * 15];
    float m[4][9], s[Q][9];
    bool bad = false;
    {
        device const float *planes[5] = {first, second, first, first, first};
        float x[2][9], scale[2];
        ita_read<2>(planes, x, scale, row, tid, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bad |= ita_blends<2, 4>(x, scale, asks, m, tid, t);
    }
    {
        device const float *planes[5] = {a, b, c, d, e};
        float x[N][9], scale[N];
        ita_read<N>(planes, x, scale, row, tid, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bad |= ita_blends<N, Q>(x, scale, query, s, tid, t);
    }
    float scale[Q + 3];
    ITA_UNROLL (int j = 0; j < Q + 3; ++j) {
        scale[j] = 0;
        ITA_UNROLL (uint i = 0; i < 9; ++i) {
            const float v = j < Q ? s[min(j, Q - 1)][i] : m[max(j - Q, 0)][i];
            scale[j] += v * v;
        }
    }
    ita_group(scale, t, tid);
    ITA_UNROLL (int j = 0; j < Q + 3; ++j) scale[j] = ita_scale(scale[j]);
    ITA_UNROLL (int j = 0; j < 4; ++j) ITA_UNROLL (uint i = 0; i < 9; ++i)
        messages[(j * p.rows + row) * ITW + i * 256 + tid] = m[j][i];
    ITA_UNROLL (int j = 0; j < Q; ++j) ITA_UNROLL (uint i = 0; i < 9; ++i)
        live[(j * p.rows + row) * ITW + i * 256 + tid] = s[j][i];
    device float *pairs[3] = {pair0, pair1, pair2};
    ITA_UNROLL (int j = 0; j < 3; ++j) ITA_UNROLL (uint i = 0; i < 9; ++i) {
        pairs[j][row * 2 * ITW + i * 256 + tid] = s[min(j, Q - 1)][i] * scale[min(j, Q - 1)];
        pairs[j][(row * 2 + 1) * ITW + i * 256 + tid] = m[j][i] * scale[Q + j];
    }
    if (bad) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}
#define ITA_FORE(N, Q) template [[host_name("inkling_tile_fore_" #N "_" #Q)]] kernel void inkling_tile_fore<N, Q>( \
    constant InkRows &, device const float *, device const float *, device const float *, device const float *,  \
    device const float *, device const float *, device const float *, device const float *, device const float *, \
    device float *, device float *, device float *, device float *, device float *, device atomic_uint *, uint, uint);
ITA_FORE(2, 1) ITA_FORE(3, 1) ITA_FORE(3, 3) ITA_FORE(4, 1) ITA_FORE(4, 3)

// Before the experts of a visit that has messages: the blend of the depth stack
// and the gate's input from it and the visit's fourth message, which
// inkling_tile_fore wrote and tested before the attention of the same visit.
template <int N> kernel void inkling_tile_after(
        constant InkRows &p [[buffer(0)]],
        device const float *a [[buffer(1)]], device const float *b [[buffer(2)]],
        device const float *c [[buffer(3)]], device const float *d [[buffer(4)]],
        device const float *e [[buffer(5)]], device const float *query [[buffer(6)]],
        device const float *message [[buffer(7)]],
        device float *live [[buffer(8)]], device float *pair [[buffer(9)]],
        device atomic_uint *status [[buffer(10)]],
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float t[8 * N];
    device const float *planes[5] = {a, b, c, d, e};
    float x[N][9], scale[N], s[1][9], y[2][9], squares[2] = {0};
    ita_read<N>(planes, x, scale, row, tid, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool bad = ita_blends<N, 1>(x, scale, query, s, tid, t);
    ITA_UNROLL (uint j = 0; j < 2; ++j) ITA_UNROLL (uint i = 0; i < 9; ++i) {
        y[j][i] = j ? message[row * ITW + i * 256 + tid] : s[0][i];
        squares[j] += y[j][i] * y[j][i];
    }
    ita_group(squares, t, tid);
    ITA_UNROLL (uint j = 0; j < 2; ++j) {
        const float by = ita_scale(squares[j]);
        bad |= ita_bad(by) || by <= 0;
        ITA_UNROLL (uint i = 0; i < 9; ++i) pair[(row * 2 + j) * ITW + i * 256 + tid] = y[j][i] * by;
    }
    ITA_UNROLL (uint i = 0; i < 9; ++i) live[row * ITW + i * 256 + tid] = s[0][i];
    if (bad) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}

// Without messages: the Q blends of the depth stack under their learned norms.
template <int N, int Q> kernel void inkling_tile_plain(
        constant InkRows &p [[buffer(0)]],
        device const float *a [[buffer(1)]], device const float *b [[buffer(2)]],
        device const float *c [[buffer(3)]], device const float *d [[buffer(4)]],
        device const float *e [[buffer(5)]], device const float *query [[buffer(6)]],
        device const bfloat *gamma0 [[buffer(7)]], device const bfloat *gamma1 [[buffer(8)]],
        device const bfloat *gamma2 [[buffer(9)]],
        device bfloat *dest0 [[buffer(10)]], device bfloat *dest1 [[buffer(11)]],
        device bfloat *dest2 [[buffer(12)]], device atomic_uint *status [[buffer(13)]],
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float t[8 * N * Q];
    device const float *planes[5] = {a, b, c, d, e};
    device const bfloat *gammas[3] = {gamma0, gamma1, gamma2};
    device bfloat *dests[3] = {dest0, dest1, dest2};
    float x[N][9], scale[N], s[Q][9], squares[Q];
    ita_read<N>(planes, x, scale, row, tid, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool bad = ita_blends<N, Q>(x, scale, query, s, tid, t);
    ITA_UNROLL (int j = 0; j < Q; ++j) {
        squares[j] = 0;
        ITA_UNROLL (uint i = 0; i < 9; ++i) squares[j] += s[j][i] * s[j][i];
    }
    ita_group(squares, t, tid);
    ITA_UNROLL (int j = 0; j < Q; ++j) {
        const float by = ita_scale(squares[j]);
        ITA_UNROLL (uint i = 0; i < 9; ++i) {
            const float y = ita_b((s[j][i] * by) * float(gammas[j][i * 256 + tid]));
            bad |= ita_bad(y);
            dests[j][row * ITW + i * 256 + tid] = bfloat(y);
        }
    }
    if (bad) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}
#define ITA_AFTER(N) template [[host_name("inkling_tile_after_" #N)]] kernel void inkling_tile_after<N>(          \
    constant InkRows &, device const float *, device const float *, device const float *, device const float *,  \
    device const float *, device const float *, device const float *, device float *, device float *,            \
    device atomic_uint *, uint, uint);
#define ITA_PLAIN(N, Q) template [[host_name("inkling_tile_plain_" #N "_" #Q)]] kernel void inkling_tile_plain<N, Q>( \
    constant InkRows &, device const float *, device const float *, device const float *, device const float *,  \
    device const float *, device const float *, device const bfloat *, device const bfloat *,                    \
    device const bfloat *, device bfloat *, device bfloat *, device bfloat *, device atomic_uint *, uint, uint);
ITA_AFTER(3) ITA_AFTER(4)
ITA_PLAIN(2, 1) ITA_PLAIN(3, 1) ITA_PLAIN(4, 1) ITA_PLAIN(5, 1)
ITA_PLAIN(2, 3) ITA_PLAIN(3, 3) ITA_PLAIN(4, 3) ITA_PLAIN(5, 3)
