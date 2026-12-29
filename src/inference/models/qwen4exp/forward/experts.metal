#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define UNROLL _Pragma("clang loop unroll(full)")

// The experts of a long window. Gate and up share a kernel with the activation
// after them, so that their results never go to memory. The tiles are those of
// "kernel_mul_mm_id_*_tensor_f32_tall" in mlx-native, with its order of sums and its
// unpacking of the weights, so the bits are the same: 128 routed rows and
// 64 columns. Lanes load their own elements of the
// operands, at the places of the M5 family.

struct Q4K { half d, dmin; uchar scales[12], qs[128]; };
struct Q5K { half d, dmin; uchar scales[12], qh[32], qs[128]; };
struct Q6K { uchar ql[128], qh[64]; char scales[16]; half d; };

// Scale and minimum of 32 weights, in 6 bits each. s: which 32 of the 256.
static inline uchar2 pair(device const uchar *q, short s) {
    return s < 4 ? uchar2(q[s] & 63, q[s + 4] & 63)
                 : uchar2((q[s + 4] & 15) | ((q[s - 4] & 0xc0) >> 2), (q[s + 4] >> 4) | ((q[s] & 0xc0) >> 2));
}

// 16 weights as they are stored, so that memory is read in few large pieces.
struct Raw { uchar4 q[4], high[4]; half d, dmin; uchar scale, least; };

static inline void bring(device const uchar *from, thread uchar4 *to) {
    device const packed_uchar4 *q = reinterpret_cast<device const packed_uchar4 *>(from);
    UNROLL for (short i = 0; i < 4; ++i) to[i] = q[i];
}

// Weights 16 * il and on of a block.
template <typename W>
static inline void fetch(device const W *b, short il, thread Raw &r) {
    bring(b->qs + il / 4 * 32 + il % 2 * 16, r.q);
    if (is_same_v<W, Q5K>) bring(reinterpret_cast<device const Q5K *>(b)->qh + il % 2 * 16, r.high);
    const uchar2 sc = pair(b->scales, il / 2);
    r.d = b->d; r.dmin = b->dmin; r.scale = sc[0]; r.least = sc[1];
}

static inline void fetch(device const Q6K *b, short il, thread Raw &r) {
    bring(b->ql + il / 8 * 64 + (il / 2 & 1) * 32 + il % 2 * 16, r.q);
    bring(b->qh + il / 8 * 32 + il % 2 * 16, r.high);
    r.d = b->d; r.scale = uchar(b->scales[il]);
}

static inline void unpack(thread const Raw &r, short il, device const Q4K *, threadgroup half4 *to) {
    const bool low = (il & 3) < 2;
    const float dl = (low ? float(r.d) : float(r.d) / 16.0f) * r.scale, ml = float(r.dmin) * r.least;
    UNROLL for (short i = 0; i < 4; ++i) {
        half4 v;
        UNROLL for (short t = 0; t < 4; ++t) v[t] = dl * ushort(r.q[i][t] & (low ? 0x0f : 0xf0)) - ml;
        to[i] = v;
    }
}

static inline void unpack(thread const Raw &r, short il, device const Q5K *, threadgroup half4 *to) {
    const bool low = (il & 3) < 2;
    const float dl = (low ? float(r.d) : float(r.d) / 16.0f) * r.scale, ml = float(r.dmin) * r.least;
    const uchar bit = 1 << (il / 2);
    UNROLL for (short i = 0; i < 4; ++i) {
        half4 v;
        UNROLL for (short t = 0; t < 4; ++t)
            v[t] = dl * ((r.q[i][t] & (low ? 0x0f : 0xf0)) + (r.high[i][t] & bit ? (low ? 16.0f : 256.0f) : 0.0f)) - ml;
        to[i] = v;
    }
}

static inline void unpack(thread const Raw &r, short il, device const Q6K *, threadgroup half4 *to) {
    const float sc = char(r.scale), d = r.d * sc, ml = r.d * sc * 32.0f;
    const short sub = il / 2 & 3;
    UNROLL for (short i = 0; i < 4; ++i) {
        half4 v;
        UNROLL for (short t = 0; t < 4; ++t)
            v[t] = d * float((r.q[i][t] >> (sub > 1 ? 4 : 0) & 15) | (r.high[i][t] >> (2 * sub) & 3) << 4) - ml;
        to[i] = v;
    }
}

// Lists the rows of every expert. "tiles": how many there are, then for each
// its expert, where its rows begin in "routes", and their number, at most TILE.
// "routes" has a row and its place among the eight, 8 * row + place. As
// "kernel_mul_mm_id_map0c" in mlx-native. b: room in "tiles". An expert that does
// not exist, or twice in a row, sets the highest bit of the first word.
constant uint EXPERTS = 256, EACH = 8, TILE = 128, MOST_GROUPS = 30;
struct Params { uint rows, a, b, c; };
kernel void q4_lists_tensor(constant Params &p [[buffer(0)]], device const uint *ids [[buffer(1)]],
                            device uint *tiles [[buffer(2)]], device int *routes [[buffer(3)]],
                            ushort tpitg [[thread_position_in_threadgroup]], ushort ntg [[threads_per_threadgroup]],
                            ushort sgitg [[simdgroup_index_in_threadgroup]], ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr uint n_experts = EXPERTS, ne20 = EACH;
    const uint n_tokens = p.rows, G = ntg / 32;
    threadgroup atomic_uint next[EXPERTS], masks[MOST_GROUPS * EXPERTS], invalid;
    threadgroup uint part[2 * MOST_GROUPS];
    for (uint e = tpitg; e < n_experts; e += ntg) {
        atomic_store_explicit(&next[e], 0u, memory_order_relaxed);
    }
    if (tpitg == 0) {
        atomic_store_explicit(&invalid, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Pass 1: validate owned tokens, count rows per expert
    bool bad = false;
    for (uint i0 = 0; i0 < n_tokens; i0 += ntg) {
        const uint t = i0 + tpitg;
        if (t < n_tokens) {
            device const uint * row = ids + t * ne20;
            uint own[ne20];
            for (uint i20 = 0; i20 < ne20; i20++) {
                own[i20] = row[i20];
                bad |= own[i20] >= n_experts;
                for (uint other = 0; other < i20; other++) {
                    bad |= own[i20] == own[other];
                }
            }
            for (uint i20 = 0; i20 < ne20; i20++) {
                if (own[i20] < n_experts) {
                    atomic_fetch_add_explicit(&next[own[i20]], 1u, memory_order_relaxed);
                }
            }
        }
    }
    if (simd_any(bad) && tiisg == 0) {
        atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Scan: slice starts and first tiles, in chunks of ntg experts
    uint carry_entry = 0;
    uint carry_tile  = 0;
    for (uint e0 = 0; e0 < n_experts; e0 += ntg) {
        const uint e = e0 + tpitg;
        const uint count = e < n_experts
            ? atomic_load_explicit(&next[e], memory_order_relaxed) : 0u;
        const uint v_entry = e < n_experts ? count + 1u : 0u;
        const uint v_tile  = (count + TILE - 1u) / TILE;
        const uint p_entry = simd_prefix_exclusive_sum(v_entry);
        const uint p_tile  = simd_prefix_exclusive_sum(v_tile);
        if (tiisg == 31) {
            part[sgitg]     = p_entry + v_entry;
            part[G + sgitg] = p_tile + v_tile;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint s_entry = tiisg < G ? part[tiisg] : 0u;
        const uint s_tile  = tiisg < G ? part[G + tiisg] : 0u;
        const uint before_entry = simd_shuffle(simd_prefix_exclusive_sum(s_entry), sgitg);
        const uint before_tile  = simd_shuffle(simd_prefix_exclusive_sum(s_tile), sgitg);
        if (e < n_experts) {
            atomic_store_explicit(&next[e], carry_entry + before_entry + p_entry,
                                  memory_order_relaxed);
            atomic_store_explicit(&masks[e], count, memory_order_relaxed);
            atomic_store_explicit(&masks[n_experts + e], carry_tile + before_tile + p_tile,
                                  memory_order_relaxed);
        }
        carry_entry += simd_sum(s_entry);
        carry_tile  += simd_sum(s_tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool poison =
        atomic_load_explicit(&invalid, memory_order_relaxed) != 0u || carry_tile > p.b;
    if (tpitg == 0) {
        tiles[0] = poison ? 0x80000000u : carry_tile;
    }
    if (poison) {
        return;
    }
    // Tile descriptors, each expert its own
    for (uint e = tpitg; e < n_experts; e += ntg) {
        const uint count = atomic_load_explicit(&masks[e], memory_order_relaxed);
        const uint first_entry = atomic_load_explicit(&next[e], memory_order_relaxed);
        device uint * desc = tiles + 1
            + 3 * atomic_load_explicit(&masks[n_experts + e], memory_order_relaxed);
        for (uint r = 0; r < count; r += TILE) {
            desc[0] = e;
            desc[1] = first_entry + r;
            desc[2] = min(count - r, TILE);
            desc += 3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tpitg; i < G * n_experts; i += ntg) {
        atomic_store_explicit(&masks[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Pass 2: entries in ascending token order
    threadgroup atomic_uint * own_masks = masks + sgitg * n_experts;
    const uint below = (1u << tiisg) - 1u;
    for (uint i0 = 0; i0 < n_tokens; i0 += ntg) {
        const uint t = i0 + tpitg;
        const bool live = t < n_tokens;
        uint own[ne20];
        uint rank[ne20];
        if (live) {
            device const uint * row = ids + t * ne20;
            for (uint i20 = 0; i20 < ne20; i20++) {
                own[i20] = row[i20];
                if (own[i20] < n_experts) {
                    atomic_fetch_or_explicit(&own_masks[own[i20]], 1u << tiisg, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            for (uint i20 = 0; i20 < ne20; i20++) {
                if (own[i20] < n_experts) {
                    rank[i20] = popcount(
                        atomic_load_explicit(&own_masks[own[i20]], memory_order_relaxed) & below);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Masks -> write offsets: simdgroup sgitg converts experts
        // sgitg, sgitg + G, ...; lane g holds simdgroup g's mask and lane 0
        // owns the expert's write position.
        for (uint e = sgitg; e < n_experts; e += G) {
            threadgroup atomic_uint * cell = masks + tiisg * n_experts + e;
            const uint bits = tiisg < G
                ? popcount(atomic_load_explicit(cell, memory_order_relaxed)) : 0u;
            const uint base = simd_shuffle(
                tiisg == 0 ? atomic_load_explicit(&next[e], memory_order_relaxed) : 0u, 0);
            const uint offset = base + simd_prefix_exclusive_sum(bits);
            if (tiisg < G) {
                atomic_store_explicit(cell, offset, memory_order_relaxed);
            }
            const uint total = simd_sum(bits);
            if (tiisg == 0) {
                atomic_store_explicit(&next[e], base + total, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            for (uint i20 = 0; i20 < ne20; i20++) {
                if (own[i20] < n_experts) {
                    routes[atomic_load_explicit(&own_masks[own[i20]], memory_order_relaxed) + rank[i20]] =
                        t * ne20 + i20;
                }
            }
        }
        if (i0 + ntg < n_tokens) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tpitg; i < G * n_experts; i += ntg) {
                atomic_store_explicit(&masks[i], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

constant constexpr short TALL_COLS = 64, TALL_STEP = 128;
constant constexpr short TALL_PITCH = TALL_STEP + 8;

struct Tiles {
    int  k, n, top_k, tokens;
    ulong row_stride;     // bytes per weight row
    ulong expert_stride;  // bytes per expert
    int  slotted;        // input row per route, not per token
    int  _pad;
};

// PAIR: 32 columns of gate and of up, and their product after the activation as
// F16. Otherwise 64 columns of one matrix. SIDE tiles are done before the next
// columns of the same ones; 0: all.
template <typename W, bool PAIR, typename OUT, int SIDE>
kernel void q4_experts(
        constant Tiles & p [[buffer(0)]],
        device const char * weights [[buffer(1)]],
        device const half4 * input [[buffer(2)]],
        device const uint * schedule [[buffer(3)]],
        device const int * routes [[buffer(4)]],
        device OUT * dst [[buffer(5)]],
        device const char * ups [[buffer(6)]], device atomic_uint * broken [[buffer(7)]],
        uint2  place [[threadgroup_position_in_grid]],
        ushort thread_index [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort group [[simdgroup_index_in_threadgroup]]) {
    constexpr short THREADS = 256, COLS = PAIR ? 32 : TALL_COLS;
    const uint columns = p.n / COLS;
    const uint2 tile = SIDE ? uint2(place.y / columns * SIDE + place.x, place.y % columns) : place;
    if ((schedule[0] & 0x80000000u) != 0u) {
        // Broken lists.
        if (tile.x == 0 && tile.y == 0) {
            const ulong total = ulong(p.tokens) * ulong(p.top_k) * ulong(p.n);
            for (ulong i = thread_index; i < total; i += THREADS) dst[i] = OUT(NAN);
        }
        return;
    }
    if (tile.x >= schedule[0]) return;
    device const uint * own = schedule + 1 + 3 * tile.x;
    const uint expert = own[0];
    device const int * list = routes + own[1];
    const short rows = short(own[2]);
    const int first_col = int(tile.y) * COLS;

    // This thread decodes 32 weights of one row: two fragments of 16.
    const short stage_row = thread_index / 4, piece = (thread_index % 4) * 2;
    device const W * blocks = (device const W *)((stage_row < COLS ? weights : ups)
        + p.expert_stride * ulong(expert)
        + p.row_stride * ulong(first_col + stage_row % COLS));
    threadgroup half stage[TALL_COLS * TALL_PITCH];

    // This SIMD group multiplies the rows from `first_row` on.
    const short first_row = group * 16;
    const bool live = first_row < rows;
    const short column = (((lane >> 2) & 2) | (lane & 1)) * 4;
    const short lane_row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    device const half4 * x[2];
    UNROLL for (short j = 0; j < 2; ++j) {
        const int route = list[min(first_row + lane_row + 8 * j, rows - 1)];
        const int row = p.slotted ? route : route / p.top_k;
        x[j] = input + (ulong(row) * ulong(p.k) + column) / 4;
    }

    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> mm;
    float sums[2][16] = {};

    for (int k = 0; k < p.k; k += TALL_STEP) {
        Raw raw[2];
        UNROLL for (short i = 0; i < 2; ++i) {
            const int at = k / 16 + piece + i;
            fetch(blocks + at / 16, at % 16, raw[i]);
        }
        // Every reader of the last step is done before the stage changes.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short i = 0; i < 2; ++i)
            unpack(raw[i], (k / 16 + piece + i) % 16, blocks,
                   reinterpret_cast<threadgroup half4 *>(stage + stage_row * TALL_PITCH + (piece + i) * 16));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!live) continue;
        UNROLL for (short s = 0; s < TALL_STEP; s += 32) {
            half lhs[2][8];
            UNROLL for (short q = 0; q < 2; ++q)
                UNROLL for (short j = 0; j < 2; ++j) {
                    const half4 v = x[j][(k + s) / 4 + 4 * q];
                    UNROLL for (short t = 0; t < 4; ++t) lhs[q][4 * j + t] = v[t];
                }
            UNROLL for (short half_tile = 0; half_tile < 2; ++half_tile) {
                half rhs[2][16];
                UNROLL for (short q = 0; q < 2; ++q)
                    UNROLL for (short j = 0; j < 4; ++j) {
                        const half4 v = *(threadgroup const half4 *)(stage
                            + (32 * half_tile + lane_row + 8 * j) * TALL_PITCH + s + 16 * q + column);
                        UNROLL for (short t = 0; t < 4; ++t) rhs[q][4 * j + t] = v[t];
                    }
                auto a = mm.template get_left_input_cooperative_tensor<half, half, float>();
                auto b = mm.template get_right_input_cooperative_tensor<half, half, float>();
                auto c = mm.template get_destination_cooperative_tensor<
                    remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
                UNROLL for (short i = 0; i < 16; ++i) c[i] = sums[half_tile][i];
                UNROLL for (short q = 0; q < 2; ++q) {
                    UNROLL for (short i = 0; i < 8; ++i) a[i] = lhs[q][i];
                    UNROLL for (short i = 0; i < 16; ++i) b[i] = rhs[q][i];
                    mm.run(a, b, c);
                }
                UNROLL for (short i = 0; i < 16; ++i) sums[half_tile][i] = c[i];
            }
        }
    }
    if (!live) return;
    UNROLL for (short j = 0; j < 2; ++j) {
        const short row = first_row + 8 * j + lane_row;
        if (row >= rows) continue;
        device OUT * out = dst + ulong(list[row]) * ulong(p.n) + first_col + column;
        UNROLL for (short q = 0; q < COLS / 16; ++q) {
            vec<OUT, 4> to;
            UNROLL for (short t = 0; t < 4; ++t) {
                const short at = 8 * (q % 2) + 4 * j + t;
                float v = sums[q / 2][at];
                if (PAIR) v = v * (1.0f / (1.0f + exp(-v))) * sums[1][at];
                if (is_same_v<OUT, half> && !(abs(v) < 65520.0f))
                    atomic_store_explicit(broken + list[row] / p.top_k, 1u, memory_order_relaxed);
                to[t] = OUT(v);
            }
            *reinterpret_cast<device vec<OUT, 4> *>(out + 16 * q) = to;
        }
    }
}
template [[host_name("q4_gate_up_q4k_tensor")]] kernel decltype(q4_experts<Q4K, true, half, 0>) q4_experts<Q4K, true, half, 0>;
template [[host_name("q4_down_q4k_tensor")]] kernel decltype(q4_experts<Q4K, false, half, 32>) q4_experts<Q4K, false, half, 32>;
template [[host_name("q4_gate_up_q5k_tensor")]] kernel decltype(q4_experts<Q5K, true, half, 0>) q4_experts<Q5K, true, half, 0>;
template [[host_name("q4_down_q5k_tensor")]] kernel decltype(q4_experts<Q5K, false, half, 32>) q4_experts<Q5K, false, half, 32>;
template [[host_name("q4_gate_up_q6k_tensor")]] kernel decltype(q4_experts<Q6K, true, half, 0>) q4_experts<Q6K, true, half, 0>;
template [[host_name("q4_down_q6k_tensor")]] kernel decltype(q4_experts<Q6K, false, half, 32>) q4_experts<Q6K, false, half, 32>;
