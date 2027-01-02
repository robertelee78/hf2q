#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Kernels for the matrix units of newer GPUs. Without them the graph uses
// the ones in graph.metal, or those of mlx-native for a product.
struct Params { uint rows, a, b, c; };

constant uint LIST = 2056;
// Below every score; closed cells are far below that again. The compiler may
// assume that nothing is infinite, and differences of these stay finite.
constant float LOWEST = -FLT_MAX / 4;

// Many rows times a BF16 matrix. The rows stay F32: rounded to BF16 as well,
// they lose so much that a prompt picks other experts than row by row.
// a: width of a row. b: rows of the matrix.
kernel void q4_matmul_tensor(constant Params &p [[buffer(0)]], device const bfloat *w [[buffer(1)]],
                             device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
                             uint2 g [[threadgroup_position_in_grid]]) {
    constexpr int M = 64, N = 128;
    const uint col = g.x * M, row = g.y * N;
    const int m = min(uint(M), p.b - col), n = min(uint(N), p.rows - row);
    typedef dextents<int, 2> Size;
    typedef array<int, 2> Step;
    tensor<device bfloat, Size, tensor_inline> a(const_cast<device bfloat *>(w) + ulong(col) * p.a, Size(p.a, m), Step({1, int(p.a)}));
    tensor<device float, Size, tensor_inline> b(const_cast<device float *>(x) + ulong(row) * p.a, Size(p.a, n), Step({1, int(p.a)}));
    matmul2d<matmul2d_descriptor(N, M, static_cast<int>(dynamic_extent), false, true, true,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> product;
    auto c = product.template get_destination_cooperative_tensor<decltype(b), decltype(a), float>();
    product.run(b, a, c);
    c.store(tensor<device float, Size, tensor_inline>(y + ulong(row) * p.b + col, Size(m, n), Step({1, int(p.b)})));
}

// Many rows stored as F16 times a BF16 or F16 matrix. Same parameters.
template <typename W, int M, int N, typename X = half, bool RELAXED = true>
kernel void q4_half(constant Params &p [[buffer(0)]], device const W *w [[buffer(1)]],
                                device const X *x [[buffer(2)]], device float *y [[buffer(3)]],
                                uint2 g [[threadgroup_position_in_grid]]) {
    const uint col = g.x * M, row = g.y * N;
    const int m = min(uint(M), p.b - col), n = min(uint(N), p.rows - row);
    typedef dextents<int, 2> Size;
    typedef array<int, 2> Step;
    tensor<device W, Size, tensor_inline> a(const_cast<device W *>(w) + ulong(col) * p.a, Size(p.a, m), Step({1, int(p.a)}));
    tensor<device X, Size, tensor_inline> b(const_cast<device X *>(x) + ulong(row) * p.a, Size(p.a, n), Step({1, int(p.a)}));
    matmul2d<matmul2d_descriptor(N, M, static_cast<int>(dynamic_extent), false, true, RELAXED,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> product;
    auto c = product.template get_destination_cooperative_tensor<decltype(b), decltype(a), float>();
    product.run(b, a, c);
    c.store(tensor<device float, Size, tensor_inline>(y + ulong(row) * p.b + col, Size(m, n), Step({1, int(p.b)})));
}
template [[host_name("q4_half_bf16_tensor")]] kernel decltype(q4_half<bfloat, 64, 128>) q4_half<bfloat, 64, 128>;
template [[host_name("q4_half_f16_tensor")]] kernel decltype(q4_half<half, 128, 64>) q4_half<half, 128, 64>;
// For 260 rows of a matrix, the reduced streams: three tiles without much waste.
template [[host_name("q4_half_bf16_260_tensor")]] kernel decltype(q4_half<bfloat, 88, 64>) q4_half<bfloat, 88, 64>;
template [[host_name("q4_half_f16_260_tensor")]] kernel decltype(q4_half<half, 88, 64>) q4_half<half, 88, 64>;
// The router: 257 rows in F32, and so are the rows it reads. "Relaxed" would
// cut both to 16 bits, with a thousand times the error; F16 loses nothing by it.
template [[host_name("q4_router_tensor")]] kernel decltype(q4_half<float, 88, 64, float, false>) q4_half<float, 88, 64, float, false>;

// The same with a Q8_0 matrix, whose blocks of 32 weights are unpacked here,
// STEP of a row at a time. With 256 rows at once the inputs of 8,192 rows are read
// from memory half as often, which an M5 Max needs.
struct BlockQ8 { half scale; char weights[32]; };
kernel void q4_half_q8_tensor(constant Params &p [[buffer(0)]], device const BlockQ8 *w [[buffer(1)]],
                              device const half *x [[buffer(2)]], device float *y [[buffer(3)]],
                              uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int M = 32, N = 256, STEP = 256;
    const uint col = g.x * M, row = g.y * N;
    const int m = min(uint(M), p.b - col), n = min(uint(N), p.rows - row);
    typedef dextents<int, 2> Size;
    typedef array<int, 2> Step;
    typedef tensor<device half, Size, tensor_inline> Rows;
    typedef tensor<threadgroup half, Size, tensor_inline> Tile;
    threadgroup half stage[M * STEP];
    matmul2d<matmul2d_descriptor(N, M, STEP, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> product;
    auto c = product.template get_destination_cooperative_tensor<Rows, Tile, float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;
    Tile b(stage, Size(STEP, M), Step({1, STEP}));
    for (uint k = 0; k < p.a; k += STEP) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < uint(M * STEP / 16); i += 128) {
            const uint r = i / (STEP / 16), at = k + i % (STEP / 16) * 16;
            threadgroup half4 *to = reinterpret_cast<threadgroup half4 *>(stage + i * 16);
            const bool inside = r < uint(m) && at < p.a;
            device const BlockQ8 &block = w[inside ? (col + r) * (p.a / 32) + at / 32 : 0];
            device const packed_char4 *v = reinterpret_cast<device const packed_char4 *>(block.weights + at % 32);
            const half scale = inside ? block.scale : 0.0h;
            _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) to[j] = half4(char4(v[j])) * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Rows a(const_cast<device half *>(x) + ulong(row) * p.a + k, Size(min(uint(STEP), p.a - k), n), Step({1, int(p.a)}));
        product.run(a, b, c);
    }
    c.store(tensor<device float, Size, tensor_inline>(y + ulong(row) * p.b + col, Size(m, n), Step({1, int(p.b)})));
}

// The numbers of a Q8_0 matrix as "q4_half_q8_tensor" unpacks them, for "q4_half_f16_tensor".
kernel void q4_open_q8_tensor(device const BlockQ8 *w [[buffer(1)]], device half4 *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    device const packed_char4 *v = reinterpret_cast<device const packed_char4 *>(w[i].weights);
    for (uint j = 0; j < 8; ++j) out[i * 8 + j] = half4(char4(v[j])) * w[i].scale;
}

// See "fit" and "narrow" in graph.metal.
static inline float fit(float x, bool cut) {
    uint v = as_type<uint>(x);
    if (!cut || (v & 0x7f800000u) == 0x7f800000u) return x;
    return as_type<float>((v + 0xfffu + (v >> 13 & 1u)) & 0xffffe000u);
}

static inline half narrow(float x, device atomic_uint *broken, uint row) {
    if (!(abs(x) < 65520.0f)) atomic_store_explicit(broken + row, 1u, memory_order_relaxed);
    return half(x);
}

#define UNROLL _Pragma("clang loop unroll(full)")
// Sixteen weights of a row, from place "at" of the matrix.
static inline void unpack(device const bfloat *w, ulong at, threadgroup bfloat *to) {
    device const vec<bfloat, 4> *v = reinterpret_cast<device const vec<bfloat, 4> *>(w + at);
    UNROLL for (uint j = 0; j < 4; ++j) reinterpret_cast<threadgroup vec<bfloat, 4> *>(to)[j] = v[j];
}

static inline void unpack(device const BlockQ8 *w, ulong at, threadgroup half *to) {
    device const BlockQ8 &block = w[at / 32];
    device const packed_char4 *v = reinterpret_cast<device const packed_char4 *>(block.weights + at % 32);
    UNROLL for (uint j = 0; j < 4; ++j) reinterpret_cast<threadgroup half4 *>(to)[j] = half4(char4(v[j])) * block.scale;
}

// The product with the "up" matrix and the sum of the four streams (q4_mix)
// in one kernel, so that the 8192 values of a row never go to memory. "low"
// and "norm" are F16. A tile's weights are copied first, as T: read in place,
// BF16 ones took 1.6 times as long. a: cut.
template <typename W, typename T>
kernel void q4_lift(constant Params &p [[buffer(0)]], device const W *w [[buffer(1)]],
                    device const half *low [[buffer(2)]], device const half *norm [[buffer(3)]],
                    device float *out [[buffer(4)]], device half *halves [[buffer(5)]],
                    device atomic_uint *broken [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    constexpr int M = 32, N = 128, WIDTH = 256;
    const uint col = g.x * M, row = g.y * N;
    const int n = min(uint(N), p.rows - row);
    typedef dextents<int, 2> Size;
    typedef array<int, 2> Step;
    typedef tensor<device half, Size, tensor_inline> Rows;
    typedef tensor<threadgroup T, Size, tensor_inline> Tile;
    threadgroup T stage[M * WIDTH];
    matmul2d<matmul2d_descriptor(N, M, WIDTH, false, true, true, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> product;
    Rows x(const_cast<device half *>(low) + ulong(row) * WIDTH, Size(WIDTH, n), Step({1, WIDTH}));
    Tile y(stage, Size(WIDTH, M), Step({1, WIDTH}));
    auto sum = product.template get_destination_cooperative_tensor<Rows, Tile, float>();
    const ushort cells = sum.get_capacity();
    UNROLL for (ushort i = 0; i < cells; ++i) sum[i] = 0.0f;
    for (uint s = 0; s < 4; ++s) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < uint(M * WIDTH / 16); i += 128) {
            const uint r = i / (WIDTH / 16), at = i % (WIDTH / 16) * 16;
            unpack(w, ulong(s * 2048 + col + r) * WIDTH + at, stage + i * 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto up = product.template get_destination_cooperative_tensor<Rows, Tile, float>();
        product.run(x, y, up);
        auto v = product.template get_destination_cooperative_tensor<Rows, Tile, half>();
        v.load(Rows(const_cast<device half *>(norm) + ulong(s * p.rows + row) * 2048 + col, Size(M, n), Step({1, 2048})));
        // Four times -0 stays -0 with BF16 weights, as in q4_mix, and becomes +0
        // with Q8_0 ones: 0 + (-0) is +0. Fast math fixes neither by itself.
        UNROLL for (ushort i = 0; i < cells; ++i) {
            const float part = 1.0f / (1.0f + exp(-up[i])) * float(v[i]);
            sum[i] = s == 0 && is_same_v<T, bfloat> ? part : sum[i] + part;
        }
    }
    auto rounded = product.template get_destination_cooperative_tensor<Rows, Tile, half>();
    UNROLL for (ushort i = 0; i < cells; ++i) {
        sum[i] = fit(sum[i] * 0.25f, p.a);
        const uint r = sum.get_multidimensional_index(i)[1];
        rounded[i] = r < uint(n) ? narrow(sum[i], broken, row + r) : 0.0h;
    }
    sum.store(tensor<device float, Size, tensor_inline>(out + ulong(row) * 2048 + col, Size(M, n), Step({1, 2048})));
    rounded.store(Rows(halves + ulong(row) * 2048 + col, Size(M, n), Step({1, 2048})));
}
template [[host_name("q4_lift_tensor")]] kernel decltype(q4_lift<bfloat, bfloat>) q4_lift<bfloat, bfloat>;
template [[host_name("q4_lift_q8_tensor")]] kernel decltype(q4_lift<BlockQ8, half>) q4_lift<BlockQ8, half>;

// Index scores of many rows, from rows and blocks in F16. They are not exact, and
// "q4_pick" knows how far off they can be. a: committed rows. b: width of the score sheet.
kernel void q4_score_tensor(constant Params &p [[buffer(0)]], device half *q [[buffer(1)]], device half *k [[buffer(2)]],
                            device float *scores [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]]) {
    constexpr int M = 64, N = 32;
    const uint block = g.x * M, row = g.y * N;
    const int m = min(uint(M), p.b - block), n = min(uint(N), p.rows - row);
    // No row of this tile comes after any of its blocks.
    if (block >= (p.a + row + n) / 4) return;
    typedef dextents<int, 2> Size;
    typedef array<int, 2> Step;
    typedef tensor<device half, Size, tensor_inline> Half;
    matmul2d<matmul2d_descriptor(N, M, 128, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> product;
    Half y(k + ulong(block) * 128, Size(128, m), Step({1, 128}));
    auto sum = product.template get_destination_cooperative_tensor<Half, Half, float>();
    const ushort cells = sum.get_capacity();
    UNROLL for (ushort i = 0; i < cells; ++i) sum[i] = 0.0f;
    UNROLL for (int h = 0; h < 4; ++h) {
        Half x(q + ulong(row) * 512 + h * 128, Size(128, n), Step({1, 512}));
        auto a = product.template get_destination_cooperative_tensor<Half, Half, float>();
        product.run(x, y, a);
        UNROLL for (ushort i = 0; i < cells; ++i) sum[i] += max(a[i], 0.0f);
    }
    sum.store(tensor<device float, Size, tensor_inline>(scores + ulong(row) * p.b + block, Size(m, n), Step({1, int(p.b)})));
}

// Eight query heads of four rows against the keys of one key head, C at a time.
// First each SIMD group multiplies the queries with its own keys, then it takes the
// softmax of four queries, then it adds up its own 32 dimensions of the values. So
// the groups wait for each other three times for C keys. Lanes load their own elements
// of the operands: four columns each of rows that are eight apart, as on the M5 family.
// a: committed rows. b: cut, 2 for F16. "list" has a tile's blocks in
// ascending order, after their number: bits 28 and up tell which of its rows
// may see the block.
kernel void q4_attend_tensor(constant Params &p [[buffer(0)]], device const bfloat *q [[buffer(1)]],
                             device const bfloat *keys [[buffer(2)]], device const bfloat *values [[buffer(3)]],
                             device const uint *list [[buffer(4)]], device const float *gate [[buffer(5)]],
                             device float *out [[buffer(6)]], threadgroup float4 *scores [[threadgroup(0)]],
                             device atomic_uint *broken [[buffer(7)]],
                             uint2 g [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr ushort Q = 32, SGS = 8, C = 96, OWN = 16, D = 256;
    typedef vec<bfloat, 4> bfloat4;
    // A score's place holds its part afterwards.
    threadgroup half4 *parts = reinterpret_cast<threadgroup half4 *>(scores);
    threadgroup bfloat4 *asked = reinterpret_cast<threadgroup bfloat4 *>(scores + C * Q / 4);
    threadgroup float *scale = reinterpret_cast<threadgroup float *>(asked + Q * D / 4);
    threadgroup atomic_uint *moved = reinterpret_cast<threadgroup atomic_uint *>(scale + Q);
    const uint row = g.y * 4, last = p.a + p.rows - 1;
    device const uint *blocks = list + g.y * LIST + 1;
    const uint count = blocks[-1];
    device const bfloat4 *mine = reinterpret_cast<device const bfloat4 *>(q + ulong(g.x * p.rows + row) * 2048);
    device const bfloat4 *from[2] = {reinterpret_cast<device const bfloat4 *>(keys + g.x * D), reinterpret_cast<device const bfloat4 *>(values + g.x * D)};
    matmul2d<matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> dot_keys;
    matmul2d<matmul2d_descriptor(16, 32, 16, true, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> add_values;
    // Of 16 columns this lane has the four of "part", and of 8 rows "line".
    const auto cell = dot_keys.template get_left_input_cooperative_tensor<bfloat, bfloat, float>().get_multidimensional_index(ushort(0));
    const ushort part = cell[0] / 4, line = cell[1];
    float sums[2][16] = {};
    float4 top = LOWEST, sum = 0;
    if (sg == 0 && lane == 0) atomic_store_explicit(moved, 0, memory_order_relaxed);
    UNROLL for (ushort i = 0; i < Q * D / 4 / 256; ++i) {
        const ushort to = i * 256 + sg * 32 + lane;
        // The last tile can have fewer than four rows.
        asked[to] = row + to / (8 * D / 4) < p.rows ? mine[to] : bfloat4(0.0bf);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The place of a key of this step among all keys.
    auto place = [&](uint at, ushort key) {
        const uint entry = at + key / 4;
        return ulong(entry < count ? min((blocks[entry] & 0xfffffffu) * 4 + key % 4, last) : 0) * 128;
    };

    for (uint at = 0; at < count; at += C / 4) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort own = sg * OWN; own < min(ushort((sg + 1) * OWN), C); own += 16) {
            if (at + own / 4 >= count) break;
            device const bfloat4 *x[2] = {from[0] + place(at, own + line) + part, from[0] + place(at, own + line + 8) + part};
            auto a = dot_keys.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto b = dot_keys.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
            auto c = dot_keys.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
            UNROLL for (ushort i = 0; i < 16; ++i) c[i] = 0.0f;
            UNROLL for (ushort k = 0; k < D / 4; k += 4) {
                UNROLL for (ushort j = 0; j < 2; ++j) { const bfloat4 v = x[j][k]; UNROLL for (ushort t = 0; t < 4; ++t) a[4 * j + t] = v[t]; }
                UNROLL for (ushort j = 0; j < 4; ++j) { const bfloat4 v = asked[(line + 8 * j) * (D / 4) + k + part]; UNROLL for (ushort t = 0; t < 4; ++t) b[4 * j + t] = v[t]; }
                dot_keys.run(a, b, c);
            }
            UNROLL for (ushort h = 0; h < 2; ++h) UNROLL for (ushort j = 0; j < 2; ++j)
                scores[(own + line + 8 * j) * (Q / 4) + part + 4 * h] = float4(c[8 * h + 4 * j], c[8 * h + 4 * j + 1], c[8 * h + 4 * j + 2], c[8 * h + 4 * j + 3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 s[C / 32], peak = 2 * LOWEST;
        UNROLL for (ushort j = 0; j < C / 32; ++j) {
            const uint key = j * 32 + lane, entry = at + key / 4, seen = entry < count ? blocks[entry] : 0;
            const bool open = (seen >> (28 + sg / 2) & 1) && (seen & 0xfffffffu) * 4 + key % 4 <= p.a + row + sg / 2;
            s[j] = open ? scores[key * (Q / 4) + sg] * 0.0625f : 2 * LOWEST;
            peak = max(peak, s[j]);
        }
        peak = simd_max(peak);
        // Sums move to a new maximum only when it is much larger.
        const bool4 rise = peak > top + 8.0f;
        const float4 fade = select(float4(1.0f), exp(top - peak), rise);
        top = select(top, peak, rise);
        if (lane == 0) { if (any(rise)) atomic_store_explicit(moved, at + 1, memory_order_relaxed); UNROLL for (ushort i = 0; i < 4; ++i) scale[sg * 4 + i] = fade[i]; }
        float4 add = 0;
        UNROLL for (ushort j = 0; j < C / 32; ++j) {
            const half4 e = half4(exp(s[j] - top));
            parts[((j * 32 + lane) * (Q / 4) + sg) * 2] = e;
            add += float4(e);
        }
        sum = sum * fade + simd_sum(add);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(moved, memory_order_relaxed) == at + 1)
            UNROLL for (ushort h = 0; h < 2; ++h) UNROLL for (ushort j = 0; j < 2; ++j) {
                const float f = scale[16 * h + line + 8 * j];
                UNROLL for (ushort t = 0; t < 4; ++t) { sums[h][4 * j + t] *= f; sums[h][8 + 4 * j + t] *= f; }
            }
        auto a = add_values.template get_left_input_cooperative_tensor<half, bfloat, float>();
        auto b = add_values.template get_right_input_cooperative_tensor<half, bfloat, float>();
        auto c0 = add_values.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
        auto c1 = c0;
        UNROLL for (ushort i = 0; i < 16; ++i) { c0[i] = sums[0][i]; c1[i] = sums[1][i]; }
        for (ushort k = 0; k < C && at + k / 4 < count; k += 16) {
            UNROLL for (ushort j = 0; j < 2; ++j) {
                device const bfloat4 *v = from[1] + place(at, k + line + 8 * j) + sg * 8 + part;
                const bfloat4 v0 = v[0], v1 = v[4];
                UNROLL for (ushort t = 0; t < 4; ++t) { b[4 * j + t] = v0[t]; b[8 + 4 * j + t] = v1[t]; }
            }
            UNROLL for (ushort h = 0; h < 2; ++h) {
                UNROLL for (ushort j = 0; j < 2; ++j) { const half4 e = parts[((k + line + 8 * j) * (Q / 4) + 4 * h + part) * 2]; UNROLL for (ushort t = 0; t < 4; ++t) a[4 * j + t] = e[t]; }
                if (h == 0) add_values.run(a, b, c0); else add_values.run(a, b, c1);
            }
        }
        UNROLL for (ushort i = 0; i < 16; ++i) { sums[0][i] = c0[i]; sums[1][i] = c1[i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) UNROLL for (ushort i = 0; i < 4; ++i) scale[sg * 4 + i] = 1.0f / sum[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL for (ushort h = 0; h < 2; ++h) UNROLL for (ushort j = 0; j < 2; ++j) {
        const uint query = 16 * h + line + 8 * j, r = query / 8, head = g.x * 8 + query % 8;
        if (row + r >= p.rows) continue;
        UNROLL for (ushort w = 0; w < 2; ++w) UNROLL for (ushort t = 0; t < 4; ++t) {
            const uint d = sg * 32 + 16 * w + 4 * part + t;
            const float z = gate[(row + r) * 9216 + head * 512 + 256 + d];
            const float y = fit(sums[h][8 * w + 4 * j + t] * scale[query] / (1.0f + exp(-z)), p.b);
            const uint to = (row + r) * 4096 + head * 256 + d;
            if (p.b & 2) reinterpret_cast<device half *>(out)[to] = narrow(y, broken, row + r);
            else out[to] = y;
        }
    }
}
