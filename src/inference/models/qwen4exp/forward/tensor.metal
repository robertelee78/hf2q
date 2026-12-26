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

// Many rows stored as F16 times a BF16 matrix. Same parameters.
kernel void q4_half_bf16_tensor(constant Params &p [[buffer(0)]], device const bfloat *w [[buffer(1)]],
                                device const half *x [[buffer(2)]], device float *y [[buffer(3)]],
                                uint2 g [[threadgroup_position_in_grid]]) {
    constexpr int M = 64, N = 128;
    const uint col = g.x * M, row = g.y * N;
    const int m = min(uint(M), p.b - col), n = min(uint(N), p.rows - row);
    typedef dextents<int, 2> Size;
    typedef array<int, 2> Step;
    tensor<device bfloat, Size, tensor_inline> a(const_cast<device bfloat *>(w) + ulong(col) * p.a, Size(p.a, m), Step({1, int(p.a)}));
    tensor<device half, Size, tensor_inline> b(const_cast<device half *>(x) + ulong(row) * p.a, Size(p.a, n), Step({1, int(p.a)}));
    matmul2d<matmul2d_descriptor(N, M, static_cast<int>(dynamic_extent), false, true, true,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> product;
    auto c = product.template get_destination_cooperative_tensor<decltype(b), decltype(a), float>();
    product.run(b, a, c);
    c.store(tensor<device float, Size, tensor_inline>(y + ulong(row) * p.b + col, Size(m, n), Step({1, int(p.b)})));
}

// The same with a Q8_0 matrix, whose blocks of 32 weights are unpacked here,
// STEP of a row at a time.
struct BlockQ8 { half scale; char weights[32]; };
kernel void q4_half_q8_tensor(constant Params &p [[buffer(0)]], device const BlockQ8 *w [[buffer(1)]],
                              device const half *x [[buffer(2)]], device float *y [[buffer(3)]],
                              uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int M = 32, N = 128, STEP = 256;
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
// The product with the "up" matrix and the sum of the four streams (q4_mix)
// in one kernel, so that the 8192 values of a row never go to memory. "low"
// and "norm" are F16. a: cut.
kernel void q4_lift_tensor(constant Params &p [[buffer(0)]], device const bfloat *w [[buffer(1)]],
                           device const half *low [[buffer(2)]], device const half *norm [[buffer(3)]],
                           device float *out [[buffer(4)]], device half *halves [[buffer(5)]],
                           device atomic_uint *broken [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]]) {
    constexpr int M = 64, N = 128;
    const uint col = g.x * M, row = g.y * N;
    const int n = min(uint(N), p.rows - row);
    typedef dextents<int, 2> Size;
    typedef array<int, 2> Step;
    typedef tensor<device half, Size, tensor_inline> Rows;
    typedef tensor<device bfloat, Size, tensor_inline> Columns;
    matmul2d<matmul2d_descriptor(N, M, 256, false, true, true, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> product;
    Rows x(const_cast<device half *>(low) + ulong(row) * 256, Size(256, n), Step({1, 256}));
    auto sum = product.template get_destination_cooperative_tensor<Rows, Columns, float>();
    const ushort cells = sum.get_capacity();
    UNROLL for (ushort i = 0; i < cells; ++i) sum[i] = 0.0f;
    UNROLL for (uint s = 0; s < 4; ++s) {
        Columns y(const_cast<device bfloat *>(w) + ulong(s * 2048 + col) * 256, Size(256, M), Step({1, 256}));
        auto up = product.template get_destination_cooperative_tensor<Rows, Columns, float>();
        product.run(x, y, up);
        auto v = product.template get_destination_cooperative_tensor<Rows, Columns, half>();
        v.load(Rows(const_cast<device half *>(norm) + ulong(s * p.rows + row) * 2048 + col, Size(M, n), Step({1, 2048})));
        UNROLL for (ushort i = 0; i < cells; ++i) sum[i] += 1.0f / (1.0f + exp(-up[i])) * float(v[i]);
    }
    auto rounded = product.template get_destination_cooperative_tensor<Rows, Columns, half>();
    UNROLL for (ushort i = 0; i < cells; ++i) {
        sum[i] = fit(sum[i] * 0.25f, p.a);
        // Cells below the last row hold nothing.
        const uint r = sum.get_multidimensional_index(i)[1];
        rounded[i] = r < uint(n) ? narrow(sum[i], broken, row + r) : 0.0h;
    }
    sum.store(tensor<device float, Size, tensor_inline>(out + ulong(row) * 2048 + col, Size(M, n), Step({1, 2048})));
    rounded.store(Rows(halves + ulong(row) * 2048 + col, Size(M, n), Step({1, 2048})));
}

// q4_lift_tensor for a Q8_0 "up" matrix, which is unpacked here a tile at a time.
kernel void q4_lift_q8_tensor(constant Params &p [[buffer(0)]], device const BlockQ8 *w [[buffer(1)]],
                              device const half *low [[buffer(2)]], device const half *norm [[buffer(3)]],
                              device float *out [[buffer(4)]], device half *halves [[buffer(5)]],
                              device atomic_uint *broken [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int M = 32, N = 128, WIDTH = 256;
    const uint col = g.x * M, row = g.y * N;
    const int n = min(uint(N), p.rows - row);
    typedef dextents<int, 2> Size;
    typedef array<int, 2> Step;
    typedef tensor<device half, Size, tensor_inline> Rows;
    typedef tensor<threadgroup half, Size, tensor_inline> Tile;
    threadgroup half stage[M * WIDTH];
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
            threadgroup half4 *to = reinterpret_cast<threadgroup half4 *>(stage + i * 16);
            device const BlockQ8 &block = w[(s * 2048 + col + r) * (WIDTH / 32) + at / 32];
            device const packed_char4 *v = reinterpret_cast<device const packed_char4 *>(block.weights + at % 32);
            UNROLL for (uint j = 0; j < 4; ++j) to[j] = half4(char4(v[j])) * block.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto up = product.template get_destination_cooperative_tensor<Rows, Tile, float>();
        product.run(x, y, up);
        auto v = product.template get_destination_cooperative_tensor<Rows, Tile, half>();
        v.load(Rows(const_cast<device half *>(norm) + ulong(s * p.rows + row) * 2048 + col, Size(M, n), Step({1, 2048})));
        UNROLL for (ushort i = 0; i < cells; ++i) sum[i] += 1.0f / (1.0f + exp(-up[i])) * float(v[i]);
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

// Index scores of many rows, from what q4_cut_query and q4_cut_pools wrote:
// "qc" and "kc" are multiples of 1/128, so that their products are exact in F32,
// and so are sums of them up to 1024. The other products are small, and so are
// their errors.
// a: committed rows. b: width of the score sheet.
kernel void q4_score_tensor(constant Params &p [[buffer(0)]], device half *qc [[buffer(1)]], device half *q1 [[buffer(2)]],
                            device half *q2 [[buffer(3)]], device half *k [[buffer(4)]], device half *kc [[buffer(5)]],
                            device half *kr [[buffer(6)]], device float *scores [[buffer(7)]],
                            uint2 g [[threadgroup_position_in_grid]]) {
    constexpr int M = 64, N = 64;
    const uint block = g.x * M, row = g.y * N;
    const int m = min(uint(M), p.b - block), n = min(uint(N), p.rows - row);
    typedef dextents<int, 2> Size;
    typedef array<int, 2> Step;
    typedef tensor<device half, Size, tensor_inline> Half;
    matmul2d<matmul2d_descriptor(N, M, 128, false, true, false, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> product;
    const ulong key = ulong(block) * 128;
    Half y0(kc + key, Size(128, m), Step({1, 128})), y1(kr + key, Size(128, m), Step({1, 128})),
         y2(k + key, Size(128, m), Step({1, 128}));
    auto left = product.template get_destination_cooperative_tensor<Half, Half, float>();
    const ushort cells = left.get_capacity();
    auto right = left;
    UNROLL for (ushort i = 0; i < cells; ++i) left[i] = right[i] = 0.0f;
    UNROLL for (int h = 0; h < 4; ++h) {
        const ulong at = ulong(row) * 512 + h * 128;
        Half x0(qc + at, Size(128, n), Step({1, 512})), x1(q1 + at, Size(128, n), Step({1, 512})),
             x2(q2 + at, Size(128, n), Step({1, 512}));
        auto a = product.template get_destination_cooperative_tensor<Half, Half, float>();
        auto b = a, c = a, d = a;
        product.run(x0, y0, a);
        product.run(x0, y1, b);
        product.run(x1, y2, c);
        product.run(x2, y2, d);
        UNROLL for (ushort i = 0; i < cells; ++i) {
            const float v = max(fma(b[i] + fma(d[i], 1.0f / 2048.0f, c[i]), 1.0f / 256.0f, a[i]), 0.0f);
            if (h > 1) right[i] += v; else left[i] += v;
        }
    }
    UNROLL for (ushort i = 0; i < cells; ++i) left[i] += right[i];
    left.store(tensor<device float, Size, tensor_inline>(scores + ulong(row) * p.b + block, Size(m, n), Step({1, int(p.b)})));
}

// Eight query heads of four rows against 64 keys of one key head at a time,
// 64 dimensions at a time. a: committed rows. b: cut, 2 for F16. "list" has a tile's blocks in
// ascending order, after their number: bits 28 and up tell which of its rows
// may see the block.
kernel void q4_attend_tensor(constant Params &p [[buffer(0)]], device const bfloat *q [[buffer(1)]],
                             device const bfloat *keys [[buffer(2)]], device const bfloat *values [[buffer(3)]],
                             device const uint *list [[buffer(4)]], device const float *gate [[buffer(5)]],
                             device float *out [[buffer(6)]], threadgroup bfloat *stage [[threadgroup(0)]],
                             device atomic_uint *broken [[buffer(7)]],
                             uint2 g [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr ushort Q = 32, C = 64, W = 64, SGS = 8, OWN = Q / SGS;
    threadgroup float *scores = reinterpret_cast<threadgroup float *>(stage + 2 * C * W);
    threadgroup half *parts = reinterpret_cast<threadgroup half *>(scores + Q * C);
    threadgroup float *scale = reinterpret_cast<threadgroup float *>(parts + Q * C);
    threadgroup uint *moved = reinterpret_cast<threadgroup uint *>(scale + Q);
    const ushort tid = sg * 32 + lane;
    const uint row = g.y * 4, last = p.a + p.rows - 1;
    device const uint *blocks = list + g.y * LIST + 1;
    const uint count = blocks[-1];
    device bfloat *mine = const_cast<device bfloat *>(q) + ulong(g.x * p.rows + row) * 2048;

    typedef tensor<device bfloat, dextents<int, 2>, tensor_inline> Rows;
    typedef tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> Tile;
    typedef tensor<threadgroup half, dextents<int, 2>, tensor_inline> Parts;
    matmul2d<matmul2d_descriptor(Q, C, W, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<SGS>> dot_keys;
    matmul2d<matmul2d_descriptor(Q, W, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<SGS>> add_values;
    auto o0 = add_values.template get_destination_cooperative_tensor<Parts, Tile, float>();
    auto o1 = o0, o2 = o0, o3 = o0;
    const ushort cells = o0.get_capacity();
    for (ushort i = 0; i < cells; ++i) o0[i] = o1[i] = o2[i] = o3[i] = 0.0f;
    float top[OWN], sum[OWN];
    for (ushort i = 0; i < OWN; ++i) { top[i] = LOWEST; sum[i] = 0; }
    if (tid == 0) moved[0] = 0;

    for (uint at = 0; at < count; at += C / 4) {
        const uint entry = at + tid / 16;
        const uint col = entry < count ? min((blocks[entry] & 0xfffffffu) * 4 + tid / 4 % 4, last) : 0;
        const ulong src = (ulong(col) * 2 + g.x) * 256 + tid % 4 * 16;
        // One half of "stage" is read by a product while the other is filled.
        auto fill = [&](device const bfloat *from, ushort part) {
            threadgroup bfloat *to = stage + (part & 1) * C * W + tid * 16;
            device const vec<bfloat, 4> *x = reinterpret_cast<device const vec<bfloat, 4> *>(from + src + part * W);
            UNROLL for (ushort i = 0; i < 4; ++i) reinterpret_cast<threadgroup vec<bfloat, 4> *>(to)[i] = x[i];
        };
        auto sheet = dot_keys.template get_destination_cooperative_tensor<Rows, Tile, float>();
        UNROLL for (ushort i = 0; i < sheet.get_capacity(); ++i) sheet[i] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fill(keys, 0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (ushort part = 0; part < 4; ++part) {
            Rows x(mine + part * W, dextents<int, 2>(W, Q), array<int, 2>({1, 256}));
            Tile y(stage + (part & 1) * C * W, dextents<int, 2>(W, C));
            dot_keys.run(x, y, sheet);
            if (part < 3) {
                fill(keys, part + 1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        sheet.store(tensor<threadgroup float, dextents<int, 2>, tensor_inline>(scores, dextents<int, 2>(C, Q)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fill(values, 0);

        uint seen[2], cols[2];
        UNROLL for (ushort j = 0; j < 2; ++j) {
            const uint e = at + (j * 32 + lane) / 4;
            seen[j] = e < count ? blocks[e] : 0;
            cols[j] = (seen[j] & 0xfffffffu) * 4 + lane % 4;
        }
        UNROLL for (ushort i = 0; i < OWN; ++i) {
            const ushort at_row = i * SGS + sg, r = at_row / 8;
            float2 s;
            UNROLL for (ushort j = 0; j < 2; ++j) {
                const bool open = (seen[j] >> (28 + r) & 1) && cols[j] <= p.a + row + r;
                s[j] = open ? scores[at_row * C + j * 32 + lane] * 0.0625f : 2 * LOWEST;
            }
            const float peak = simd_max(max(s.x, s.y));
            float fade = 1.0f;
            // Sums move to a new maximum only when it is much larger.
            if (peak > top[i] + 8.0f) {
                fade = exp(top[i] - peak);
                top[i] = peak;
                if (lane == 0) moved[0] = at + 1;
            }
            const half2 e = half2(exp(s - top[i]));
            parts[at_row * C + lane] = e.x;
            parts[at_row * C + 32 + lane] = e.y;
            sum[i] = sum[i] * fade + simd_sum(float(e.x) + float(e.y));
            if (lane == 0) scale[at_row] = fade;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (moved[0] == at + 1)
            for (ushort i = 0; i < cells; ++i) {
                const float fade = scale[o0.get_multidimensional_index(i)[1]];
                o0[i] *= fade; o1[i] *= fade; o2[i] *= fade; o3[i] *= fade;
            }
        Parts x(parts, dextents<int, 2>(C, Q));
        UNROLL for (ushort part = 0; part < 4; ++part) {
            Tile y(stage + (part & 1) * C * W, dextents<int, 2>(W, C));
            if (part == 0) add_values.run(x, y, o0);
            else if (part == 1) add_values.run(x, y, o1);
            else if (part == 2) add_values.run(x, y, o2);
            else add_values.run(x, y, o3);
            if (part < 3) {
                fill(values, part + 1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) for (ushort i = 0; i < OWN; ++i) scale[i * SGS + sg] = 1.0f / sum[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < cells; ++i) {
        const auto cell = o0.get_multidimensional_index(i);
        const uint r = cell[1] / 8, head = g.x * 8 + cell[1] % 8;
        if (!o0.is_valid_element(i) || row + r >= p.rows) continue;
        const float4 v = float4(o0[i], o1[i], o2[i], o3[i]) * scale[cell[1]];
        UNROLL for (ushort part = 0; part < 4; ++part) {
            const uint d = part * W + cell[0];
            const float z = gate[(row + r) * 9216 + head * 512 + 256 + d];
            const float y = fit(v[part] / (1.0f + exp(-z)), p.b);
            const uint at = (row + r) * 4096 + head * 256 + d;
            if (p.b & 2) reinterpret_cast<device half *>(out)[at] = narrow(y, broken, row + r);
            else out[at] = y;
        }
    }
}
