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

// See "fit" in graph.metal.
static inline float fit(float x, bool cut) {
    uint v = as_type<uint>(x);
    if (!cut || (v & 0x7f800000u) == 0x7f800000u) return x;
    return as_type<float>((v + 0xfffu + (v >> 13 & 1u)) & 0xffffe000u);
}

#define UNROLL _Pragma("clang loop unroll(full)")
// Eight query heads of four rows against 64 keys of one key head at a time,
// 64 dimensions at a time. a: committed rows. b: cut. "list" has a tile's blocks in
// ascending order, after their number: bits 28 and up tell which of its rows
// may see the block.
kernel void q4_attend_tensor(constant Params &p [[buffer(0)]], device const bfloat *q [[buffer(1)]],
                             device const bfloat *keys [[buffer(2)]], device const bfloat *values [[buffer(3)]],
                             device const uint *list [[buffer(4)]], device const float *gate [[buffer(5)]],
                             device float *out [[buffer(6)]], threadgroup bfloat *stage [[threadgroup(0)]],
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
            out[(row + r) * 4096 + head * 256 + d] = fit(v[part] / (1.0f + exp(-z)), p.b);
        }
    }
}
