#include <metal_stdlib>
using namespace metal;

// Q8_0 products of a few rows. The arithmetic and its order are those of
// mlx-native's one-row kernel (kernel_mul_mv_q8_0_f32_nr2), so each row gets
// the same bits, but up to eight rows share one read of the weights.
struct Q8Block { half scale; int8_t values[32]; };
struct Q8Rows { uint rows, columns, width; };

template <uint N>
inline void q8_rows(device const Q8Block *weights, device const float *x, device float *y,
        constant Q8Rows &p, threadgroup float *parts, const uint column, const uint row,
        const uint lane, const uint sg) {
    const uint blocks = p.width / 32, eighth = lane % 4;
    float sums[N][2];
    for (uint j = 0; j < N; ++j) sums[j][0] = sums[j][1] = 0;
    for (uint at = sg * 8 + lane / 4; at < blocks; at += 32) {
        for (uint c = 0; c < 2; ++c) {
            if (column + c >= p.columns) continue;
            // Four values at a time, and a row's input only where it is used:
            // held for all rows at once, they would not fit the registers.
            device const Q8Block &block = weights[(column + c) * blocks + at];
            device const packed_char4 *v = (device const packed_char4 *)(block.values + eighth * 8);
            const float4 w0 = float4(char4(v[0])), w1 = float4(char4(v[1]));
            const float scale = block.scale;
            for (uint j = 0; j < N; ++j) {
                device const packed_float4 *from =
                    (device const packed_float4 *)(x + (row + j) * p.width + at * 32 + eighth * 8);
                const float4 in0 = from[0], in1 = from[1];
                float sum = 0;
                for (uint i = 0; i < 4; ++i) sum += w0[i] * in0[i];
                for (uint i = 0; i < 4; ++i) sum += w1[i] * in1[i];
                sums[j][c] += sum * scale;
            }
        }
    }
    for (uint j = 0; j < N; ++j) for (uint c = 0; c < 2; ++c) {
        const float sum = simd_sum(sums[j][c]);
        if (lane == 0) parts[(j * 2 + c) * 4 + sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    for (uint j = 0; j < N; ++j) for (uint c = 0; c < 2; ++c) {
        const float sum = simd_sum(lane < 4 ? parts[(j * 2 + c) * 4 + lane] : 0.0f);
        if (lane == 0 && column + c < p.columns) y[(row + j) * p.columns + column + c] = sum;
    }
}

// Groups of 128 threads, for two columns and eight rows each.
kernel void inkling_q8_rows(
        device const Q8Block *weights [[buffer(0)]], device const float *x [[buffer(1)]],
        device float *y [[buffer(2)]], constant Q8Rows &p [[buffer(3)]],
        threadgroup float *parts [[threadgroup(0)]],
        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint column = g.x * 2, row = g.y * 8;
    switch (min(8u, p.rows - row)) {
        case 1: q8_rows<1>(weights, x, y, p, parts, column, row, lane, sg); break;
        case 2: q8_rows<2>(weights, x, y, p, parts, column, row, lane, sg); break;
        case 3: q8_rows<3>(weights, x, y, p, parts, column, row, lane, sg); break;
        case 4: q8_rows<4>(weights, x, y, p, parts, column, row, lane, sg); break;
        case 5: q8_rows<5>(weights, x, y, p, parts, column, row, lane, sg); break;
        case 6: q8_rows<6>(weights, x, y, p, parts, column, row, lane, sg); break;
        case 7: q8_rows<7>(weights, x, y, p, parts, column, row, lane, sg); break;
        default: q8_rows<8>(weights, x, y, p, parts, column, row, lane, sg); break;
    }
}
