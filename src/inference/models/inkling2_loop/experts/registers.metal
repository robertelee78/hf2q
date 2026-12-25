// Products of 32 rows, 32 columns and 32 terms on the GPU's tensor units, with
// both factors in the registers of a SIMD group. That lets a lane decode packed
// weights itself; through threadgroup memory the same products take half as
// long again.
//
// The compiler of macOS 27.3 gives wrong values when code with such registers
// branches. So their elements are copied out before any decision.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define IP_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
constant int IT = 32;
typedef matmul2d<matmul2d_descriptor(IT, IT, IT, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> it_product;

// Every lane holds the same part of a 16 by 16 square: four columns from
// `it_column` on, of row `it_row` and of the eighth row after it. The squares
// of a tile follow each other, columns first; those of the weights lie the
// other way round. inkling_tile_places tests this.
inline short it_row(ushort lane) { return ((lane >> 2) & 4) | ((lane >> 1) & 3); }
inline short it_column(ushort lane) { return (((lane >> 2) & 2) | (lane & 1)) * 4; }
// Element of four values: `square` of the 16-column squares, `eight` of the rows.
constexpr short it_place(short square, short eight) {
    return ((eight / 2) * 2 + square) * 8 + (eight % 2) * 4;
}
constexpr short it_weight_place(short square, short eight) { return square * 16 + eight * 4; }

// Elements that a lane does not find where the functions above say.
template <typename X, typename W>
METAL_FUNC uint it_wrong(ushort lane) {
    it_product product;
    auto x = product.get_left_input_cooperative_tensor<X, W, float>();
    auto w = product.get_right_input_cooperative_tensor<X, W, float>();
    auto sum = product.template get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    uint count = x.get_capacity() != IT || w.get_capacity() != IT || sum.get_capacity() != IT;
    for (short eight = 0; eight < 4; ++eight) for (short square = 0; square < 2; ++square) for (short i = 0; i < 4; ++i) {
        const int column = square * 16 + it_column(lane) + i, row = eight * 8 + it_row(lane);
        const auto a = x.get_multidimensional_index(it_place(square, eight) + i);
        const auto b = w.get_multidimensional_index(it_weight_place(square, eight) + i);
        const auto c = sum.get_multidimensional_index(it_place(square, eight) + i);
        count += a[0] != column || a[1] != row || b[0] != column || b[1] != row || c[0] != column || c[1] != row;
    }
    return count;
}
kernel void inkling_tile_places(device atomic_uint *wrong [[buffer(0)]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint count = it_wrong<bfloat, bfloat>(lane) + it_wrong<half, half>(lane) + it_wrong<bfloat, half>(lane);
    atomic_fetch_add_explicit(wrong, count, memory_order_relaxed);
}
