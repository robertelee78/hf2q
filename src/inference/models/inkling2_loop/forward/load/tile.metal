// Q8_0 projections of a prompt tile. Follows registers.metal.
struct TileRows { uint rows, columns, width; };
struct TileBlock { packed_uchar2 scale; packed_char4 values[8]; };

// [rows,width] by [columns,width] to F32 or BF16 [rows,columns]. The input keeps its
// BF16 values, a weight is rounded to half. Four SIMD groups make 32 rows of
// 128 columns. A value that is not finite as BF16 sets bit zero of `status`.
template <typename T, typename O> kernel void inkling_tile_q8(constant TileRows &p [[buffer(0)]],
        device const T *input [[buffer(1)]], device const TileBlock *weights [[buffer(2)]],
        device O *out [[buffer(3)]], device atomic_uint *status [[buffer(4)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int first = g.y * IT, unit = (int(g.x) * 4 + sg) * IT;
    const int rows = p.rows, columns = p.columns, blocks = p.width / 32;
    if (first >= rows || unit >= columns) return;
    it_product product;
    auto x = product.get_left_input_cooperative_tensor<bfloat, half, float>();
    auto w = product.get_right_input_cooperative_tensor<bfloat, half, float>();
    auto sum = product.template get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    IP_UNROLL (int i = 0; i < IT; ++i) sum[i] = 0;
    // Rows and columns past the end repeat the last one and are not stored.
    device const T *xs[4];
    device const TileBlock *ws[4];
    IP_UNROLL (int r = 0; r < 4; ++r) {
        xs[r] = input + min(first + r * 8 + it_row(lane), rows - 1) * p.width + it_column(lane);
        ws[r] = weights + min(unit + r * 8 + it_row(lane), columns - 1) * blocks;
    }
    for (int at = 0; at < blocks; ++at) {
        IP_UNROLL (short r = 0; r < 4; ++r) {
            device const TileBlock *block = ws[r] + at;
            const float scale = float(as_type<half>(uchar2(block->scale)));
            IP_UNROLL (short square = 0; square < 2; ++square) {
                const vec<T, 4> value = *(device const vec<T, 4> *)(xs[r] + at * IT + square * 16);
                const float4 weight = float4(char4(block->values[square * 4 + it_column(lane) / 4])) * scale;
                IP_UNROLL (short i = 0; i < 4; ++i) {
                    x[it_place(square, r) + i] = bfloat(value[i]);
                    w[it_weight_place(square, r) + i] = half(weight[i]);
                }
            }
        }
        product.run(x, w, sum);
    }
    float values[IT];
    uint peak = 0;
    IP_UNROLL (int i = 0; i < IT; ++i) {
        values[i] = sum[i];
        peak = max(peak, as_type<uint>(values[i]) & 0x7fffffffu);
    }
    if (peak >= 0x7f7f8000u) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    IP_UNROLL (short r = 0; r < 4; ++r) IP_UNROLL (short square = 0; square < 2; ++square) IP_UNROLL (short i = 0; i < 4; ++i) {
        const int row = first + r * 8 + it_row(lane), column = unit + square * 16 + it_column(lane) + i;
        if (row < rows && column < columns) out[row * columns + column] = O(values[it_place(square, r) + i]);
    }
}
#define IT_Q8(NAME, T, O) template [[host_name(NAME)]] kernel void inkling_tile_q8<T, O>( \
    constant TileRows &, device const T *, device const TileBlock *, device O *,          \
    device atomic_uint *, uint2, ushort, ushort);
IT_Q8("inkling_tile_q8_bfloat", bfloat, float)
IT_Q8("inkling_tile_q8_float", float, float)
IT_Q8("inkling_tile_q8_narrow", bfloat, bfloat)
