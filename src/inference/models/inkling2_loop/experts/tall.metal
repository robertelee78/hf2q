// The tall tiles: more than 32 and up to 64 picks of one expert. Four SIMD groups
// unpack a block of weights once into threadgroup memory and multiply it for
// all the picks. That costs less than unpacking it twice in registers, and more
// than doing so once.
constant int IU = 64;

// 16 weights of the `group`th scale of a block.
template <typename T>
METAL_FUNC void tall_unpack(threadgroup T *to, device const it_block *b, const uint group) {
    // Scale and codes as in it_weights.
    const float d = float(as_type<half>(ushort(ushort(b->d[group]) << 7))) * 0x1p22f;
    const uint2 raw = *(device const packed_uint2 *)(b->qs + group * 8);
    IP_UNROLL (short j = 0; j < 2; ++j) {
        const ushort4 low = ushort4(as_type<uchar4>(raw[j])), high = low >> 4;
        *(threadgroup vec<T, 4> *)(to + j * 4) =
            vec<T, 4>(float4(as_type<half4>(((low & 7) << 9) | ((low & 8) << 12))) * d);
        *(threadgroup vec<T, 4> *)(to + 8 + j * 4) =
            vec<T, 4>(float4(as_type<half4>(((high & 7) << 9) | ((high & 8) << 12))) * d);
    }
}
// Block `block` of 64 columns, for 32 rows of `a` and then 32 of `b`. The 128
// threads of a group share it.
template <typename T>
METAL_FUNC void tall_block(threadgroup T *to, device const it_block *a, device const it_block *b,
        const int blocks, const int block, const ushort own) {
    IP_UNROLL (int i = 0; i < 2; ++i) {
        const uint at = own * 2 + i, row = at / 4;
        tall_unpack<T>(to + at * 16, (row < 32 ? a + row * blocks : b + (row - 32) * blocks) + block, at & 3);
    }
}
template <typename T, typename W>
METAL_FUNC void tall_weights(thread W &w, const threadgroup T *from, const int at, const ushort lane) {
    IP_UNROLL (short eight = 0; eight < 4; ++eight) IP_UNROLL (short square = 0; square < 2; ++square) {
        const vec<T, 4> value = *(const threadgroup vec<T, 4> *)(from + (eight * 8 + it_row(lane)) * IU
            + at + square * 16 + it_column(lane));
        IP_UNROLL (short i = 0; i < 4; ++i) w[it_weight_place(square, eight) + i] = value[i];
    }
}
template <typename T, typename X>
METAL_FUNC void tall_input(thread X &x, thread device const T *(&rows)[4], const int at) {
    IP_UNROLL (short r = 0; r < 4; ++r) IP_UNROLL (short square = 0; square < 2; ++square) {
        const vec<T, 4> value = *(device const vec<T, 4> *)(rows[r] + at + square * 16);
        IP_UNROLL (short i = 0; i < 4; ++i) x[it_place(square, r) + i] = value[i];
    }
}
// Part `part` of the picks of a tile. Both have some.
inline bool tall_open(device const uint *tiles, device const uint *lists, uint index, ushort lane,
        int part, thread it_tile &tile) {
    if (index >= tiles[0]) return false;
    device const uint *own = tiles + 1 + 3 * index;
    tile.expert = own[0];
    tile.picks = int(own[2]) - part * IT;
    IP_UNROLL (int r = 0; r < 4; ++r)
        tile.at[r] = lists[own[1] + min(part * IT + r * 8 + it_row(lane), int(own[2]) - 1)];
    return true;
}

// Gate, up and activation of 32 hidden units.
kernel void inkling_tall_ups(constant InklingTile &p [[buffer(0)]],
        device const bfloat *input [[buffer(1)]], device const uint *tiles [[buffer(2)]],
        device const uint *lists [[buffer(3)]],
        device const uchar *gate [[buffer(4)]], device const uchar *up [[buffer(5)]],
        device const float *gate_scale [[buffer(6)]], device const float *up_scale [[buffer(7)]],
        device half *mid [[buffer(8)]], device atomic_uint *status [[buffer(9)]],
        constant ulong2 &stride [[buffer(10)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    // First the weights of this block and the next, then the products.
    threadgroup float4 shared[2 * IW * IU / 8];
    threadgroup bfloat (*weights)[IW * IU] = (threadgroup bfloat (*)[IW * IU])shared;
    threadgroup float4 (*parts)[2][8 * 32] = (threadgroup float4 (*)[2][8 * 32])shared;
    const int part = sg / 2, unit = int(g.y) * IT, blocks = IP_K / IU;
    const bool second = sg & 1;
    const ushort own = sg * 32 + lane;
    it_tile tile;
    if (!tall_open(tiles, lists, g.x, lane, part, tile)) return;
    device const it_block *a = (device const it_block *)(gate + tile.expert * stride.x) + unit * blocks;
    device const it_block *b = (device const it_block *)(up + tile.expert * stride.y) + unit * blocks;
    device const bfloat *rows[4];
    IP_UNROLL (int r = 0; r < 4; ++r)
        rows[r] = input + (tile.at[r] / IP_S) * IP_K + it_column(lane);
    it_product product;
    auto x = product.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto w = product.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto sum = product.get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    IP_UNROLL (int i = 0; i < IT; ++i) sum[i] = 0;
    tall_block<bfloat>(weights[0], a, b, blocks, 0, own);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int block = 0; block < blocks; ++block) {
        if (block + 1 < blocks) tall_block<bfloat>(weights[~block & 1], a, b, blocks, block + 1, own);
        IP_UNROLL (int at = 0; at < IU; at += IT) {
            tall_input<bfloat>(x, rows, block * IU + at);
            tall_weights<bfloat>(w, weights[block & 1] + (second ? IT * IU : 0), at, lane);
            product.run(x, w, sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_barrier(mem_flags::mem_none);
    const float scale = (second ? up_scale : gate_scale)[tile.expert];
    IP_UNROLL (int i = 0; i < 8; ++i)
        parts[part][second][i * 32 + lane] =
            float4(sum[i * 4], sum[i * 4 + 1], sum[i * 4 + 2], sum[i * 4 + 3]) * scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!it_activate(parts[part][0], parts[part][1], second, tile, unit, mid, lane)) ip_error(status);
}

// Down, for the picks of a tile and 64 outputs.
kernel void inkling_tall_downs(constant InklingTile &p [[buffer(0)]],
        device const half *mid [[buffer(1)]], device const uint *tiles [[buffer(2)]],
        device const uint *lists [[buffer(3)]], device const uchar *down [[buffer(4)]],
        device const float *scales [[buffer(5)]], device float *out [[buffer(6)]],
        constant ulong &stride [[buffer(7)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half weights[2][IW * IU];
    const int part = sg / 2, blocks = IP_H / IU, first = int(g.y) * IW;
    const bool second = sg & 1;
    const ushort own = sg * 32 + lane;
    it_tile tile;
    if (!tall_open(tiles, lists, g.x, lane, part, tile)) return;
    device const it_block *a = (device const it_block *)(down + tile.expert * stride) + first * blocks;
    device const half *rows[4];
    IP_UNROLL (int r = 0; r < 4; ++r) rows[r] = mid + ulong(tile.at[r]) * IP_H + it_column(lane);
    it_product product;
    auto x = product.get_left_input_cooperative_tensor<half, half, float>();
    auto w = product.get_right_input_cooperative_tensor<half, half, float>();
    auto sum = product.get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    IP_UNROLL (int i = 0; i < IT; ++i) sum[i] = 0;
    tall_block<half>(weights[0], a, a + IT * blocks, blocks, 0, own);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int block = 0; block < blocks; ++block) {
        if (block + 1 < blocks)
            tall_block<half>(weights[~block & 1], a, a + IT * blocks, blocks, block + 1, own);
        IP_UNROLL (int at = 0; at < IU; at += IT) {
            tall_input<half>(x, rows, block * IU + at);
            tall_weights<half>(w, weights[block & 1] + (second ? IT * IU : 0), at, lane);
            product.run(x, w, sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_barrier(mem_flags::mem_none);
    float values[IT];
    IP_UNROLL (int i = 0; i < IT; ++i) values[i] = sum[i];
    it_store(values, scales[tile.expert], tile, first + second * IT, out, lane);
}
