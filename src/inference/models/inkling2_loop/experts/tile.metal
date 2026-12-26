// The NVFP4 experts of a prompt tile. Follows registers.metal and public.metal.
//
// The picks are sorted by expert. A SIMD group multiplies up to 32 picks of one
// expert by 32 rows of its weights.
#pragma METAL fp math_mode(safe)

struct it_block { uchar d[4]; uchar qs[32]; };
template <typename T, typename W>
METAL_FUNC void it_weights(thread W &w, device const it_block *bank, const int blocks,
        const int at, const ushort lane) {
    const short column = it_column(lane);
    IP_UNROLL (short eight = 0; eight < 4; ++eight) {
        device const it_block *b = bank + eight * 8 * blocks + at / 64;
        IP_UNROLL (short square = 0; square < 2; ++square) {
            const int group = (at / 16 + square) & 3;
            const uchar4 packed = uchar4(*(device const packed_uchar4 *)(b->qs + group * 8 + (column & 4)));
            const ushort4 q = ushort4(packed) >> ushort((column & 8) >> 1);
            // Read as half the scale is 2^-8 of its value and a code 2^-14.
            // Both types hold the product exactly.
            const float d = float(as_type<half>(ushort(ushort(b->d[group]) << 7))) * 0x1p22f;
            const float4 value = float4(as_type<half4>(((q & 7) << 9) | ((q & 8) << 12))) * d;
            IP_UNROLL (short i = 0; i < 4; ++i)
                w[it_weight_place(square, eight) + i] = T(value[i]);
        }
    }
}

struct InklingTile { uint rows; };
constant int IW = 2 * IT; // picks of a tall tile

// Scores of the experts, 16 rows by 32 experts. Eight SIMD groups share the
// width: there are too few experts to keep the GPU busy otherwise.
template <typename T> kernel void inkling_tile_router(constant InklingTile &p [[buffer(0)]],
        device bfloat *input [[buffer(1)]], device T *router [[buffer(2)]],
        device float *logits [[buffer(3)]], device atomic_uint *status [[buffer(4)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int first = g.y * 16, expert = g.x * 32, blocks = IP_K / 64;
    if (first >= int(p.rows)) return;
    threadgroup float parts[8][16 * 32];
    typedef dextents<int32_t, 2> shape;
    typedef tensor<device bfloat, shape, tensor_inline> plane;
    typedef tensor<device T, shape, tensor_inline> matrix;
    const array<int, 2> across = {1, int(IP_K)};
    matmul2d<matmul2d_descriptor(16, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> product;
    auto sum = product.template get_destination_cooperative_tensor<plane, matrix, float>();
    IP_UNROLL (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] = 0;
    // The input is allocated in blocks of 64 rows.
    for (int at = blocks * sg / 8; at < blocks * (sg + 1) / 8; ++at) {
        plane x(input + first * IP_K + at * 64, shape(64, 16), across);
        matrix w(router + expert * IP_K + at * 64, shape(64, 32), across);
        product.run(x, w, sum);
    }
    auto part = tensor(parts[sg], shape(32, 16));
    sum.store(part);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int row = sg; row < 16 && first + row < int(p.rows); row += 8) {
        float total = 0;
        IP_UNROLL (int i = 0; i < 8; ++i) total += parts[i][row * 32 + lane];
        if (!isfinite(total)) { ip_error(status); total = 0; }
        logits[(first + row) * IP_E + expert + lane] = total;
    }
}
#define IT_ROUTER(T) template [[host_name("inkling_tile_router_" #T)]] kernel void inkling_tile_router<T>( \
    constant InklingTile &, device bfloat *, device T *, device float *, device atomic_uint *, \
    uint2, ushort, ushort);
IT_ROUTER(float) IT_ROUTER(half) IT_ROUTER(bfloat)

// Picks of every expert: how many, and which, in no particular order.
kernel void inkling_tile_picks(constant InklingTile &p [[buffer(0)]],
        device const float *logits [[buffer(1)]], device const float *bias [[buffer(2)]],
        device uint *ids [[buffer(3)]], device float *weights [[buffer(4)]],
        device atomic_uint *status [[buffer(5)]], device atomic_uint *counts [[buffer(6)]],
        device uint *lists [[buffer(7)]],
        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    const ip_picks picks = ip_top8(logits + row * IP_E, bias, lane, 0);
    if (picks.bad) ip_error(status);
    if (lane >= IP_S) return;
    ids[row * IP_S + lane] = picks.own;
    weights[row * IP_S + lane] = picks.weight;
    const uint at = atomic_fetch_add_explicit(&counts[picks.own], 1u, memory_order_relaxed);
    // Holds unless the counts were not cleared; inkling_tile_order reports that.
    if (at < p.rows) lists[picks.own * p.rows + at] = row * IP_S + lane;
}

// The tiles of the lists: expert, first pick and number of picks of each, after
// their number. An expert has tall tiles of 64 picks, and one short tile if up
// to 32 are left; more than that make a tall one that is not full. Leaves the
// counts at zero for the next tile of the prompt.
kernel void inkling_tile_order(constant InklingTile &p [[buffer(0)]],
        device uint *counts [[buffer(1)]], device uint *shorts [[buffer(2)]],
        device uint *talls [[buffer(3)]], device atomic_uint *status [[buffer(4)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint expert = sg * 32 + lane;
    threadgroup uint picks[4];
    threadgroup uint2 before[4];
    const uint found = counts[expert];
    counts[expert] = 0;
    // A command that stopped half-way leaves counts behind. No tile then.
    const uint all = simd_sum(found);
    if (lane == 31) picks[sg] = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool whole = picks[0] + picks[1] + picks[2] + picks[3] == p.rows * IP_S;
    if (!whole) ip_error(status);
    const uint count = whole ? found : 0, left = count % IW;
    const uint tall = count / IW + uint(left > uint(IT));
    const uint2 own = uint2(left > 0 && left <= uint(IT), tall);
    uint2 first = simd_prefix_exclusive_sum(own);
    if (lane == 31) before[sg] = first + own;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < sg; ++i) first += before[i];
    if (expert == IP_E - 1) { shorts[0] = first.x + own.x; talls[0] = first.y + own.y; }
    const uint list = expert * p.rows;
    if (own.x) *(device packed_uint3 *)(shorts + 1 + 3 * first.x) = {expert, list + count - left, left};
    for (uint i = 0; i < tall; ++i)
        *(device packed_uint3 *)(talls + 1 + 3 * (first.y + i)) = {expert, list + i * IW, min(count - i * IW, uint(IW))};
}

// The first of the lane's rows of an expert, from output `unit` on.
inline device const it_block *it_bank(device const uchar *banks, ulong stride, uint expert,
        int unit, int blocks, ushort lane) {
    return (device const it_block *)(banks + expert * stride) + (unit + it_row(lane)) * blocks;
}

struct it_tile { uint expert; int picks; uint at[4]; };
inline bool it_open(device const uint *tiles, device const uint *lists, uint index, ushort lane,
        thread it_tile &tile) {
    if (index >= tiles[0]) return false;
    device const uint *own = tiles + 1 + 3 * index;
    tile.expert = own[0];
    tile.picks = own[2];
    // Rows without a pick repeat the last one and are not stored.
    IP_UNROLL (int r = 0; r < 4; ++r)
        tile.at[r] = lists[own[1] + min(r * 8 + it_row(lane), tile.picks - 1)];
    return true;
}

// The activation for half of the picks and 32 hidden units, from the products of
// gate and up. Its caps keep the values under 100, and the down product takes
// them as half in any case. So the products need none of `ip_mul`'s care for
// tiny results: as half they are zero either way. False if one was not finite.
inline bool it_activate(threadgroup const float4 *gates, threadgroup const float4 *ups, const bool second,
        thread const it_tile &tile, const int unit, device half *mid, const ushort lane) {
    bool good = true;
    IP_UNROLL (short r = second * 2; r < second * 2 + 2; ++r) IP_UNROLL (short square = 0; square < 2; ++square) {
        if (r * 8 + it_row(lane) >= tile.picks) continue;
        const int i = it_place(square, r) / 4 * 32 + lane;
        const float4 gs = gates[i], us = ups[i];
        float4 value;
        IP_UNROLL (short j = 0; j < 4; ++j) {
            value[j] = precise::tanh(gs[j] * 0.25f) * 4.0f * ip_sigmoid(gs[j])
                * (precise::tanh(precise::divide(us[j], 25.0f)) * 25.0f);
            if (!isfinite(gs[j]) || !isfinite(us[j]) || !isfinite(value[j])) { good = false; value[j] = 0; }
        }
        *(device half4 *)(mid + ulong(tile.at[r]) * IP_H + unit + square * 16 + it_column(lane)) = half4(value);
    }
    return good;
}
inline void it_store(thread const float *values, const float scale, thread const it_tile &tile,
        const int unit, device float *out, const ushort lane) {
    IP_UNROLL (short r = 0; r < 4; ++r) IP_UNROLL (short square = 0; square < 2; ++square) {
        if (r * 8 + it_row(lane) >= tile.picks) continue;
        const short i = it_place(square, r);
        *(device float4 *)(out + ulong(tile.at[r]) * IP_K + unit + square * 16 + it_column(lane)) =
            float4(values[i], values[i + 1], values[i + 2], values[i + 3]) * scale;
    }
}

// Gate, up and activation of 64 hidden units: two SIMD groups multiply for each
// 32 of them, one by the gate and one by the up weights.
kernel void inkling_tile_ups(constant InklingTile &p [[buffer(0)]],
        device const bfloat *input [[buffer(1)]], device const uint *tiles [[buffer(2)]],
        device const uint *lists [[buffer(3)]],
        device const uchar *gate [[buffer(4)]], device const uchar *up [[buffer(5)]],
        device const float *gate_scale [[buffer(6)]], device const float *up_scale [[buffer(7)]],
        device half *mid [[buffer(8)]], device atomic_uint *status [[buffer(9)]],
        constant ulong2 &stride [[buffer(10)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 parts[2][2][8 * 32];
    it_tile tile;
    if (!it_open(tiles, lists, g.x, lane, tile)) return;
    const int unit = (int(g.y) * 2 + sg / 2) * IT;
    const bool second = sg & 1;
    device const it_block *bank = it_bank(second ? up : gate, second ? stride.y : stride.x,
        tile.expert, unit, IP_K / 64, lane);
    device const bfloat *rows[4];
    IP_UNROLL (int r = 0; r < 4; ++r)
        rows[r] = input + (tile.at[r] / IP_S) * IP_K + it_column(lane);
    it_product product;
    auto x = product.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto w = product.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto sum = product.get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    IP_UNROLL (int i = 0; i < IT; ++i) sum[i] = 0;
    for (int at = 0; at < int(IP_K); at += IT) {
        IP_UNROLL (short r = 0; r < 4; ++r) IP_UNROLL (short square = 0; square < 2; ++square) {
            const bfloat4 value = *(device const bfloat4 *)(rows[r] + at + square * 16);
            IP_UNROLL (short i = 0; i < 4; ++i) x[it_place(square, r) + i] = value[i];
        }
        it_weights<bfloat>(w, bank, IP_K / 64, at, lane);
        product.run(x, w, sum);
    }
    const float scale = (second ? up_scale : gate_scale)[tile.expert];
    IP_UNROLL (int i = 0; i < 8; ++i)
        parts[sg / 2][second][i * 32 + lane] =
            float4(sum[i * 4], sum[i * 4 + 1], sum[i * 4 + 2], sum[i * 4 + 3]) * scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!it_activate(parts[sg / 2][0], parts[sg / 2][1], second, tile, unit, mid, lane)) ip_error(status);
}

// Down, for the picks of a tile and 128 outputs.
kernel void inkling_tile_downs(constant InklingTile &p [[buffer(0)]],
        device const half *mid [[buffer(1)]], device const uint *tiles [[buffer(2)]],
        device const uint *lists [[buffer(3)]], device const uchar *down [[buffer(4)]],
        device const float *scales [[buffer(5)]], device float *out [[buffer(6)]],
        constant ulong &stride [[buffer(7)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    it_tile tile;
    if (!it_open(tiles, lists, g.x, lane, tile)) return;
    const int unit = (int(g.y) * 4 + sg) * IT;
    device const it_block *bank = it_bank(down, stride, tile.expert, unit, IP_H / 64, lane);
    device const half *rows[4];
    IP_UNROLL (int r = 0; r < 4; ++r) rows[r] = mid + ulong(tile.at[r]) * IP_H + it_column(lane);
    it_product product;
    auto x = product.get_left_input_cooperative_tensor<half, half, float>();
    auto w = product.get_right_input_cooperative_tensor<half, half, float>();
    auto sum = product.get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    IP_UNROLL (int i = 0; i < IT; ++i) sum[i] = 0;
    for (int at = 0; at < int(IP_H); at += IT) {
        IP_UNROLL (short r = 0; r < 4; ++r) IP_UNROLL (short square = 0; square < 2; ++square) {
            // Half keeps three bits more than BF16.
            const half4 value = *(device const half4 *)(rows[r] + at + square * 16);
            IP_UNROLL (short i = 0; i < 4; ++i) x[it_place(square, r) + i] = value[i];
        }
        it_weights<half>(w, bank, IP_H / 64, at, lane);
        product.run(x, w, sum);
    }
    float values[IT];
    IP_UNROLL (int i = 0; i < IT; ++i) values[i] = sum[i];
    it_store(values, scales[tile.expert], tile, unit, out, lane);
}
