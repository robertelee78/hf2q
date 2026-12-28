// The NVFP4 experts of a step with many rows. Appended to step.metal. Rows
// often pick the same experts, and most of the time goes into unpacking: here
// an expert is unpacked once for up to four of its rows. Every sum keeps the
// terms and the order of step.metal, so a row has the same bits either way.
struct ip_shared { uint expert, count, rows, picks; }; // a byte for each row
constant uint IP_SHARED = 4;

// Ranks the experts of every row, then lists each expert with its rows.
// SIMD group i has row i.
kernel void inkling_shared_plan(constant InklingStep &p [[buffer(0)]],
        device const float *logits [[buffer(1)]], device const float *bias [[buffer(2)]],
        device float *weights [[buffer(3)]], device ip_shared *list [[buffer(4)]],
        device uint *groups [[buffer(5)]], device atomic_uint *status [[buffer(6)]],
        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint picked[32 * IP_S], sums[4];
    if (sg < p.rows) {
        const ip_picks picks = ip_top8(logits + sg * IP_E, bias, lane, 0);
        if (lane == 0 && picks.bad) ip_error(status);
        if (lane < IP_S) {
            picked[sg * IP_S + lane] = picks.own;
            weights[sg * IP_S + lane] = picks.weight;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rows = 0;
    if (tid < IP_E)
        for (uint i = 0; i < p.rows * IP_S; ++i)
            if (picked[i] == tid) rows |= 1u << (i / IP_S);
    const uint parts = (popcount(rows) + IP_SHARED - 1) / IP_SHARED, sum = simd_sum(parts);
    if (lane == 0 && sg < 4) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = simd_prefix_exclusive_sum(parts);
    for (uint i = 0; i < min(sg, 4u); ++i) at += sums[i];
    while (rows) {
        ip_shared part = {tid, 0, 0, 0};
        for (; part.count < IP_SHARED && rows; ++part.count) {
            const uint row = ctz(rows);
            uint pick = row * IP_S;
            while (picked[pick] != tid) ++pick;
            rows &= rows - 1;
            part.rows |= row << (8 * part.count);
            part.picks |= pick << (8 * part.count);
        }
        list[at++] = part;
    }
    if (tid) return;
    const uint total = sums[0] + sums[1] + sums[2] + sums[3];
    groups[0] = IP_H / 4 / IP_UPS;
    groups[3] = IP_K / 4 / IP_DOWNS;
    groups[1] = groups[4] = total;
    groups[2] = groups[5] = 1;
}

struct ip_codes { float4 at[4]; float scale; };
inline ip_codes ip_unpack(device const ip_block *b, uint part) {
    device const packed_uchar4 *qs = (device const packed_uchar4 *)(b->qs + part * 8);
    const uint q0 = as_type<uint>(uchar4(qs[0])), q1 = as_type<uint>(uchar4(qs[1]));
    return {{ip_low(q0), ip_low(q1), ip_high(q0), ip_high(q1)},
            float(as_type<half>(ushort(ushort(b->d[part]) << 7)))};
}
inline float ip_with(thread const ip_codes &c, thread const float4 *y) {
    return c.scale * (dot(y[0], c.at[0]) + dot(y[1], c.at[1])
                    + dot(y[2], c.at[2]) + dot(y[3], c.at[3]));
}

// Gate, up and activation, as inkling_step_ups, for N rows.
template<uint N> inline void ip_shared_ups(ip_shared part, device const float *input,
        device const ip_block *a, device const ip_block *b, float ga, float ub,
        uint first, uint lane, device float *mid, device atomic_uint *status) {
    constexpr uint blocks = IP_K / 64;
    device const float *x[N];
    float sums[N][2 * IP_UPS] = {};
    for (uint n = 0; n < N; ++n) x[n] = input + (part.rows >> (8 * n) & 255) * IP_K;
    for (uint group = lane; group < blocks * 4; group += 32) {
        float4 y[N][4];
        for (uint n = 0; n < N; ++n) ip_read(x[n], group, y[n]);
        for (uint r = 0; r < IP_UPS; ++r) {
            const ip_codes g = ip_unpack(a + r * blocks + group / 4, group & 3);
            const ip_codes u = ip_unpack(b + r * blocks + group / 4, group & 3);
            for (uint n = 0; n < N; ++n) {
                sums[n][2 * r] += ip_with(g, y[n]);
                sums[n][2 * r + 1] += ip_with(u, y[n]);
            }
        }
    }
    float gs = 0, us = 0;
    for (uint n = 0; n < N; ++n)
        for (uint r = 0; r < IP_UPS; ++r) {
            const float g = simd_sum(sums[n][2 * r]) * ga, u = simd_sum(sums[n][2 * r + 1]) * ub;
            if (lane == n * IP_UPS + r) { gs = g; us = u; }
        }
    if (lane >= N * IP_UPS) return;
    float value = 0;
    if (!isfinite(gs) || !isfinite(us)) ip_error(status);
    else {
        value = ip_mul(ip_mul(ip_cap(gs, 4), ip_sigmoid(gs)), ip_cap(us, 25));
        if (!isfinite(value)) ip_error(status);
    }
    const uint pick = part.picks >> (8 * (lane / IP_UPS)) & 255;
    mid[pick * IP_H + first + lane % IP_UPS] = value;
}
kernel void inkling_shared_ups(device const ip_shared *list [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device const ip_block *gate [[buffer(2)]], device const ip_block *up [[buffer(3)]],
        device const float *gate_scale [[buffer(4)]], device const float *up_scale [[buffer(5)]],
        device float *mid [[buffer(6)]], device atomic_uint *status [[buffer(7)]],
        constant ulong2 &stride [[buffer(8)]],
        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const ip_shared part = list[g.y];
    const uint first = (g.x * sgs + sg) * IP_UPS, at = first * (IP_K / 64);
    device const ip_block *a = (device const ip_block *)((device const uchar *)gate + part.expert * stride.x) + at;
    device const ip_block *b = (device const ip_block *)((device const uchar *)up + part.expert * stride.y) + at;
    const float ga = gate_scale[part.expert] * 0x1p22f, ub = up_scale[part.expert] * 0x1p22f;
    switch (part.count) {
        case 1: ip_shared_ups<1>(part, input, a, b, ga, ub, first, lane, mid, status); break;
        case 2: ip_shared_ups<2>(part, input, a, b, ga, ub, first, lane, mid, status); break;
        case 3: ip_shared_ups<3>(part, input, a, b, ga, ub, first, lane, mid, status); break;
        case 4: ip_shared_ups<4>(part, input, a, b, ga, ub, first, lane, mid, status); break;
    }
}

// Down, a plane for each pick.
template<uint N> inline void ip_shared_downs(ip_shared part, device const float *mid,
        device const ip_block *a, float factor, uint first, uint lane, device float *down) {
    constexpr uint blocks = IP_H / 64;
    device const float *x[N];
    float sums[N][IP_DOWNS] = {};
    for (uint n = 0; n < N; ++n) x[n] = mid + (part.picks >> (8 * n) & 255) * IP_H;
    for (uint group = lane; group < blocks * 4; group += 32) {
        float4 y[N][4];
        for (uint n = 0; n < N; ++n) ip_read(x[n], group, y[n]);
        for (uint r = 0; r < IP_DOWNS; ++r) {
            const ip_codes c = ip_unpack(a + r * blocks + group / 4, group & 3);
            for (uint n = 0; n < N; ++n) sums[n][r] += ip_with(c, y[n]);
        }
    }
    for (uint n = 0; n < N; ++n)
        for (uint r = 0; r < IP_DOWNS; ++r) {
            const float sum = simd_sum(sums[n][r]) * factor;
            if (lane == 0) down[(part.picks >> (8 * n) & 255) * IP_K + first + r] = sum;
        }
}
kernel void inkling_shared_downs(device const ip_shared *list [[buffer(0)]],
        device const float *mid [[buffer(1)]], device const ip_block *bank [[buffer(2)]],
        device const float *scale [[buffer(3)]], device float *down [[buffer(4)]],
        constant ulong &stride [[buffer(5)]],
        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const ip_shared part = list[g.y];
    const uint first = (g.x * sgs + sg) * IP_DOWNS;
    device const ip_block *a = (device const ip_block *)((device const uchar *)bank + part.expert * stride)
        + first * (IP_H / 64);
    const float factor = scale[part.expert] * 0x1p22f;
    switch (part.count) {
        case 1: ip_shared_downs<1>(part, mid, a, factor, first, lane, down); break;
        case 2: ip_shared_downs<2>(part, mid, a, factor, first, lane, down); break;
        case 3: ip_shared_downs<3>(part, mid, a, factor, first, lane, down); break;
        case 4: ip_shared_downs<4>(part, mid, a, factor, first, lane, down); break;
    }
}

// The weighted sum of a row's eight picks.
kernel void inkling_shared_sum(device const float *down [[buffer(0)]],
        device const float *weights [[buffer(1)]], device float *raw [[buffer(2)]],
        device atomic_uint *status [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const uint row = i / IP_K, at = i % IP_K;
    float sum = 0;
    for (uint s = 0; s < IP_S; ++s) {
        const float x = down[(row * IP_S + s) * IP_K + at], w = weights[row * IP_S + s];
        if (!isfinite(x) || !isfinite(w)) ip_error(status);
        const float product = x * w;
        sum = sum + product;
    }
    if (!isfinite(sum)) ip_error(status);
    raw[i] = sum;
}
