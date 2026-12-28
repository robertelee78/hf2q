// The NVFP4 experts of a few rows in two launches. Appended to public.metal.
// Every sum has the terms and the order of the one-row kernels it replaces
// (kernel_mul_mv_id_nvfp4_f32, the activation and the reduction), so a row
// has the same bits here, there, and beside any other rows.
struct InklingStep { uint rows; };

// Four scale groups of 16 codes in 36 bytes, as in the GGUF file.
struct ip_block { uchar d[4]; uchar qs[32]; };
// Two codes at a time: four bytes hold the codes 16 bits apart, so one shift and
// one mask place two of them as halves.
inline float4 ip_low(uint w) {
    const half2 a = as_type<half2>(((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12));
    const half2 b = as_type<half2>(((w & 0x07000700u) << 1) | ((w & 0x08000800u) << 4));
    return float4(a.x, b.x, a.y, b.y);
}
inline float4 ip_high(uint w) {
    const half2 a = as_type<half2>(((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8));
    const half2 b = as_type<half2>(((w & 0x70007000u) >> 3) | (w & 0x80008000u));
    return float4(a.x, b.x, a.y, b.y);
}
inline float ip_dot(device const ip_block *b, uint part, thread const float4 *y) {
    device const packed_uchar4 *qs = (device const packed_uchar4 *)(b->qs + part * 8);
    const uint q0 = as_type<uint>(uchar4(qs[0])), q1 = as_type<uint>(uchar4(qs[1]));
    const float d = float(as_type<half>(ushort(ushort(b->d[part]) << 7)));
    return d * (dot(y[0], ip_low(q0)) + dot(y[1], ip_low(q1))
              + dot(y[2], ip_high(q0)) + dot(y[3], ip_high(q1)));
}
inline void ip_read(device const float *x, uint group, thread float4 *y) {
    device const packed_float4 *at = (device const packed_float4 *)(x + group * 16);
    for (uint i = 0; i < 4; ++i) y[i] = at[i];
}

// Scores of the experts. The router's type is known when the kernel is built,
// and a lane loads its terms at once; both save most of the time.
template<typename T> kernel void inkling_step_router(constant InklingStep &p [[buffer(0)]],
        device const float *input [[buffer(1)]], device const T *router [[buffer(2)]],
        device float *logits [[buffer(3)]], device atomic_uint *status [[buffer(4)]],
        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint expert = g.x * sgs + sg;
    if (g.y >= p.rows || expert >= IP_E) return;
    device const float *x = input + g.y * IP_K + lane;
    device const T *w = router + expert * IP_K + lane;
    constexpr uint n = IP_K / 32, step = 24;
    float sum = 0;
    for (uint k = 0; k < n; k += step) {
        float a[step], b[step];
        for (uint i = 0; i < step; ++i) { a[i] = x[(k + i) * 32]; b[i] = float(w[(k + i) * 32]); }
        for (uint i = 0; i < step; ++i) sum = fma(a[i], b[i], sum);
    }
    sum = simd_sum(sum);
    if (lane) return;
    if (!isfinite(sum)) { ip_error(status); sum = 0; }
    logits[g.y * IP_E + expert] = sum;
}
#define IP_ROUTER(T) template [[host_name("inkling_step_router_" #T)]] kernel void inkling_step_router<T>( \
    constant InklingStep &, device const float *, device const T *, device float *, \
    device atomic_uint *, uint2, uint, uint, uint);
IP_ROUTER(float) IP_ROUTER(half) IP_ROUTER(bfloat)

// Gate, up and activation. A SIMD group has IP_UPS hidden units of one pick
// and reads the input once for both halves. Every one ranks the experts for
// itself, which costs less than waiting for a launch that does it once.
constant uint IP_UPS = 2;
kernel void inkling_step_ups(constant InklingStep &p [[buffer(0)]],
        device const float *input [[buffer(1)]], device uint *ids [[buffer(2)]],
        device const ip_block *gate [[buffer(3)]], device const ip_block *up [[buffer(4)]],
        device const float *gate_scale [[buffer(5)]], device const float *up_scale [[buffer(6)]],
        device float *mid [[buffer(7)]], device atomic_uint *status [[buffer(8)]],
        constant ulong2 &stride [[buffer(9)]],
        device const float *logits [[buffer(10)]], device const float *bias [[buffer(11)]],
        device float *weights [[buffer(12)]],
        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    if (g.y >= p.rows * IP_S) return;
    const uint first = (g.x * sgs + sg) * IP_UPS, row = g.y / IP_S;
    if (first >= IP_H) return;
    const ip_picks picks = ip_top8(logits + row * IP_E, bias, lane, g.y % IP_S);
    const uint expert = picks.wanted;
    if (first == 0 && g.y % IP_S == 0) {
        if (picks.bad) ip_error(status);
        if (lane < IP_S) { ids[row * IP_S + lane] = picks.own; weights[row * IP_S + lane] = picks.weight; }
    }
    constexpr uint blocks = IP_K / 64;
    device const float *x = input + row * IP_K;
    device const ip_block *a = (device const ip_block *)((device const uchar *)gate + expert * stride.x) + first * blocks;
    device const ip_block *b = (device const ip_block *)((device const uchar *)up + expert * stride.y) + first * blocks;
    float sums[2 * IP_UPS] = {};
    for (uint group = lane; group < blocks * 4; group += 32) {
        float4 y[4];
        ip_read(x, group, y);
        for (uint r = 0; r < IP_UPS; ++r) {
            sums[2 * r] += ip_dot(a + r * blocks + group / 4, group & 3, y);
            sums[2 * r + 1] += ip_dot(b + r * blocks + group / 4, group & 3, y);
        }
    }
    // Every lane finishes one unit, all at the same time.
    const float ga = gate_scale[expert] * 0x1p22f, ub = up_scale[expert] * 0x1p22f;
    float gs = 0, us = 0;
    for (uint r = 0; r < IP_UPS; ++r) {
        const float x = simd_sum(sums[2 * r]) * ga, y = simd_sum(sums[2 * r + 1]) * ub;
        if (lane == r) { gs = x; us = y; }
    }
    if (lane >= IP_UPS) return;
    float value = 0;
    if (!isfinite(gs) || !isfinite(us)) ip_error(status);
    else {
        value = ip_mul(ip_mul(ip_cap(gs, 4), ip_sigmoid(gs)), ip_cap(us, 25));
        if (!isfinite(value)) ip_error(status);
    }
    mid[g.y * IP_H + first + lane] = value;
}

// Down and the weighted sum. A group has IP_DOWNS outputs of one row, each of
// its eight SIMD groups one pick.
constant uint IP_DOWNS = 4;
kernel void inkling_step_downs(constant InklingStep &p [[buffer(0)]],
        device const float *mid [[buffer(1)]], device const uint *ids [[buffer(2)]],
        device const float *weights [[buffer(3)]], device const ip_block *down [[buffer(4)]],
        device const float *scale [[buffer(5)]], device float *raw [[buffer(6)]],
        device atomic_uint *status [[buffer(7)]], constant ulong &stride [[buffer(8)]],
        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint slot [[simdgroup_index_in_threadgroup]]) {
    if (g.y >= p.rows) return;
    const uint first = g.x * IP_DOWNS, pick = g.y * IP_S + slot, expert = ids[pick];
    constexpr uint blocks = IP_H / 64;
    threadgroup float part[IP_S * IP_DOWNS];
    float sums[IP_DOWNS] = {};
    if (expert < IP_E) {
        device const float *x = mid + pick * IP_H;
        device const ip_block *a = (device const ip_block *)((device const uchar *)down + expert * stride) + first * blocks;
        for (uint group = lane; group < blocks * 4; group += 32) {
            float4 y[4];
            ip_read(x, group, y);
            for (uint r = 0; r < IP_DOWNS; ++r)
                sums[r] += ip_dot(a + r * blocks + group / 4, group & 3, y);
        }
    }
    const float factor = expert < IP_E ? scale[expert] * 0x1p22f : NAN;
    for (uint r = 0; r < IP_DOWNS; ++r) {
        const float sum = simd_sum(sums[r]) * factor;
        if (lane == 0) part[slot * IP_DOWNS + r] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot || lane >= IP_DOWNS) return;
    float sum = 0;
    for (uint s = 0; s < IP_S; ++s) {
        const float x = part[s * IP_DOWNS + lane], w = weights[g.y * IP_S + s];
        if (!isfinite(x) || !isfinite(w)) ip_error(status);
        const float product = x * w;
        sum = sum + product;
    }
    if (!isfinite(sum)) ip_error(status);
    raw[g.y * IP_K + first + lane] = sum;
}
