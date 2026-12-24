#include <metal_stdlib>
using namespace metal;

struct InklingPublic {
    uint rows, stride, lanes, input_kind, router_kind;
    uint valid[4];
};
constant uint IP_K = 2304, IP_H = 1152, IP_E = 128, IP_S = 8;
inline bool ip_live(constant InklingPublic &p, uint row) {
    return row < p.rows && row / p.stride < p.lanes && row % p.stride < p.valid[row / p.stride];
}
inline void ip_error(device atomic_uint *status) {
    atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}
inline float ip_scalar(device const uchar *x, uint i, uint kind) {
    if (kind == 0) return ((device const float *)x)[i];
    if (kind == 1) return float(((device const half *)x)[i]);
    return as_type<float>(uint(((device const ushort *)x)[i]) << 16);
}
inline float ip_sigmoid(float x) {
    return precise::divide(1.0f, 1.0f + precise::exp(-x));
}
// Preserve Inkling's rounded F32 products even when Metal flushes subnormals.
inline float ip_mul(float x, float y) {
    const uint a = as_type<uint>(x) & 0x7fffffffu, b = as_type<uint>(y) & 0x7fffffffu;
    const uint ea = a >> 23, eb = b >> 23;
    if ((ea && eb && ea + eb >= 128) || ea == 255 || eb == 255) return x * y;
    const uint sign = (as_type<uint>(x) ^ as_type<uint>(y)) & 0x80000000u;
    if (!a || !b) return as_type<float>(sign);
    const int power = int(max(ea, 1u) + max(eb, 1u)) - 300;
    const ulong product = ulong((a & 0x7fffffu) | (ea ? 0x800000u : 0u)) *
                                 ((b & 0x7fffffu) | (eb ? 0x800000u : 0u));
    const uint high = uint(product >> 32);
    const int lead = high ? 63 - int(clz(high)) : 31 - int(clz(uint(product)));
    const int shift = max(lead - 23, -149 - power);
    if (shift > 48) return as_type<float>(sign);
    uint m = uint(product >> shift);
    if (shift > 0) {
        const ulong mid = 1ul << (shift - 1);
        const ulong tail = product & ((mid << 1) - 1ul);
        m += uint(tail > mid || (tail == mid && (m & 1u)));
    }
    const uint exponent = uint(max(0, power + lead + 126));
    return as_type<float>(sign | ((exponent << 23) + m));
}
inline float ip_cap(float x, uint cap) {
    const uint a = as_type<uint>(x) & 0x7fffffffu, e = a >> 23;
    if (e <= (cap == 4 ? 2u : 5u)) {
        const uint m = e ? ((a & 0x7fffffu) | 0x800000u) << (e - 1) : a;
        const uint q = m / cap, rem = (m % cap) * 2;
        const uint rounded = q + uint(rem > cap || (rem == cap && (q & 1u)));
        return ip_mul(as_type<float>((as_type<uint>(x) & 0x80000000u) | rounded), float(cap));
    }
    return precise::tanh(precise::divide(x, float(cap))) * float(cap);
}

kernel void inkling_public_input(constant InklingPublic &p [[buffer(0)]],
        device const uchar *input [[buffer(1)]], device float *out [[buffer(2)]],
        device atomic_uint *status [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.rows * IP_K) return;
    float x = ip_live(p, i / IP_K) ? ip_scalar(input, i, p.input_kind) : 0.0f;
    if (!isfinite(x)) { ip_error(status); x = 0; }
    out[i] = x;
}

kernel void inkling_public_router(constant InklingPublic &p [[buffer(0)]],
        device const float *input [[buffer(1)]], device const uchar *router [[buffer(2)]],
        device float *logits [[buffer(3)]], device atomic_uint *status [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint row = group / IP_E, expert = group % IP_E;
    if (row >= p.rows) return;
    float sum = 0;
    if (ip_live(p, row)) {
        for (uint k = lane; k < IP_K; k += 32) {
            const float x = input[row * IP_K + k];
            const float w = ip_scalar(router, expert * IP_K + k, p.router_kind);
            sum = fma(x, w, sum);
        }
        sum = simd_sum(sum);
    }
    if (!lane) {
        if (!isfinite(sum)) { ip_error(status); sum = 0; }
        logits[row * IP_E + expert] = sum;
    }
}

inline uint ip_order(float x) {
    const uint bits = x == 0.0f ? 0u : as_type<uint>(x);
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}
kernel void inkling_public_top8(constant InklingPublic &p [[buffer(0)]],
        device const float *logits [[buffer(1)]], device const float *bias [[buffer(2)]],
        device uint *ids [[buffer(3)]], device float *weights [[buffer(4)]],
        device atomic_uint *status [[buffer(5)]], uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    // Padding must still supply distinct in-range IDs to generic MM's map0.
    if (!ip_live(p, row)) {
        if (lane < IP_S) { ids[row * IP_S + lane] = lane; weights[row * IP_S + lane] = 0; }
        return;
    }
    float scores[4];
    uint keys[4];
    bool bad = false;
    for (uint i = 0; i < 4; ++i) {
        const uint id = i * 32 + lane;
        const float x = logits[row * IP_E + id];
        scores[i] = ip_sigmoid(x);
        const float rank = scores[i] + bias[id];
        bad |= !isfinite(x) || !isfinite(rank);
        keys[i] = ip_order(rank);
    }
    if (simd_any(bad)) {
        if (!lane) ip_error(status);
        if (lane < IP_S) { ids[row * IP_S + lane] = lane; weights[row * IP_S + lane] = 0; }
        return;
    }
    float total = 0, selected = 0;
    for (uint slot = 0; slot < IP_S; ++slot) {
        uint index = 0;
        for (uint i = 1; i < 4; ++i) if (keys[i] > keys[index]) index = i;
        const uint best = simd_max(keys[index]);
        const uint id = simd_min(keys[index] == best ? index * 32 + lane : IP_E);
        const float score = simd_shuffle(scores[index], ushort(id & 31));
        if ((id & 31) == lane) keys[index] = 0;
        if (lane == slot) { ids[row * IP_S + slot] = id; selected = score; }
        total += score;
    }
    if (lane < IP_S) {
        const float weight = precise::divide(selected, total + 1e-20f) * 8.0f;
        if (!isfinite(weight)) ip_error(status);
        weights[row * IP_S + lane] = weight;
    }
}

kernel void inkling_public_activation(constant InklingPublic &p [[buffer(0)]],
        device const float *gate [[buffer(1)]], device const float *up [[buffer(2)]],
        device float *mid [[buffer(3)]], device atomic_uint *status [[buffer(4)]],
        uint i [[thread_position_in_grid]]) {
    if (i >= p.rows * IP_S * IP_H) return;
    if (!ip_live(p, i / (IP_S * IP_H))) { mid[i] = 0; return; }
    const float g = gate[i], u = up[i];
    if (!isfinite(g) || !isfinite(u)) { ip_error(status); mid[i] = 0; return; }
    // Inkling's smooth caps are not clamps and sigmoid consumes the uncapped gate.
    const float value = ip_mul(ip_mul(ip_cap(g, 4), ip_sigmoid(g)), ip_cap(u, 25));
    if (!isfinite(value)) ip_error(status);
    mid[i] = value;
}

kernel void inkling_public_reduce(constant InklingPublic &p [[buffer(0)]],
        device const float *down [[buffer(1)]], device const float *weights [[buffer(2)]],
        device float *raw [[buffer(3)]], device atomic_uint *status [[buffer(4)]],
        uint i [[thread_position_in_grid]]) {
    if (i >= p.rows * IP_K) return;
    const uint row = i / IP_K, col = i % IP_K;
    if (!ip_live(p, row)) { raw[i] = 0; return; }
    float sum = 0;
    for (uint slot = 0; slot < IP_S; ++slot) {
        const float x = down[(row * IP_S + slot) * IP_K + col];
        const float w = weights[row * IP_S + slot];
        if (!isfinite(x) || !isfinite(w)) ip_error(status);
        // Both operands have score-slot order, not C2's ascending expert order.
        const float product = x * w;
        sum = sum + product;
    }
    if (!isfinite(sum)) ip_error(status);
    raw[i] = sum;
}

// One factor per expert, for banks whose own kernel does not apply it.
kernel void inkling_public_scale(constant uint &width [[buffer(0)]],
        device const uint *ids [[buffer(1)]], device const float *factors [[buffer(2)]],
        device float *out [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    out[i] *= factors[ids[i / width]];
}
