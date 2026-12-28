// Kernels of the draft block: three layers over eight rows, the anchor and
// seven masks, then a small recurrence that picks one token after the other.
// Nothing here can change an answer. The writing graph checks each proposal.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

constant uint ID_W = 2304, ID_KV = 1024, ID_RANK = 256, ID_CHUNK = 1024, ID_PARTS = 128;
constant uint ID_BLOCK = 8, ID_SHARE = 6; // rows that share a read, as in Rust

inline float id_b(float x) { return float(bfloat(x)); }
inline float id_group_sum(float x, threadgroup float *t, uint tid) {
    x = simd_sum(x);
    if (tid % 32 == 0) t[tid / 32] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float z = simd_sum(tid % 32 < 8 ? t[tid % 32] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return z;
}

struct IdMix { uint rows, first, sources; };

// RMS norm, with a learned gain, of a row or of a blend of four rows.
kernel void inkling_draft_mix(
        constant IdMix &p [[buffer(0)]],
        device const float *a [[buffer(1)]], device const float *b [[buffer(2)]],
        device const float *c [[buffer(3)]], device const float *d [[buffer(4)]],
        device const float *weight [[buffer(5)]], device const float *gain [[buffer(6)]],
        device float *out [[buffer(7)]],
        uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g >= p.rows) return;
    threadgroup float t[8];
    device const float *planes[4] = {a, b, c, d};
    float x[9], squares = 0;
    for (uint i = 0; i < 9; ++i) {
        const ulong at = ulong(p.first + g) * ID_W + i * 256 + tid;
        x[i] = 0;
        if (p.sources == 1) x[i] = a[at];
        else for (uint s = 0; s < 4; ++s) x[i] = fma(weight[s], planes[s][at], x[i]);
        squares += x[i] * x[i];
    }
    const float scale = precise::rsqrt(id_group_sum(squares, t, tid) / float(ID_W) + 1e-6f);
    for (uint i = 0; i < 9; ++i) {
        const uint at = i * 256 + tid;
        out[ulong(g) * ID_W + at] = id_b((x[i] * scale) * gain[at]);
    }
}

struct IdStore { uint rows, heads, start, ring; }; // ring 0: rows stay in order

// Normed heads turned by their position, one head per group of 32 threads.
kernel void inkling_draft_rope(
        constant IdStore &p [[buffer(0)]],
        device const float *raw [[buffer(1)]], device const float *gain [[buffer(2)]],
        device const float *frequency [[buffer(3)]], device bfloat *out [[buffer(4)]],
        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows || g.x >= p.heads) return;
    const ulong from = ulong(g.y * p.heads + g.x) * 128 + tid;
    float x[4], squares = 0;
    for (uint i = 0; i < 4; ++i) {
        x[i] = id_b(raw[from + i * 32]);
        squares += x[i] * x[i];
    }
    const float scale = precise::rsqrt(simd_sum(squares) / 128.0f + 1e-6f);
    for (uint i = 0; i < 4; ++i) x[i] = id_b((x[i] * scale) * gain[tid + i * 32]);
    const uint position = p.start + g.y, slot = p.ring ? position % p.ring : g.y;
    device bfloat *to = out + ulong(slot * p.heads + g.x) * 128 + tid;
    for (uint i = 0; i < 2; ++i) {
        const float angle = float(position) * frequency[tid + i * 32];
        const float s = precise::sin(angle), c = precise::cos(angle);
        to[i * 32] = bfloat(x[i] * c - x[i + 2] * s);
        to[i * 32 + 64] = bfloat(x[i + 2] * c + x[i] * s);
    }
}

kernel void inkling_draft_store(
        constant IdStore &p [[buffer(0)]],
        device const float *raw [[buffer(1)]], device bfloat *out [[buffer(2)]],
        uint2 g [[thread_position_in_grid]]) {
    if (g.y >= p.rows || g.x >= ID_KV) return;
    const uint slot = p.ring ? (p.start + g.y) % p.ring : g.y;
    out[ulong(slot) * ID_KV + g.x] = bfloat(raw[ulong(g.y) * ID_KV + g.x]);
}

struct IdKeys { uint first, count, ring; }; // positions kept before the block

// Several rows of one key head against every parts-th block of 1024 keys, and
// the eight keys of the block itself after them. The rows share each read of a
// key or value. No mask inside the block.
kernel void inkling_draft_attention(
        constant IdKeys &p [[buffer(0)]],
        device const bfloat *q [[buffer(1)]],
        device const bfloat *k [[buffer(2)]], device const bfloat *v [[buffer(3)]],
        device const bfloat *bk [[buffer(4)]], device const bfloat *bv [[buffer(5)]],
        device float *scratch [[buffer(6)]], device float *out [[buffer(7)]],
        uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint n = p.count + ID_BLOCK, chunks = (n + ID_CHUNK - 1) / ID_CHUNK;
    const uint parts = min(chunks, ID_PARTS);
    if (g.z >= parts || g.y >= 3 * ID_BLOCK / ID_SHARE || g.x >= 8) return;
    const uint sg = tid / 32, lane = tid % 32, shared = g.x * 128;
    threadgroup float t[8];
    threadgroup float tile[ID_SHARE][ID_CHUNK];
    float4 query[ID_SHARE], acc[ID_SHARE];
    float peak[ID_SHARE], total[ID_SHARE];
    uint head[ID_SHARE];
    for (uint r = 0; r < ID_SHARE; ++r) {
        const uint line = g.y * ID_SHARE + r;
        head[r] = (line / 3) * 24 + g.x * 3 + line % 3;
        for (uint c = 0; c < 4; ++c) query[r][c] = float(q[head[r] * 128 + lane + c * 32]);
        acc[r] = 0;
        peak[r] = -INFINITY;
        total[r] = 0;
    }
    for (uint chunk = g.z; chunk < chunks; chunk += parts) {
        const uint first = chunk * ID_CHUNK, m = min(ID_CHUNK, n - first);
        for (uint i = sg; i < m; i += 8) {
            const uint at = first + i;
            device const bfloat *key = shared + (at < p.count
                ? k + ulong((p.first + at) % p.ring) * ID_KV : bk + (at - p.count) * ID_KV);
            float4 x;
            for (uint c = 0; c < 4; ++c) x[c] = float(key[lane + c * 32]);
            for (uint r = 0; r < ID_SHARE; ++r) {
                const float score = simd_sum(dot(query[r], x)) * 0.08838834764831845f;
                if (lane == 0) tile[r][i] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < ID_SHARE; ++r) {
            float top = peak[r];
            for (uint i = tid; i < m; i += 256) top = max(top, tile[r][i]);
            top = simd_max(top);
            if (lane == 0) t[sg] = top;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            top = simd_max(lane < 8 ? t[lane] : -INFINITY);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sum = 0;
            for (uint i = tid; i < m; i += 256) {
                tile[r][i] = precise::exp(tile[r][i] - top);
                sum += tile[r][i];
            }
            const float shrink = precise::exp(peak[r] - top);
            total[r] = total[r] * shrink + id_group_sum(sum, t, tid);
            acc[r] *= shrink;
            peak[r] = top;
        }
        for (uint i = sg; i < m; i += 8) {
            const uint at = first + i;
            device const bfloat *value = shared + (at < p.count
                ? v + ulong((p.first + at) % p.ring) * ID_KV : bv + (at - p.count) * ID_KV);
            float4 x;
            for (uint c = 0; c < 4; ++c) x[c] = float(value[lane + c * 32]);
            for (uint r = 0; r < ID_SHARE; ++r) acc[r] = fma(float4(tile[r][i]), x, acc[r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < ID_SHARE; ++r)
        for (uint c = 0; c < 4; ++c) tile[r][sg * 128 + lane + c * 32] = acc[r][c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < ID_SHARE; ++r) {
        device float *part = scratch + (ulong(head[r]) * ID_PARTS + g.z) * 130;
        if (tid < 128) {
            float sum = 0;
            for (uint i = 0; i < 8; ++i) sum += tile[r][i * 128 + tid];
            if (parts == 1) out[head[r] * 128 + tid] = id_b(sum / total[r]);
            else part[2 + tid] = sum;
        }
        if (parts > 1 && tid == 0) { part[0] = peak[r]; part[1] = total[r]; }
    }
}

kernel void inkling_draft_fold(
        constant IdKeys &p [[buffer(0)]],
        device const float *scratch [[buffer(1)]], device float *out [[buffer(2)]],
        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint parts = min((p.count + ID_BLOCK + ID_CHUNK - 1) / ID_CHUNK, ID_PARTS);
    const uint head = g.y * 24 + g.x;
    device const float *part = scratch + ulong(head) * ID_PARTS * 130;
    float peak = -INFINITY, total = 0, sum = 0;
    for (uint i = 0; i < parts; ++i) peak = max(peak, part[i * 130]);
    for (uint i = 0; i < parts; ++i) {
        const float weight = precise::exp(part[i * 130] - peak);
        total += weight * part[i * 130 + 1];
        sum += weight * part[i * 130 + 2 + tid];
    }
    out[head * 128 + tid] = id_b(sum / total);
}

kernel void inkling_draft_add(
        constant uint &n [[buffer(0)]],
        device const float *a [[buffer(1)]], device const float *b [[buffer(2)]],
        device float *out [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) out[i] = id_b(a[i]) + id_b(b[i]);
}

kernel void inkling_draft_gate(
        constant uint &n [[buffer(0)]],
        device const float *a [[buffer(1)]], device const float *b [[buffer(2)]],
        device float *out [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float x = id_b(a[i]);
    out[i] = id_b((x / (1.0f + precise::exp(-x))) * id_b(b[i]));
}

struct IdStep { uint step, from, anchor, stride, valid; }; // from: step of the first row

// Input of a recurrence step: state, last token, its row of the block, and
// the context row before the anchor.
kernel void inkling_draft_join(
        constant IdStep &p [[buffer(0)]],
        device const uint *tokens [[buffer(1)]], device const float *state [[buffer(2)]],
        device const bfloat *lookup [[buffer(3)]], device const float *hidden [[buffer(4)]],
        device const float *feature [[buffer(5)]], device float *out [[buffer(6)]],
        uint i [[thread_position_in_grid]]) {
    const uint last = p.step ? tokens[p.step - 1] : p.anchor;
    if (i < ID_RANK) out[i] = p.step ? state[i] : 0.0f;
    else if (i < 2 * ID_RANK) out[i] = float(lookup[ulong(last) * ID_RANK + i - ID_RANK]);
    else if (i < 2 * ID_RANK + ID_W) out[i] = hidden[(p.step - p.from) * ID_W + i - 2 * ID_RANK];
    else if (i < 2 * (ID_RANK + ID_W)) out[i] = feature[i - 2 * ID_RANK - ID_W];
}

kernel void inkling_draft_recur(
        constant IdStep &p [[buffer(0)]],
        device const float *raw [[buffer(1)]], device const float *bias [[buffer(2)]],
        device float *state [[buffer(3)]], device float *latent [[buffer(4)]],
        uint i [[thread_position_in_grid]]) {
    if (i >= ID_RANK) return;
    const float old = p.step ? state[i] : 0.0f;
    const float gate = id_b(1.0f / (1.0f + precise::exp(-id_b(raw[i] + bias[i]))));
    const float next = id_b(precise::tanh(id_b(raw[ID_RANK + i] + bias[ID_RANK + i])));
    state[i] = id_b(id_b(gate * old) + id_b(id_b(1.0f - gate) * next));
    latent[i] = id_b(precise::tanh(id_b(raw[2 * ID_RANK + i] + bias[2 * ID_RANK + i])));
}

// The first of the largest corrected scores, in two rounds, and its share of
// the probability: the drafter's own chance that the token is right.
inline float id_score(constant IdStep &p, device const float *base, device const float *delta,
                      device const float *bias, uint i) {
    const float x = id_b(id_b(base[(p.step - p.from) * p.stride + i]) + id_b(delta[i] + bias[i]));
    return id_b(precise::tanh(x / 30.0f) * 30.0f);
}
kernel void inkling_draft_best(
        constant IdStep &p [[buffer(0)]],
        device const float *base [[buffer(1)]], device const float *delta [[buffer(2)]],
        device const float *bias [[buffer(3)]], device float4 *best [[buffer(4)]],
        uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    float top = -INFINITY;
    uint at = UINT_MAX;
    for (uint i = g * 1024 + lane; i < min((g + 1) * 1024, p.valid); i += 32) {
        const float x = id_score(p, base, delta, bias, i);
        if (x > top) { top = x; at = i; }
    }
    const float peak = simd_max(top);
    at = simd_min(top == peak ? at : UINT_MAX);
    float sum = 0;
    for (uint i = g * 1024 + lane; i < min((g + 1) * 1024, p.valid); i += 32)
        sum += precise::exp(id_score(p, base, delta, bias, i) - peak);
    sum = simd_sum(sum);
    if (lane == 0) best[g] = float4(peak, as_type<float>(at), sum, 0);
}
kernel void inkling_draft_pick(
        constant IdStep &p [[buffer(0)]],
        device const float4 *best [[buffer(1)]], device uint *tokens [[buffer(2)]],
        device float *chances [[buffer(3)]],
        uint lane [[thread_index_in_threadgroup]]) {
    float top = -INFINITY;
    uint at = UINT_MAX;
    for (uint i = lane; i < (p.valid + 1023) / 1024; i += 32)
        if (best[i].x > top) { top = best[i].x; at = as_type<uint>(best[i].y); }
    const float peak = simd_max(top);
    at = simd_min(top == peak ? at : UINT_MAX);
    float sum = 0;
    for (uint i = lane; i < (p.valid + 1023) / 1024; i += 32)
        sum += best[i].z * precise::exp(best[i].x - peak);
    sum = simd_sum(sum);
    if (lane == 0) {
        tokens[p.step] = at < p.valid ? at : 0;
        chances[p.step] = 1.0f / sum;
    }
}
