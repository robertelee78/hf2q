#include <metal_stdlib>
using namespace metal;

// Convolution tails are F32, and so are activations, unless a product of many
// rows reads them as F16 (see "put"). Keys, values and index pools,
// which a later window can read again, are BF16 and are rounded before their
// first use, so a row does not depend on how many rows share its window.
struct Params { uint rows, a, b, c; };

static inline float logistic(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float silu(float x) { return x * logistic(x); }

// The matrix units cut an F32 input to 11 significant bits, always toward
// zero, which made products of a long window 0.035% too small on average. If
// they will read a row ("cut", see Pass::cut), it is rounded to 11 bits where it is
// written, and they find nothing to cut. This keeps the range of F32;
// "narrow" checks that of F16. A broken value stays as it is, so that it still shows.
static inline float fit(float x, bool cut) {
    uint v = as_type<uint>(x);
    if (!cut || (v & 0x7f800000u) == 0x7f800000u) return x;
    return as_type<float>((v + 0xfffu + (v >> 13 & 1u)) & 0xffffe000u);
}

// F16 holds the 11 bits of a rounded row; only values below 2^-14 lose some. A
// value that is too large sets the flag of its row, and the window is repeated with
// F32.
static inline half narrow(float x, device atomic_uint *broken, uint row) {
    if (!(abs(x) < 65520.0f)) atomic_store_explicit(broken + row, 1u, memory_order_relaxed);
    return half(x);
}

// "cut" & 2: the products read F16.
static inline void put(device float *out, uint at, float x, uint cut, device atomic_uint *broken, uint row) {
    x = fit(x, cut);
    if (cut & 2) reinterpret_cast<device half *>(out)[at] = narrow(x, broken, row);
    else out[at] = x;
}

static inline float group_sum(float part, threadgroup float *cells, uint tid) {
    float s = simd_sum(part);
    if ((tid & 31) == 0) cells[tid / 32] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = simd_sum((tid & 31) < 8 ? cells[tid & 31] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// a & 1: first add the pending branch to the streams. a & 2: normalize. The
// normalized rows are in the order of the streams, for q4_low. a & 4: there is a
// branch before the pending one that was never written to the streams. a & 8:
// do not write them now either. b: cut.
kernel void q4_streams(constant Params &p [[buffer(0)]],
                       device const float *x [[buffer(1)]], device const float *coeff [[buffer(2)]],
                       device const float *branch [[buffer(3)]], device const float *w [[buffer(4)]],
                       device float *out [[buffer(5)]], device float *norm [[buffer(6)]],
                       device atomic_uint *broken [[buffer(7)]], device const float *held_coeff [[buffer(8)]],
                       device const float *held [[buffer(9)]], uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float cells[8];
    uint at = (g.y * 4 + g.x) * 2048 + tid;
    float v[8], sum = 0;
    float scale = (p.a & 1) ? coeff[g.y * 4 + g.x] : 0.0f;
    float first = (p.a & 4) ? held_coeff[g.y * 4 + g.x] : 0.0f;
    for (uint j = 0; j < 8; ++j) {
        {
            // In this order, as if the streams had been written in between.
            #pragma METAL fp math_mode(safe)
            v[j] = x[at + j * 256];
            if (p.a & 4) v[j] = fma(first, held[g.y * 2048 + tid + j * 256], v[j]);
            if (p.a & 1) v[j] = fma(scale, branch[g.y * 2048 + tid + j * 256], v[j]);
        }
        if ((p.a & 9) == 1) out[at + j * 256] = v[j];
        sum += v[j] * v[j];
    }
    if (!(p.a & 2)) return;
    float inv = rsqrt(group_sum(sum, cells, tid) / 2048.0f + 1e-6f);
    for (uint j = 0; j < 8; ++j)
        put(norm, (g.x * p.rows + g.y) * 2048 + tid + j * 256, v[j] * inv * w[g.x * 2048 + tid + j * 256], p.b, broken, g.y);
}

// What q4_streams_steered does, in this order.
constant uint EXPERTS = 1, MIXER = 2, NORM = 4, WRITE = 8;

// The compiler must not join two of these: they would round differently.
static inline float added(float x, float scale, float branch) {
    #pragma METAL fp math_mode(safe)
    return fma(scale, branch, x);
}

// Normalize one stream of one row: eight values per thread in 256 threads. The
// order of the sum and the products is fixed: left to the compiler, two kernels
// round a few of a million values differently. q4_streams still leaves it, and
// got the same bits on an M5.
static inline void normalize_stream(thread const float *v, device const float *w, device float *norm, uint at, uint cut,
                                    threadgroup float *cells, device atomic_uint *broken, uint row, uint tid) {
    #pragma METAL fp math_mode(safe)
    float sum = 0;
    for (uint j = 0; j < 8; ++j) sum = fma(v[j], v[j], sum);
    const float inv = metal::fast::rsqrt(group_sum(sum, cells, tid) / 2048.0f + 1e-6f);
    for (uint j = 0; j < 8; ++j) put(norm, at + tid + j * 256, (v[j] * inv) * w[tid + j * 256], cut, broken, row);
}

// A number of a branch, which long windows keep as F16.
static inline float of(device const float *x, uint at, bool narrow) {
    return narrow ? float(reinterpret_cast<device const half *>(x)[at]) : x[at];
}

// q4_streams for a window of many rows: one threadgroup has a whole row, so that
// what is added to its four streams is read once. b: also 4 if "branch" is F16, 8 if
// "held" is.
kernel void q4_streams_wide(constant Params &p [[buffer(0)]],
                            device const float *x [[buffer(1)]], device const float *coeff [[buffer(2)]],
                            device const float *branch [[buffer(3)]], device const float *w [[buffer(4)]],
                            device float *out [[buffer(5)]], device float *norm [[buffer(6)]],
                            device atomic_uint *broken [[buffer(7)]], device const float *held_coeff [[buffer(8)]],
                            device const float *held [[buffer(9)]], uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float cells[8];
    float before[8], now[8];
    for (uint j = 0; j < 8; ++j) {
        if (p.a & 4) before[j] = of(held, row * 2048 + tid + j * 256, p.b & 8);
        if (p.a & 1) now[j] = of(branch, row * 2048 + tid + j * 256, p.b & 4);
    }
    for (uint s = 0; s < 4; ++s) {
        const uint at = (row * 4 + s) * 2048 + tid;
        float v[8];
        for (uint j = 0; j < 8; ++j) {
            v[j] = x[at + j * 256];
            if (p.a & 4) v[j] = added(v[j], held_coeff[row * 4 + s], before[j]);
            if (p.a & 1) v[j] = added(v[j], coeff[row * 4 + s], now[j]);
            if ((p.a & 9) == 1) out[at + j * 256] = v[j];
        }
        if (p.a & 2)
            normalize_stream(v, w + s * 2048, norm, (s * p.rows + row) * 2048, p.b & 3, cells, broken, row, tid);
    }
}

// q4_streams with the steering of glp_projection_coeff_f32 and _apply_f32, for
// one direction over the four streams, between the experts' branch and the
// mixer's. So the streams are read and written once. One threadgroup has a
// whole row. Its flags are its own. b: also 4 if "branch" is F16, 8 if "mixer" is.
// c: no negative coefficient.
kernel void q4_streams_steered(constant Params &p [[buffer(0)]],
                       device const float *x [[buffer(1)]], device const float *coeff [[buffer(2)]],
                       device const float *branch [[buffer(3)]], device const float *w [[buffer(4)]],
                       device float *out [[buffer(5)]], device float *norm [[buffer(6)]],
                       device atomic_uint *broken [[buffer(7)]], device const float *mixer_coeff [[buffer(8)]],
                       device const float *mixer [[buffer(9)]], device const float *probe [[buffer(10)]],
                       device const float *bias [[buffer(11)]], device const float *strength [[buffer(12)]],
                       device const float *direction [[buffer(13)]], uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float cells[8];
    float v[32];
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 32; ++k) v[k] = x[row * 8192 + tid + k * 256];
    if (p.a & EXPERTS) {
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 32; ++k) v[k] = added(v[k], coeff[row * 4 + k / 8], of(branch, row * 2048 + tid + k % 8 * 256, p.b & 4));
    }
    if (strength[0] != 0.0f) {
        #pragma METAL fp math_mode(safe)
        float y = 0;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 32; ++k) y = fma(v[k], probe[tid + k * 256], y);
        y = simd_sum(y);
        if (lane == 0) cells[sg] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        y = 0;
        for (uint i = 0; i < 8; ++i) y += cells[i];
        y -= bias[0];
        if (p.c) y = max(y, 0.0f);
        y *= strength[0];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 32; ++k) {
            const float update = fma(y, direction[tid + k * 256], 0.0f);
            v[k] -= update;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.a & MIXER) {
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 32; ++k) v[k] = added(v[k], mixer_coeff[row * 4 + k / 8], of(mixer, row * 2048 + tid + k % 8 * 256, p.b & 8));
    }
    if (p.a & WRITE) {
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 32; ++k) out[row * 8192 + tid + k * 256] = v[k];
    }
    if (!(p.a & NORM)) return;
    for (uint s = 0; s < 4; ++s)
        normalize_stream(v + s * 8, w + s * 2048, norm, (s * p.rows + row) * 2048, p.b & 3, cells, broken, row, tid);
}

// Add the products of the four streams. a: 260 with the four injection rows,
// 256 without. b: cut.
kernel void q4_low(constant Params &p [[buffer(0)]], device const float *x [[buffer(1)]],
                   device float *low [[buffer(2)]], device float *coeff [[buffer(3)]],
                   device atomic_uint *broken [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
    float z = 0;
    for (uint s = 0; s < 4; ++s) z += x[(s * p.rows + i.y) * p.a + i.x];
    z *= 0.25f;
    if (i.x < 256) put(low, i.y * 256 + i.x, silu(z), p.b, broken, i.y);
    else coeff[i.y * 4 + i.x - 256] = 2.0f * logistic(z);
}

// a: cut, and 4 if nobody reads the F32 rows. With F16 the rows go to "halves" as
// well. b: "norm" is F16.
kernel void q4_mix(constant Params &p [[buffer(0)]],
                   device const float *up [[buffer(1)]], device const float *norm [[buffer(2)]],
                   device float *out [[buffer(3)]], device half *halves [[buffer(4)]],
                   device atomic_uint *broken [[buffer(5)]], uint2 i [[thread_position_in_grid]]) {
    float sum = 0;
    for (uint s = 0; s < 4; ++s) {
        uint at = (s * p.rows + i.y) * 2048 + i.x;
        float v = p.b ? float(reinterpret_cast<device const half *>(norm)[at]) : norm[at];
        sum += logistic(up[(i.y * 4 + s) * 2048 + i.x]) * v;
    }
    sum = fit(sum * 0.25f, p.a & 3);
    if (!(p.a & 4)) out[i.y * 2048 + i.x] = sum;
    if (p.a & 2) halves[i.y * 2048 + i.x] = narrow(sum, broken, i.y);
}

// Set the flag of every row whose streams hold a NaN or an infinity, for what
// "narrow" does not see: mlx-native rounds the experts' gate to F16 itself.
kernel void q4_broken(device const uint *x [[buffer(1)]], device atomic_uint *flags [[buffer(2)]],
                      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    bool broken = false;
    for (uint j = 0; j < 8192; j += 256) broken |= (x[row * 8192 + j + tid] & 0x7f800000u) == 0x7f800000u;
    if (broken) atomic_store_explicit(&flags[row], 1u, memory_order_relaxed);
}

// Long windows keep what passes from step to step as F16 (T), as the steps read
// and write more than memory delivers in the time. A number that is too large
// for that breaks its row, and the window is repeated with F32.
static inline void keep(device float *to, float x, device atomic_uint *, uint) { *to = x; }
static inline void keep(device half *to, float x, device atomic_uint *broken, uint row) { *to = narrow(x, broken, row); }

// a: keep the tail after every row, not only after the last. b: has history.
template <typename T>
kernel void q4_conv(constant Params &p [[buffer(0)]], device const T *x [[buffer(1)]],
                    device const float *w [[buffer(2)]], device const float *history [[buffer(3)]],
                    device float *tails [[buffer(4)]], device T *out [[buffer(5)]],
                    device atomic_uint *broken [[buffer(6)]], uint2 i [[thread_position_in_grid]]) {
    int t = int(i.y);
    float y = 0;
    float v[4];
    for (int k = 0; k < 4; ++k) {
        int r = t - 3 + k;
        v[k] = r >= 0 ? float(x[r * 12288 + i.x]) : p.b ? history[i.x * 4 + 4 + r] : 0.0f;
        y += v[k] * w[i.x * 4 + k];
    }
    keep(out + t * 8192 + i.x, silu(y), broken, t);
    if (p.a || uint(t) + 1 == p.rows) {
        ulong at = (p.a ? ulong(t) * 32768 : 0) + i.x * 4;
        for (uint k = 0; k < 4; ++k) tails[at + k] = v[k];
    }
}
template [[host_name("q4_conv")]] kernel decltype(q4_conv<float>) q4_conv<float>;
template [[host_name("q4_conv_half")]] kernel decltype(q4_conv<half>) q4_conv<half>;

// x: 32 betas, then 32 alphas. The file stores a = -exp(A_log).
kernel void q4_decay(device const float *x [[buffer(1)]], device const float *a_file [[buffer(2)]],
                     device const float *bias [[buffer(3)]], device float *decay [[buffer(4)]],
                     device float *beta [[buffer(5)]], uint2 i [[thread_position_in_grid]]) {
    uint at = i.y * 32 + i.x;
    float a = x[i.y * 64 + 32 + i.x] + bias[i.x];
    float v = precise::exp(-abs(a));
    float u = 1.0f + v;
    float soft = a > 20.0f ? a : max(a, 0.0f) + (u == 1.0f ? v : precise::log(u) * (v / (u - 1.0f)));
    decay[at] = precise::exp(a_file[i.x] * soft);
    beta[at] = logistic(x[i.y * 64 + i.x]);
}

// One SIMD group owns four value columns of one head. Value heads are in the
// order of the file: head h uses key head h % 16. a: only the state is wanted.
// b: has a state.
template <typename T>
kernel void q4_scan(constant Params &p [[buffer(0)]], device const T *qkv [[buffer(1)]],
                    device const float *decay [[buffer(2)]], device const float *beta [[buffer(3)]],
                    device const packed_float4 *initial [[buffer(4)]],
                    device packed_float4 *state [[buffer(5)]], device T *out [[buffer(6)]],
                    device atomic_uint *broken [[buffer(7)]],
                    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint head = g.y, col = g.x * 4 + sg;
    uint base = (head * 128 + lane * 4) * 32 + col;
    float4 s[4];
    for (uint i = 0; i < 4; ++i) s[i] = p.b ? float4(initial[base + i * 32]) : 0.0f;
    for (uint t = 0; t < p.rows; ++t) {
        uint row = t * 8192, dst = (t * 32 + head) * 128 + col * 4;
        uint qi = row + (head % 16) * 128 + lane * 4, vi = row + 4096 + head * 128 + col * 4;
        float4 q = float4(qkv[qi], qkv[qi + 1], qkv[qi + 2], qkv[qi + 3]);
        float4 k = float4(qkv[qi + 2048], qkv[qi + 2049], qkv[qi + 2050], qkv[qi + 2051]);
        float4 v = float4(qkv[vi], qkv[vi + 1], qkv[vi + 2], qkv[vi + 3]);
        float2 n = rsqrt(simd_sum(float2(dot(q, q), dot(k, k))) + 1e-6f);
        q *= n.x * 0.08838834764831845f;
        k *= n.y;
        float d = decay[t * 32 + head];
        float4 pred = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            s[i] *= d;
            pred += k[i] * s[i];
        }
        float4 delta = (v - simd_sum(pred)) * beta[t * 32 + head];
        float4 y = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            s[i] += k[i] * delta;
            y += q[i] * s[i];
        }
        y = simd_sum(y);
        if (lane == 0 && !p.a) for (uint j = 0; j < 4; ++j) keep(out + dst + j, y[j], broken, t);
    }
    for (uint i = 0; i < 4; ++i) state[base + i * 32] = packed_float4(s[i]);
}
template [[host_name("q4_scan")]] kernel decltype(q4_scan<float>) q4_scan<float>;
template [[host_name("q4_scan_half")]] kernel decltype(q4_scan<half>) q4_scan<half>;

// q4_scan for many rows. It gave the same bits on the GPUs tested (M5), which
// the compiler does not promise. A lane holds 16 key dimensions of
// one value column, so that a sum over 128 dimensions takes three exchanges
// between lanes, not five for each of four columns. simd_sum adds lanes 0+1,
// 2+3, then pairs of pairs; the same tree is kept here, its first half inside
// the lane. The four SIMD groups share what STEPS steps need and read it for
// the next ones while the present ones run, so that no step waits for memory.
// "qkv" comes from q4_conv_wide: queries and keys are normalized already.
#define LOOP _Pragma("clang loop unroll(full)")
template <typename T>
kernel void q4_scan_wide(constant Params &p [[buffer(0)]], device const T *qkv [[buffer(1)]],
                         device const float *decay [[buffer(2)]], device const float *beta [[buffer(3)]],
                         device const float *initial [[buffer(4)]], device float *state [[buffer(5)]],
                         device T *out [[buffer(6)]], device atomic_uint *broken [[buffer(7)]],
                         uint2 g [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint GROUPS = 4, STEPS = 8, OWN = STEPS / GROUPS;
    threadgroup float ks[STEPS][8][4][4], qs[STEPS][8][4][4], vs[STEPS][32], ds[STEPS], bs[STEPS];
    const uint head = g.y, seg = lane % 8, col = (g.x * GROUPS + sg) * 4 + lane / 8;
    float4 s[4], nq[OWN], nk[OWN];
    float nv[OWN], nd[OWN], nb[OWN];
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 4; ++j)
        s[i][j] = p.b ? initial[(head * 128 + (seg * 4 + j) * 4 + i) * 128 + col] : 0.0f;
    auto fetch = [&](uint t0) {
        LOOP for (uint o = 0; o < OWN; ++o) {
            const uint r = sg + o * GROUPS;
            if (t0 + r >= p.rows) continue;
            const uint at = (t0 + r) * 8192 + (head % 16) * 128 + lane * 4;
            nq[o] = float4(qkv[at], qkv[at + 1], qkv[at + 2], qkv[at + 3]);
            nk[o] = float4(qkv[at + 2048], qkv[at + 2049], qkv[at + 2050], qkv[at + 2051]);
            nv[o] = qkv[(t0 + r) * 8192 + 4096 + head * 128 + col / 32 * 32 + lane];
            nd[o] = decay[(t0 + r) * 32 + head];
            nb[o] = beta[(t0 + r) * 32 + head];
        }
    };
    fetch(0);
    for (uint t0 = 0; t0 < p.rows; t0 += STEPS) {
        const uint n = min(STEPS, p.rows - t0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        LOOP for (uint o = 0; o < OWN; ++o) {
            const uint r = sg + o * GROUPS;
            if (r >= n) continue;
            vs[r][lane] = nv[o];
            if (lane == 0) {
                ds[r] = nd[o];
                bs[r] = nb[o];
            }
            LOOP for (uint i = 0; i < 4; ++i) {
                qs[r][lane / 4][i][lane % 4] = nq[o][i];
                ks[r][lane / 4][i][lane % 4] = nk[o][i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fetch(t0 + STEPS);
        float y[8] = {};
        LOOP for (uint r = 0; r < STEPS; ++r) {
            if (r < n) {
                #pragma METAL fp math_mode(safe)
                const float d = ds[r], b = bs[r];
                float4 k[4], q[4];
                LOOP for (uint i = 0; i < 4; ++i) {
                    k[i] = *reinterpret_cast<threadgroup const float4 *>(&ks[r][seg][i][0]);
                    q[i] = *reinterpret_cast<threadgroup const float4 *>(&qs[r][seg][i][0]);
                }
                LOOP for (uint i = 0; i < 4; ++i) s[i] *= d;
                float4 pred = k[0] * s[0];
                LOOP for (uint i = 1; i < 4; ++i) pred = fma(k[i], s[i], pred);
                float2 h = pred.xz + pred.yw;
                float v = h.x + h.y;
                v += simd_shuffle_xor(v, 1);
                v += simd_shuffle_xor(v, 2);
                v += simd_shuffle_xor(v, 4);
                const float delta = vs[r][col % 32] - v;
                LOOP for (uint i = 0; i < 4; ++i) s[i] = fma(k[i] * b, float4(delta), s[i]);
                float4 z = q[0] * s[0];
                LOOP for (uint i = 1; i < 4; ++i) z = fma(q[i], s[i], z);
                h = z.xz + z.yw;
                y[r % 8] = h.x + h.y;
            }
            if (r % 8 == 7) {
                // Eight steps are added up together; lane "seg" ends with one of them.
                float a[4], c[2];
                const bool b0 = seg & 1, b1 = seg & 2, b2 = seg & 4;
                LOOP for (uint i = 0; i < 4; ++i) a[i] = (b0 ? y[i + 4] : y[i]) + simd_shuffle_xor(b0 ? y[i] : y[i + 4], 1);
                LOOP for (uint i = 0; i < 2; ++i) c[i] = (b1 ? a[i + 2] : a[i]) + simd_shuffle_xor(b1 ? a[i] : a[i + 2], 2);
                const float e = (b2 ? c[1] : c[0]) + simd_shuffle_xor(b2 ? c[0] : c[1], 4);
                const uint step = r - 7 + 4 * b0 + 2 * b1 + b2;
                if (step < n && !p.a) keep(out + ((t0 + step) * 32 + head) * 128 + col, e, broken, t0 + step);
            }
        }
    }
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 4; ++j)
        state[(head * 128 + (seg * 4 + j) * 4 + i) * 128 + col] = s[i][j];
}
template [[host_name("q4_scan_wide")]] kernel decltype(q4_scan_wide<float>) q4_scan_wide<float>;
template [[host_name("q4_scan_wide_half")]] kernel decltype(q4_scan_wide<half>) q4_scan_wide<half>;

// q4_conv for a span that q4_scan_wide reads. Queries and keys are normalized here,
// once, and not by each of the eight threadgroups that read them. One threadgroup
// has a row, and a SIMD group 128 columns at a time: one head. The bits are those
// of q4_scan.
template <typename T>
kernel void q4_conv_wide(constant Params &p [[buffer(0)]], device const T *x [[buffer(1)]],
                    device const float *w [[buffer(2)]], device const float *history [[buffer(3)]],
                    device float *tails [[buffer(4)]], device T *out [[buffer(5)]],
                    device atomic_uint *broken [[buffer(6)]],
                    uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const int t = int(row);
    const bool last = row + 1 == p.rows;
    for (uint part = sg; part < 64; part += 8) {
        float4 y;
        LOOP for (uint j = 0; j < 4; ++j) {
            const uint c = part * 128 + lane * 4 + j;
            float sum = 0, v[4];
            LOOP for (int k = 0; k < 4; ++k) {
                const int r = t - 3 + k;
                v[k] = r >= 0 ? float(x[r * 12288 + c]) : p.b ? history[c * 4 + 4 + r] : 0.0f;
                sum += v[k] * w[c * 4 + k];
            }
            y[j] = silu(sum);
            if (last) for (uint k = 0; k < 4; ++k) tails[c * 4 + k] = v[k];
        }
        if (part < 32) {
            const float m = rsqrt(simd_sum(dot(y, y)) + 1e-6f);
            y *= part < 16 ? m * 0.08838834764831845f : m;
        }
        if (is_same_v<T, half> && !all(abs(y) < 65520.0f)) atomic_store_explicit(broken + row, 1u, memory_order_relaxed);
        *reinterpret_cast<device vec<T, 4> *>(out + row * 8192 + part * 128 + lane * 4) = vec<T, 4>(y);
    }
}
template [[host_name("q4_conv_wide")]] kernel decltype(q4_conv_wide<float>) q4_conv_wide<float>;
template [[host_name("q4_conv_wide_half")]] kernel decltype(q4_conv_wide<half>) q4_conv_wide<half>;

// Below every score. The compiler may assume that nothing is infinite, and
// differences of this stay finite.
constant float LOWEST = -FLT_MAX / 4;

// a: cut.
template <typename T>
kernel void q4_delta_out(constant Params &p [[buffer(0)]], device const T *x [[buffer(1)]], device const T *qkvz [[buffer(2)]],
                         device const float *w [[buffer(3)]], device float *out [[buffer(4)]],
                         device atomic_uint *broken [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    uint row = i / 1024, head = (i / 32) % 32, lane = i % 32;
    uint src = (row * 32 + head) * 128 + lane, z = row * 12288 + 8192 + head * 128 + lane;
    float4 v = float4(x[src], x[src + 32], x[src + 64], x[src + 96]);
    v *= rsqrt(simd_sum(dot(v, v)) / 128.0f + 1e-6f);
    for (uint j = 0; j < 4; ++j)
        put(out, src + j * 32, v[j] * w[lane + j * 32] * logistic(float(qkvz[z + j * 32])), p.a, broken, row);
}
template [[host_name("q4_delta_out")]] kernel decltype(q4_delta_out<float>) q4_delta_out<float>;
template [[host_name("q4_delta_out_half")]] kernel decltype(q4_delta_out<half>) q4_delta_out<half>;

// USED in forward.rs.
constant uint MOST_USED = 64;

// Eight best experts per row; equal probabilities go to the lower ID. The
// 257th logit scales the shared expert. A row without eight numbers is broken
// (see q4_broken): it still takes eight different experts, because the lists of
// rows per expert have no room for the same one twice.
kernel void q4_route(device const float *logits [[buffer(1)]], device uint *ids [[buffer(2)]],
                     device float *weights [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint row = i / 32, lane = i % 32;
    float v[8];
    float best = LOWEST;
    for (uint j = 0; j < 8; ++j) {
        v[j] = logits[row * 257 + j * 32 + lane];
        best = max(best, v[j]);
    }
    best = simd_max(best);
    for (uint j = 0; j < 8; ++j) v[j] = exp(v[j] - best);
    float top[8];
    float sum = 0;
    bool broken = false;
    for (uint r = 0; r < 8; ++r) {
        float m = -1;
        uint at = 0;
        for (uint j = 0; j < 8; ++j) if (v[j] > m) { m = v[j]; at = j; }
        float peak = simd_max(m);
        uint id = simd_min(m == peak ? at * 32 + lane : 0xffffu);
        if (id == at * 32 + lane) v[at] = -1;
        broken |= peak < 0 || id > 255;
        top[r] = peak;
        sum += peak;
        if (lane == 0) ids[row * 8 + r] = id;
    }
    if (lane == 0) for (uint r = 0; r < 8; ++r) {
        if (broken) ids[row * 8 + r] = r;
        weights[row * 8 + r] = broken ? as_type<float>(0x7fc00000u) : top[r] / sum;
    }
}

// The same for fewer experts, a of them. The logit of the shared expert goes
// to its place among 257 in "all", where the kernels after this one read it.
kernel void q4_route_few(constant Params &p [[buffer(0)]], device const float *logits [[buffer(1)]],
                         device uint *ids [[buffer(2)]], device float *weights [[buffer(3)]],
                         device float *all [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint row = i / 32, lane = i % 32;
    logits += row * (p.a + 1);
    float v[8];
    float best = LOWEST;
    for (uint j = 0; j < 8; ++j) {
        const uint id = j * 32 + lane;
        v[j] = id < p.a ? logits[id] : LOWEST;
        best = max(best, v[j]);
    }
    best = simd_max(best);
    for (uint j = 0; j < 8; ++j) v[j] = j * 32 + lane < p.a ? exp(v[j] - best) : -1.0f;
    float top[8];
    float sum = 0;
    bool broken = false;
    for (uint r = 0; r < 8; ++r) {
        float m = -1;
        uint at = 0;
        for (uint j = 0; j < 8; ++j) if (v[j] > m) { m = v[j]; at = j; }
        float peak = simd_max(m);
        uint id = simd_min(m == peak ? at * 32 + lane : 0xffffu);
        if (id == at * 32 + lane) v[at] = -1;
        broken |= peak < 0 || id >= p.a;
        top[r] = peak;
        sum += peak;
        if (lane == 0) ids[row * 8 + r] = id;
    }
    if (lane != 0) return;
    for (uint r = 0; r < 8; ++r) {
        if (broken) ids[row * 8 + r] = r;
        weights[row * 8 + r] = broken ? as_type<float>(0x7fc00000u) : top[r] / sum;
    }
    all[row * 257 + 256] = logits[p.a];
}

// The same for models that use another number of experts than eight: b of a.
// They come in groups of eight, one group of all rows after the other. The
// places after b take the next best experts, so that no expert is there twice,
// with weight 0; q4_clear removes what they compute.
kernel void q4_route_used(constant Params &p [[buffer(0)]], device const float *logits [[buffer(1)]],
                          device uint *ids [[buffer(2)]], device float *weights [[buffer(3)]],
                          device float *all [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint row = i / 32, lane = i % 32, places = (p.b + 7) / 8 * 8;
    logits += row * (p.a + 1);
    float v[8];
    float best = LOWEST;
    for (uint j = 0; j < 8; ++j) {
        const uint id = j * 32 + lane;
        v[j] = id < p.a ? logits[id] : LOWEST;
        best = max(best, v[j]);
    }
    best = simd_max(best);
    for (uint j = 0; j < 8; ++j) v[j] = j * 32 + lane < p.a ? exp(v[j] - best) : -1.0f;
    float top[MOST_USED];
    float sum = 0;
    bool broken = false;
    for (uint r = 0; r < places; ++r) {
        float m = -1;
        uint at = 0;
        for (uint j = 0; j < 8; ++j) if (v[j] > m) { m = v[j]; at = j; }
        float peak = simd_max(m);
        uint id = simd_min(m == peak ? at * 32 + lane : 0xffffu);
        if (id == at * 32 + lane) v[at] = -1;
        broken |= peak < 0 || id >= p.a;
        top[r] = r < p.b ? peak : 0.0f;
        sum += top[r];
        if (lane == 0) ids[(r / 8 * p.rows + row) * 8 + r % 8] = id;
    }
    if (lane != 0) return;
    for (uint r = 0; r < places; ++r) {
        const uint at = (r / 8 * p.rows + row) * 8 + r % 8;
        if (broken) ids[at] = r;
        weights[at] = broken ? as_type<float>(0x7fc00000u) : top[r] / sum;
    }
    all[row * 257 + 256] = logits[p.a];
}

// Nothing from the places after the first a of a group of eight. Halves (c), or
// floats as two of them. Of halves, only the places before tell of a number
// that was too large.
kernel void q4_clear(constant Params &p [[buffer(0)]], device ushort *x [[buffer(1)]],
                     device atomic_uint *broken [[buffer(2)]], uint2 i [[thread_position_in_grid]]) {
    device ushort &v = x[i.y * p.b + i.x];
    if (i.y % 8 >= p.a) v = 0;
    else if (p.c && (v & 0x7c00) == 0x7c00) atomic_store_explicit(&broken[i.y / 8], 1u, memory_order_relaxed);
}

// a: from one row to the next of gate and up, which can be halves of one. b: cut.
// c: numbers in a row.
kernel void q4_swiglu(constant Params &p [[buffer(0)]], device const float *gate [[buffer(1)]],
                      device const float *up [[buffer(2)]], device float *out [[buffer(3)]],
                      device atomic_uint *broken [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
    put(out, i.y * p.c + i.x, silu(gate[i.y * p.a + i.x]) * up[i.y * p.a + i.x], p.b, broken, i.y);
}

// The same for the experts, eight rows per token, where the down product reads
// its rows as F16.
kernel void q4_swiglu_experts(device const float *gate [[buffer(1)]], device const float *up [[buffer(2)]],
                              device half *out [[buffer(3)]], device atomic_uint *broken [[buffer(4)]],
                              uint2 i [[thread_position_in_grid]]) {
    const uint at = i.y * 512 + i.x;
    out[at] = narrow(silu(gate[at]) * up[at], broken, i.y / 8);
}

// A thread takes four columns. ROUND: "down" is F32, but the longer windows of this
// model have it as F16, and a row must not depend on how its prompt was cut.
template <typename T, typename OUT, bool ROUND>
kernel void q4_sum(device const T *down [[buffer(1)]], device const float *weights [[buffer(2)]],
                   device const float *shared [[buffer(3)]], device const float *logits [[buffer(4)]],
                   device OUT *out [[buffer(5)]], device atomic_uint *broken [[buffer(6)]],
                   uint2 i [[thread_position_in_grid]]) {
    const uint at = i.y * 2048 + i.x * 4;
    float4 sum = logistic(logits[i.y * 257 + 256]) * *reinterpret_cast<device const float4 *>(shared + at);
    LOOP for (uint r = i.y * 8; r < i.y * 8 + 8; ++r)
    {
        const vec<T, 4> v = *reinterpret_cast<device const vec<T, 4> *>(down + r * 2048 + i.x * 4);
        sum += weights[r] * (ROUND ? float4(half4(v)) : float4(v));
    }
    if (is_same_v<OUT, half> && !all(abs(sum) < 65520.0f)) atomic_store_explicit(broken + i.y, 1u, memory_order_relaxed);
    *reinterpret_cast<device vec<OUT, 4> *>(out + at) = vec<OUT, 4>(sum);
}
template [[host_name("q4_sum")]] kernel decltype(q4_sum<float, float, false>) q4_sum<float, float, false>;
template [[host_name("q4_sum_to_half")]] kernel decltype(q4_sum<float, half, false>) q4_sum<float, half, false>;
template [[host_name("q4_sum_round")]] kernel decltype(q4_sum<float, float, true>) q4_sum<float, float, true>;
template [[host_name("q4_sum_round_to_half")]] kernel decltype(q4_sum<float, half, true>) q4_sum<float, half, true>;
template [[host_name("q4_sum_half")]] kernel decltype(q4_sum<half, float, false>) q4_sum<half, float, false>;
template [[host_name("q4_sum_half_to_half")]] kernel decltype(q4_sum<half, half, false>) q4_sum<half, half, false>;

// Per row 25 SIMD groups: 16 query heads, 2 key heads, 2 value heads, the 4
// index queries, and the raw index key with its phases. a: first row in the
// banks. b: rows of the open block before this window. c: store the query as
// BF16, the eight heads of a key head together.
template <typename T>
kernel void q4_heads(constant Params &p [[buffer(0)]], device const T *x [[buffer(1)]],
                     device const float *index [[buffer(4)]], device const float *qn [[buffer(5)]],
                     device const float *kn [[buffer(6)]], device const float *in [[buffer(7)]],
                     device const bfloat *phase [[buffer(8)]], device float *query [[buffer(9)]],
                     device bfloat *keys [[buffer(10)]], device bfloat *values [[buffer(11)]],
                     device float *iq [[buffer(12)]], device bfloat *raw [[buffer(13)]],
                     uint t [[threadgroup_position_in_grid]], uint h [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    float c = float(phase[t * 128 + lane]), s = float(phase[t * 128 + 64 + lane]);
    device const T *q = x + t * 9216, *k = q + 8192, *v = q + 8704;
    if (h < 18 || (h >= 20 && h < 24)) {
        uint n = h < 18 ? 8 : 4;
        device const T *y = h < 16 ? q + h * 512 : k + (h - 16) * 256;
        device const float *ix = index + t * 640 + (h - 20) * 128;
        device const float *w = h < 16 ? qn : h < 18 ? kn : in;
        float z[8], sum = 0;
        for (uint i = 0; i < n; ++i) { z[i] = h < 18 ? float(y[i * 32 + lane]) : ix[i * 32 + lane]; sum += z[i] * z[i]; }
        float inv = rsqrt(simd_sum(sum) / float(n * 32) + 1e-6f);
        for (uint i = 0; i < n; ++i) z[i] *= inv * w[i * 32 + lane];
        float a = z[0] * c - z[1] * s;
        z[1] = z[1] * c + z[0] * s;
        z[0] = a;
        for (uint i = 0; i < n; ++i) {
            uint j = i * 32 + lane;
            if (h < 16 && p.c)
                reinterpret_cast<device bfloat *>(query)[((h / 8 * p.rows + t) * 8 + h % 8) * 256 + j] = bfloat(z[i]);
            else if (h < 16) query[(t * 16 + h) * 256 + j] = z[i];
            else if (h < 18) keys[ulong(p.a + t) * 512 + (h - 16) * 256 + j] = bfloat(z[i]);
            else iq[(t * 4 + h - 20) * 128 + j] = z[i];
        }
    } else if (h < 20) {
        for (uint j = (h - 18) * 256 + lane; j < (h - 17) * 256; j += 32)
            values[ulong(p.a + t) * 512 + j] = bfloat(float(v[j]));
    } else {
        for (uint j = lane; j < 128; j += 32) {
            raw[(p.b + t) * 256 + j] = bfloat(index[t * 640 + 512 + j]);
            raw[(p.b + t) * 256 + 128 + j] = phase[t * 128 + j];
        }
    }
}
template [[host_name("q4_heads")]] kernel decltype(q4_heads<float>) q4_heads<float>;
template [[host_name("q4_heads_half")]] kernel decltype(q4_heads<half>) q4_heads<half>;

// Blocks that this window completes. a: the first one.
kernel void q4_pool(constant Params &p [[buffer(0)]], device const bfloat *raw [[buffer(1)]],
                    device const float *w [[buffer(2)]], device bfloat *pools [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    uint g = i / 32, lane = i % 32;
    device const bfloat *r = raw + g * 1024 + lane;
    float z[4], sum = 0;
    for (uint j = 0; j < 4; ++j) {
        z[j] = 0.25f * (float(r[j * 32]) + float(r[256 + j * 32]) + float(r[512 + j * 32]) + float(r[768 + j * 32]));
        sum += z[j] * z[j];
    }
    float inv = rsqrt(simd_sum(sum) / 128.0f + 1e-6f);
    for (uint j = 0; j < 4; ++j) z[j] *= inv * w[j * 32 + lane];
    float c = float(r[128]), s = float(r[192]);
    device bfloat *out = pools + ulong(p.a + g) * 128 + lane;
    out[0] = bfloat(z[0] * c - z[1] * s);
    out[32] = bfloat(z[1] * c + z[0] * s);
    out[64] = bfloat(z[2]);
    out[96] = bfloat(z[3]);
}

// The inputs of q4_score_tensor.
kernel void q4_half_query(device const float *x [[buffer(1)]], device half *y [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    y[i] = half(x[i]);
}

kernel void q4_half_pools(device const bfloat *x [[buffer(1)]], device half *y [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    y[i] = half(float(x[i]));
}

// a: committed rows. b: width of the score sheet.
kernel void q4_score(constant Params &p [[buffer(0)]], device const float *q [[buffer(1)]],
                     device const bfloat *pools [[buffer(2)]], device float *scores [[buffer(3)]],
                     uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint block = g.x * 8 + sg;
    if (block >= (p.a + g.y + 1) / 4) return;
    device const bfloat *k = pools + ulong(block) * 128 + lane;
    device const float *x = q + g.y * 512 + lane;
    float4 key = float4(float(k[0]), float(k[32]), float(k[64]), float(k[96]));
    float4 dots;
    for (uint h = 0; h < 4; ++h)
        dots[h] = dot(key, float4(x[h * 128], x[h * 128 + 32], x[h * 128 + 64], x[h * 128 + 96]));
    dots = max(simd_sum(dots), 0.0f);
    if (lane == 0) scores[ulong(g.y) * p.b + block] = dots.x + dots.y + dots.z + dots.w;
}

// The 512 best complete blocks in ascending order; a tie at the cutoff goes
// to the lower block. Four radix passes over nonnegative F32 scores. SIMD
// groups add up the counts: loops of one thread took most of the time.
kernel void q4_select(constant Params &p [[buffer(0)]], device const float *scores [[buffer(1)]],
                      device uint *out [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint n = (p.a + row + 1) / 4;
    device const uint *s = reinterpret_cast<device const uint *>(scores) + ulong(row) * p.b;
    device uint *dst = out + row * 512;
    if (n <= 512) {
        for (uint i = tid; i < n; i += threads) dst[i] = i;
        return;
    }
    threadgroup atomic_uint hist[256];
    threadgroup uint next[2];
    threadgroup uint2 sums[32];
    uint cutoff = 0, remaining = 512, mask = 0;
    uint first = ulong(tid) * n / threads, end = ulong(tid + 1) * n / threads;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = first; i < end; ++i)
            if ((s[i] & mask) == cutoff)
                atomic_fetch_add_explicit(&hist[(s[i] >> shift) & 255], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The first bin from the top that brings the count to `remaining`.
        uint size = tid < 256 ? atomic_load_explicit(&hist[255 - tid], memory_order_relaxed) : 0;
        uint upto = simd_prefix_inclusive_sum(size);
        if (lane == 31) sums[sg].x = upto;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0; g < min(sg, 8u); ++g) upto += sums[g].x;
        if (upto >= remaining && upto - size < remaining && tid < 256) {
            next[0] = cutoff | (255 - tid) << shift;
            next[1] = remaining - (upto - size);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cutoff = next[0];
        remaining = next[1];
        mask |= 255u << shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint2 mine(0);
    for (uint i = first; i < end; ++i) mine += uint2(s[i] > cutoff, s[i] == cutoff);
    uint2 before = simd_prefix_exclusive_sum(mine);
    if (lane == 31) sums[sg] = before + mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < sg; ++g) before += sums[g];
    uint ties = before.y, at = before.x + min(ties, remaining);
    for (uint i = first; i < end; ++i) {
        if (s[i] > cutoff) dst[at++] = i;
        else if (s[i] == cutoff && ties++ < remaining) dst[at++] = i;
    }
}

// The score of a block, summed in parts: products of multiples of 1/128 are exact in
// F32, and so are sums of them up to 1024. The other products are small, and so are
// their errors. "bounded" in block.rs limits the values.
static inline float exact(device const float *x, device const bfloat *k, uint lane) {
    float two[2] = {0, 0};
    for (uint h = 0; h < 4; ++h) {
        float a = 0, b = 0, c = 0, d = 0;
        for (uint j = lane; j < 128; j += 32) {
            const float q = x[h * 128 + j], v = float(k[j]);
            const float qc = clamp(rint(q * 128.0f), -2048.0f, 2048.0f) / 128.0f, r = (q - qc) * 256.0f;
            const float q1 = float(half(r)), q2 = float(half((r - q1) * 2048.0f));
            const float kc = clamp(rint(v * 128.0f), -2048.0f, 2048.0f) / 128.0f, kr = float(half((v - kc) * 256.0f));
            a += qc * kc; b += qc * kr; c += q1 * v; d += q2 * v;
        }
        const float4 s = simd_sum(float4(a, b, c, d));
        two[h / 2] += max(fma(s.y + fma(s.w, 1.0f / 2048.0f, s.z), 1.0f / 256.0f, s.x), 0.0f);
    }
    return two[0] + two[1];
}

// q4_select for the scores of q4_score_tensor, which are at most "eps" away from the
// exact ones: the blocks within twice that of the cutoff are scored again. With too
// many of those all blocks are, in place. c: no block is longer, as the bits of an F32.
constant uint BEST = 512, ROOM = 1024;
kernel void q4_pick(constant Params &p [[buffer(0)]], device float *scores [[buffer(1)]], device uint *out [[buffer(2)]],
                    device const float *q [[buffer(3)]], device const bfloat *pools [[buffer(4)]],
                    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint threads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint n = (p.a + row + 1) / 4;
    device uint *dst = out + row * BEST;
    if (n <= BEST) {
        for (uint i = tid; i < n; i += threads) dst[i] = i;
        return;
    }
    device float *near = scores + ulong(row) * p.b;
    device const uint *s = reinterpret_cast<device const uint *>(near);
    device const float *x = q + row * 512;
    threadgroup atomic_uint hist[256];
    threadgroup uint next[2];
    threadgroup uint2 sums[32];
    threadgroup uint list[ROOM];
    threadgroup float value[ROOM];
    threadgroup bool chosen[ROOM];
    const uint first = ulong(tid) * n / threads, end = ulong(tid + 1) * n / threads, groups = threads / 32;
    // How far F16 queries and the sums of the matrix units can be off, and with
    // "keys" the digits below 2^-24 that F16 blocks lose.
    float eps = 0, keys = 0;
    for (uint h = 0; h < 4; ++h) {
        float2 z = 0;
        if (sg == 0) for (uint j = lane; j < 128; j += 32) { const float v = x[h * 128 + j], e = v - float(half(v)); z += float2(e * e, v * v); }
        z = sqrt(simd_sum(z));
        eps += z.x + z.y * (132.0f / 8388608.0f);
        keys += z.y * (12.0f / 33554432.0f);
    }
    eps = (eps * as_type<float>(p.c) + keys) * 1.001f;
    if (tid == 0) value[0] = eps;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    eps = value[0];
    bool all = false;
    while (true) {
        uint cutoff = 0, remaining = BEST, mask = 0;
        // The lowest 8 bits do not matter unless the scores are exact.
        for (int shift = 24; shift >= (all ? 0 : 8); shift -= 8) {
            if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = first; i < end; ++i)
                if ((s[i] & mask) == cutoff) atomic_fetch_add_explicit(&hist[(s[i] >> shift) & 255], 1u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint size = tid < 256 ? atomic_load_explicit(&hist[255 - tid], memory_order_relaxed) : 0;
            uint upto = simd_prefix_inclusive_sum(size);
            if (lane == 31) sums[sg].x = upto;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint g = 0; g < min(sg, 8u); ++g) upto += sums[g].x;
            if (upto >= remaining && upto - size < remaining && tid < 256) {
                next[0] = cutoff | (255 - tid) << shift;
                next[1] = remaining - (upto - size);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cutoff = next[0];
            remaining = next[1];
            mask |= 255u << shift;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float low = all ? as_type<float>(cutoff) : as_type<float>(cutoff) - 2.0f * eps;
        const float high = all ? as_type<float>(cutoff) : as_type<float>(cutoff | 255u) + 2.0f * eps;
        // How many are above, and how many have to be looked at.
        uint2 mine = 0;
        for (uint i = first; i < end; ++i) mine += uint2(near[i] > high, near[i] >= low && near[i] <= high);
        uint2 before = simd_prefix_exclusive_sum(mine);
        if (lane == 31) sums[sg] = before + mine;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint2 total = 0;
        for (uint g = 0; g < groups; ++g) { if (g < sg) before += sums[g]; total += sums[g]; }
        const uint need = BEST - total.x;
        if (all) {
            uint ties = before.y, at = before.x + min(ties, need);
            for (uint i = first; i < end; ++i) {
                if (near[i] > high) dst[at++] = i;
                else if (near[i] == low && ties++ < need) dst[at++] = i;
            }
            return;
        }
        if (total.y > ROOM) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = sg; i < n; i += groups) { const float v = exact(x, pools + ulong(i) * 128, lane); if (lane == 0) near[i] = v; }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            all = true;
            continue;
        }
        uint at = before.y;
        for (uint i = first; i < end; ++i) if (near[i] >= low && near[i] <= high) list[at++] = i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = sg; c < total.y; c += groups) { const float v = exact(x, pools + ulong(list[c]) * 128, lane); if (lane == 0) value[c] = v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = tid; c < total.y; c += threads) {
            uint better = 0;
            for (uint o = 0; o < total.y; ++o) better += value[o] > value[c] || (value[o] == value[c] && o < c);
            chosen[c] = better < need;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Where the output of this thread begins.
        uint c = before.y, taken = 0;
        for (uint i = first; i < end; ++i) {
            if (near[i] > high) ++taken;
            else if (near[i] >= low) taken += chosen[c++];
        }
        uint from = simd_prefix_exclusive_sum(taken);
        if (lane == 31) sums[sg].x = from + taken;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0; g < sg; ++g) from += sums[g].x;
        c = before.y;
        for (uint i = first; i < end; ++i) {
            if (near[i] > high) dst[from++] = i;
            else if (near[i] >= low && chosen[c++]) dst[from++] = i;
        }
        return;
    }
}

// One threadgroup per query head. a: committed rows. b: use the selection.
// c: cut.
kernel void q4_attend(constant Params &p [[buffer(0)]], device const float *q [[buffer(1)]],
                      device const bfloat *keys [[buffer(2)]], device const bfloat *values [[buffer(3)]],
                      device const uint *blocks [[buffer(4)]], device const float *gate [[buffer(5)]],
                      device float *out [[buffer(6)]], threadgroup float *parts [[threadgroup(0)]],
                      device atomic_uint *broken [[buffer(7)]],
                      uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 heads[32];
    uint head = g.x, row = g.y, count = p.a + row + 1;
    uint complete = p.b ? min(count / 4, 512u) * 4 : count;
    uint len = p.b ? complete + count % 4 : count;
    device const uint *pick = blocks + row * 512;
    float2x4 x, o = float2x4(0.0f);
    device const float *src = q + (row * 16 + head) * 256 + lane;
    for (uint i = 0; i < 8; ++i) x[i / 4][i % 4] = src[i * 32] * 0.0625f;
    float top = LOWEST, sum = 0;
    for (uint i = sg; i < len; i += sgs) {
        uint col = !p.b ? i : i < complete ? pick[i / 4] * 4 + i % 4 : count - count % 4 + i - complete;
        ulong at = (ulong(col) * 2 + head / 8) * 256 + lane;
        device const bfloat *k = keys + at, *v = values + at;
        float score = simd_sum(dot(x[0], float4(float(k[0]), float(k[32]), float(k[64]), float(k[96])))
                             + dot(x[1], float4(float(k[128]), float(k[160]), float(k[192]), float(k[224]))));
        float next = max(top, score);
        float old = exp(top - next), e = exp(score - next);
        top = next;
        sum = sum * old + e;
        o[0] = o[0] * old + e * float4(float(v[0]), float(v[32]), float(v[64]), float(v[96]));
        o[1] = o[1] * old + e * float4(float(v[128]), float(v[160]), float(v[192]), float(v[224]));
    }
    for (uint i = 0; i < 8; ++i) parts[sg * 256 + i * 32 + lane] = o[i / 4][i % 4];
    if (lane == 0) heads[sg] = float2(top, sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak = LOWEST, total = 0;
    for (uint i = 0; i < sgs; ++i) peak = max(peak, heads[i].x);
    for (uint i = 0; i < sgs; ++i) total += heads[i].y * exp(heads[i].x - peak);
    device const float *z = gate + row * 9216 + head * 512 + 256;
    for (uint d = sg * 32 + lane; d < 256; d += sgs * 32) {
        float y = 0;
        for (uint i = 0; i < sgs; ++i) y += parts[i * 256 + d] * exp(heads[i].x - peak);
        put(out, row * 4096 + head * 256 + d, y / total * logistic(z[d]), p.c, broken, row);
    }
}

// The blocks that four rows attend to, ascending, after their number. Bit
// 28 + r: row r of the four sees the block. a: committed rows. b: use the
// selection. One SIMD group has a tile: each lane merges the four lists from one
// place in the list of the first row to the place where the next lane starts.
kernel void q4_tiles(constant Params &p [[buffer(0)]], device const uint *picks [[buffer(1)]],
                     device uint *list [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NONE = 0xffffffffu;
    device uint *out = list + g * 2056;
    auto block = [&](uint r, uint i) { return p.b ? picks[(g * 4 + r) * 512 + i] : i; };
    uint size[4], open[4], first[4], end[4];
    for (uint r = 0; r < 4; ++r) {
        const uint count = g * 4 + r < p.rows ? p.a + g * 4 + r + 1 : 0;
        size[r] = p.b ? min(count / 4, 512u) : count / 4;
        open[r] = count % 4 ? count / 4 : NONE;
    }
    // Without a list in the first row the first lane does everything.
    const uint from = lane == 0 || size[0] == 0 ? 0 : block(0, lane * size[0] / 32);
    const uint next = simd_shuffle_down(from, 1);
    const uint to = size[0] == 0 ? (lane == 0 ? NONE : 0) : lane == 31 ? NONE : next;
    auto place = [&](uint r, uint value) {
        uint a = 0, b = size[r];
        while (a < b) {
            const uint m = (a + b) / 2;
            if (block(r, m) < value) a = m + 1; else b = m;
        }
        return a;
    };
    for (uint r = 0; r < 4; ++r) {
        first[r] = place(r, from);
        end[r] = to == NONE ? size[r] : place(r, to);
        // The open block comes after all others.
        if (to != NONE) open[r] = NONE;
    }
    // Count, then write.
    uint at = 1;
    for (uint pass = 0; pass < 2; ++pass) {
        uint i[4], head[4], found = 0;
        for (uint r = 0; r < 4; ++r) {
            i[r] = first[r];
            head[r] = i[r] < end[r] ? block(r, i[r]) : open[r];
        }
        while (from < to) {
            const uint least = min(min(head[0], head[1]), min(head[2], head[3]));
            if (least == NONE) break;
            uint who = 0;
            for (uint r = 0; r < 4; ++r) if (head[r] == least) {
                who |= 1u << r;
                if (i[r] < end[r]) {
                    ++i[r];
                    head[r] = i[r] < end[r] ? block(r, i[r]) : open[r];
                } else head[r] = NONE;
            }
            if (pass) out[at + found] = least | who << 28;
            ++found;
        }
        if (pass == 0) {
            at += simd_prefix_exclusive_sum(found);
            const uint all = simd_sum(found);
            if (lane == 0) out[0] = all;
        }
    }
}

// The same for long windows: one threadgroup answers the eight query heads
// that share a key head, so a key is loaded once for all of them.
template <typename T>
kernel void q4_attend_wide(constant Params &p [[buffer(0)]], device const float *q [[buffer(1)]],
                           device const bfloat *keys [[buffer(2)]], device const bfloat *values [[buffer(3)]],
                           device const uint *blocks [[buffer(4)]], device const T *gate [[buffer(5)]],
                           device float *out [[buffer(6)]], threadgroup half *parts [[threadgroup(0)]],
                           uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 heads[4][8];
    uint row = g.y, count = p.a + row + 1;
    uint complete = p.b ? min(count / 4, 512u) * 4 : count;
    uint len = p.b ? complete + count % 4 : count;
    device const uint *pick = blocks + row * 512;
    float2x4 x[8], o[8];
    float top[8], sum[8];
    for (uint h = 0; h < 8; ++h) {
        device const float *src = q + (row * 16 + g.x * 8 + h) * 256 + lane;
        for (uint i = 0; i < 8; ++i) x[h][i / 4][i % 4] = src[i * 32] * 0.0625f;
        o[h] = float2x4(0.0f);
        top[h] = LOWEST;
        sum[h] = 0;
    }
    for (uint i = sg; i < len; i += sgs) {
        uint col = !p.b ? i : i < complete ? pick[i / 4] * 4 + i % 4 : count - count % 4 + i - complete;
        ulong at = (ulong(col) * 2 + g.x) * 256 + lane;
        device const bfloat *k = keys + at, *v = values + at;
        float2x4 key = float2x4(float4(float(k[0]), float(k[32]), float(k[64]), float(k[96])),
                                float4(float(k[128]), float(k[160]), float(k[192]), float(k[224])));
        float2x4 value = float2x4(float4(float(v[0]), float(v[32]), float(v[64]), float(v[96])),
                                  float4(float(v[128]), float(v[160]), float(v[192]), float(v[224])));
        float4 lo, hi;
        for (uint h = 0; h < 4; ++h) {
            lo[h] = dot(x[h][0], key[0]) + dot(x[h][1], key[1]);
            hi[h] = dot(x[h + 4][0], key[0]) + dot(x[h + 4][1], key[1]);
        }
        lo = simd_sum(lo);
        hi = simd_sum(hi);
        for (uint h = 0; h < 8; ++h) {
            float score = h < 4 ? lo[h] : hi[h - 4];
            float next = max(top[h], score);
            float old = exp(top[h] - next), e = exp(score - next);
            top[h] = next;
            sum[h] = sum[h] * old + e;
            o[h][0] = o[h][0] * old + e * value[0];
            o[h][1] = o[h][1] * old + e * value[1];
        }
    }
    for (uint h = 0; h < 8; ++h) {
        float inv = sum[h] > 0 ? 1.0f / sum[h] : 0.0f;
        for (uint i = 0; i < 8; ++i) parts[(sg * 8 + h) * 256 + i * 32 + lane] = half(o[h][i / 4][i % 4] * inv);
        if (lane == 0) heads[sg][h] = float2(top[h], sum[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = sg; h < 8; h += sgs) {
        float peak = LOWEST, total = 0, share[4];
        for (uint i = 0; i < sgs; ++i) peak = max(peak, heads[i][h].x);
        for (uint i = 0; i < sgs; ++i) total += share[i] = heads[i][h].y * exp(heads[i][h].x - peak);
        uint head = g.x * 8 + h;
        device const T *z = gate + row * 9216 + head * 512 + 256;
        for (uint d = lane; d < 256; d += 32) {
            float y = 0;
            for (uint i = 0; i < sgs; ++i) y += float(parts[(i * 8 + h) * 256 + d]) * share[i];
            out[row * 4096 + head * 256 + d] = y / total * logistic(float(z[d]));
        }
    }
}
template [[host_name("q4_attend_wide")]] kernel decltype(q4_attend_wide<float>) q4_attend_wide<float>;
template [[host_name("q4_attend_wide_half")]] kernel decltype(q4_attend_wide<half>) q4_attend_wide<half>;

// N-gram branch: x holds the key (8192) and the value (2048) of a row.
kernel void q4_ple_gate(device const float *x [[buffer(1)]],
                        device const float *query [[buffer(3)]], device const float *wk [[buffer(4)]],
                        device const float *wq [[buffer(5)]], device const float *wc [[buffer(6)]],
                        device float *gated [[buffer(7)]], device float *norm [[buffer(8)]],
                        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float cells[8];
    uint base = (g.y * 4 + g.x) * 2048 + tid, off = g.x * 2048 + tid, row = g.y * 10240;
    float k[8], q[8], sk = 0, sq = 0, d = 0;
    for (uint i = 0; i < 8; ++i) {
        k[i] = x[row + off + i * 256];
        q[i] = query[base + i * 256];
        sk += k[i] * k[i];
        sq += q[i] * q[i];
        d += k[i] * wk[off + i * 256] * q[i] * wq[off + i * 256];
    }
    float ik = rsqrt(group_sum(sk, cells, tid) / 2048.0f + 1e-6f);
    float iq = rsqrt(group_sum(sq, cells, tid) / 2048.0f + 1e-6f);
    float r = group_sum(d, cells, tid) * ik * iq / sqrt(2048.0f);
    float open = logistic(sign(r) * sqrt(max(abs(r), 1e-6f)));
    float sum = 0;
    for (uint i = 0; i < 8; ++i) {
        k[i] = open * x[row + 8192 + tid + i * 256];
        gated[base + i * 256] = k[i];
        sum += k[i] * k[i];
    }
    float inv = rsqrt(group_sum(sum, cells, tid) / 2048.0f + 1e-6f);
    for (uint i = 0; i < 8; ++i) norm[base + i * 256] = k[i] * inv * wc[off + i * 256];
}

// Four taps at dilation three. b: has history. c: one row, whose next history
// goes to `next`.
kernel void q4_ple_add(constant Params &p [[buffer(0)]], device const float *x [[buffer(1)]],
                       device const float *w [[buffer(2)]], device const float *history [[buffer(3)]],
                       device const float *gated [[buffer(4)]], device float *streams [[buffer(5)]],
                       device float *next [[buffer(6)]], uint2 i [[thread_position_in_grid]]) {
    float y = 0;
    for (int k = 0; k < 4; ++k) {
        int r = int(i.y) - 3 * (3 - k);
        float v = r >= 0 ? x[r * 8192 + i.x] : p.b ? history[i.x * 9 + 9 + r] : 0.0f;
        y += v * w[i.x * 4 + k];
    }
    streams[i.y * 8192 + i.x] += silu(y) + gated[i.y * 8192 + i.x];
    if (p.c) {
        for (uint k = 0; k < 8; ++k) next[i.x * 9 + k] = p.b ? history[i.x * 9 + k + 1] : 0.0f;
        next[i.x * 9 + 8] = x[i.x];
    }
}

// Draft input: the next embedding and each stream of the target's last block.
// a: cut.
kernel void q4_fuse(constant Params &p [[buffer(0)]], device const float *next [[buffer(1)]], device const float *hidden [[buffer(2)]],
                    device const float *we [[buffer(3)]], device const float *wh [[buffer(4)]],
                    device float *out [[buffer(5)]], uint g [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float cells[8];
    float se = 0, sh = 0;
    for (uint i = tid; i < 2048; i += 256) { float v = next[g * 2048 + i]; se += v * v; }
    for (uint i = tid; i < 8192; i += 256) { float v = hidden[g * 8192 + i]; sh += v * v; }
    float ie = rsqrt(group_sum(se, cells, tid) / 2048.0f + 1e-6f);
    float ih = rsqrt(group_sum(sh, cells, tid) / 8192.0f + 1e-6f);
    for (uint s = 0; s < 4; ++s) for (uint i = tid; i < 2048; i += 256) {
        uint row = (g * 4 + s) * 4096;
        out[row + i] = fit(next[g * 2048 + i] * ie * we[i], p.a);
        out[row + 2048 + i] = fit(hidden[g * 8192 + s * 2048 + i] * ih * wh[s * 2048 + i], p.a);
    }
}
