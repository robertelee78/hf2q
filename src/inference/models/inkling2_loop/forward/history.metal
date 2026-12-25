// Global attention of the writing graph on the GPU's tensor units. One group
// reads a part of a conversation's history once for the three heads that share
// it and for all of the conversation's rows in the window.
//
// A block always has IH_Q rows, filled or not, and the same IH_C keys at the
// same place, so that a row gets the bits it gets alone. This source follows
// the headers of the tensor units and graph.metal.
using namespace mpp::tensor_ops;
constant int IH_Q = 8, IH_C = 32, IH_D = 128;
constant uint IH_CHUNK = 256;
#define IH_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

kernel void inkling_graph_history(
        constant InkRows &p [[buffer(0)]],
        device bfloat *q [[buffer(1)]], device const bfloat *rel [[buffer(2)]],
        device const bfloat *table [[buffer(3)]],
        device const float *sink [[buffer(4)]], device const float *gate [[buffer(5)]],
        device bfloat *k0 [[buffer(6)]], device bfloat *k1 [[buffer(7)]],
        device bfloat *k2 [[buffer(8)]], device bfloat *k3 [[buffer(9)]],
        device bfloat *v0 [[buffer(10)]], device bfloat *v1 [[buffer(11)]],
        device bfloat *v2 [[buffer(12)]], device bfloat *v3 [[buffer(13)]],
        device float *scratch [[buffer(14)]], device float *out [[buffer(15)]],
        device bfloat *fresh [[buffer(16)]],
        uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    // The first row of a conversation stands for all of them.
    const uint first = g.y;
    if (first >= p.rows || p.back[first]) return;
    int rows = 1;
    while (first + rows < p.rows && p.back[first + rows]) ++rows;
    const uint start = p.start[first], count = start + rows;
    const uint chunks = (count + IH_CHUNK - 1) / IH_CHUNK;
    if (g.z >= min(chunks, IG_PARTS)) return;

    threadgroup bfloat new_k[IH_C * IH_D], new_v[IH_C * IH_D];
    threadgroup float scores[3][IH_Q * IH_C];
    threadgroup float weights[3][IH_Q * IH_C];
    threadgroup float shrinks[3][IH_Q];
    threadgroup float *score = scores[sg];
    threadgroup float *weight = weights[sg];
    threadgroup float *shrink = shrinks[sg];

    device bfloat *keys[4] = {k0, k1, k2, k3};
    device bfloat *values[4] = {v0, v1, v2, v3};
    device bfloat *key = keys[p.lane[first]] + g.x * IH_D;
    device bfloat *value = values[p.lane[first]] + g.x * IH_D;
    const uint head = g.x * 3 + sg;

    matmul2d<matmul2d_descriptor(IH_Q, IH_C, IH_D, false, true, false,
        matmul2d_descriptor::mode::multiply), execution_simdgroup> dots;
    matmul2d<matmul2d_descriptor(IH_Q, IH_D, IH_C, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> blend;
    // Rows that are not there read whatever follows and get no weight.
    for (int i = lane; i < IH_Q * IH_C; i += 32) weight[i] = 0;
    auto tq = tensor(q + (first * 24 + head) * IH_D, dextents<int32_t, 2>(IH_D, IH_Q),
        array<int, 2>({1, 24 * IH_D}));
    auto ts = tensor(score, dextents<int32_t, 2>(IH_C, IH_Q));
    auto tp = tensor(weight, dextents<int32_t, 2>(IH_C, IH_Q));
    auto tn = tensor((threadgroup bfloat *)new_v, dextents<int32_t, 2>(IH_D, IH_C));
    auto acc = blend.template get_destination_cooperative_tensor<decltype(tp), decltype(tn), float>();
    IH_UNROLL (ushort i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    float peak[IH_Q], total[IH_Q];
    for (int j = 0; j < rows; ++j) {
        const float s = ig_b(sink[(first + j) * 24 + head]);
        peak[j] = g.z ? -INFINITY : s;
        total[j] = g.z ? 0.0f : 1.0f + ig_fault(s);
    }
    for (uint chunk = g.z; chunk < chunks; chunk += IG_PARTS) {
        const uint end = min((chunk + 1) * IH_CHUNK, count);
        for (uint at = chunk * IH_CHUNK; at < end; at += IH_C) {
            // Blocks with rows of this window, or not full, are put together here.
            const bool made = at + IH_C > start;
            if (made) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < uint(IH_C * IH_D); i += 96) {
                    const uint pos = at + i / IH_D, c = i % IH_D;
                    const bool here = pos >= start && p.fresh;
                    const ulong from = (here ? ulong(first + pos - start) : ulong(pos)) * IG_KV + c;
                    new_k[i] = pos >= count ? bfloat(0)
                        : here ? ig_fresh(p, fresh, 0)[from + g.x * IH_D] : key[from];
                    new_v[i] = pos >= count ? bfloat(0)
                        : here ? ig_fresh(p, fresh, 1)[from + g.x * IH_D] : value[from];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto tk = tensor((threadgroup bfloat *)new_k, dextents<int32_t, 2>(IH_D, IH_C));
                dots.run(tq, tk, ts);
            } else {
                auto tk = tensor(key + ulong(at) * IG_KV, dextents<int32_t, 2>(IH_D, IH_C),
                    array<int, 2>({1, int(IG_KV)}));
                dots.run(tq, tk, ts);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint pos = at + lane;
            for (int j = 0; j < rows; ++j) {
                const bool live = pos <= start + j;
                const uint age = start + j - pos;
                float x = ig_b(ig_b(score[j * IH_C + lane]) * 0.08838834764831845f);
                if (start + j < at + IH_C - 1 + 1024) {
                    float bias = 0;
                    if (live && age < 1024) {
                        device const bfloat *r = rel + ((first + j) * 24 + head) * 16;
                        IH_UNROLL (uint i = 0; i < 16; ++i)
                            bias += float(r[i]) * float(table[i * 1024 + age]);
                    }
                    x = ig_b(x + ig_b(bias));
                }
                const float top = simd_max(live ? x : -INFINITY);
                float shrunk = 1.0f;
                if (top > peak[j] + 16.0f) {
                    shrunk = precise::exp(peak[j] - top);
                    peak[j] = top;
                }
                const float e = live ? precise::exp(x - peak[j]) : 0.0f;
                weight[j * IH_C + lane] = e;
                total[j] = total[j] * shrunk + simd_sum(e);
                if (lane == 0) shrink[j] = shrunk;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // One for a row that keeps its peak or is not there. No branch: see wide.metal.
            // Every place below the capacity lies in the lane's own storage, so one without
            // an element may be scaled too; it is never stored.
            float shrunk[IH_Q];
            IH_UNROLL (int j = 0; j < IH_Q; ++j) shrunk[j] = j < rows ? shrink[j] : 1.0f;
            IH_UNROLL (ushort i = 0; i < acc.get_capacity(); ++i)
                acc[i] *= shrunk[acc.get_multidimensional_index(i)[1] & (IH_Q - 1)];
            if (made) {
                blend.run(tp, tn, acc);
            } else {
                auto tv = tensor(value + ulong(at) * IG_KV, dextents<int32_t, 2>(IH_D, IH_C),
                    array<int, 2>({1, int(IG_KV)}));
                blend.run(tp, tv, acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    IH_UNROLL (ushort i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) {
            const auto at = acc.get_multidimensional_index(i);
            const int row = at[1], c = at[0];
            const float sum = acc[i];
            if (row >= rows) continue;
            // A later row can need more parts than this one has.
            const uint own = (start + row) / IH_CHUNK + 1, h = (first + row) * 24 + head;
            if (g.z >= own) continue;
            if (own == 1) out[h * IH_D + c] = ig_gate(sum / total[row], gate[h * IH_D + c]);
            else scratch[(ulong(h) * IG_PARTS + g.z) * 130 + 2 + c] = sum;
        }
    for (int j = lane; j < rows; j += 32) {
        device float *part = scratch + (ulong((first + j) * 24 + head) * IG_PARTS + g.z) * 130;
        if (start + j >= IH_CHUNK && g.z <= (start + j) / IH_CHUNK) {
            part[0] = peak[j];
            part[1] = total[j];
        }
    }
}
