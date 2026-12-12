// ADR-066 V2. Diagnostic arithmetic follows the pinned arm64 PyTorch CPU
// implementation (d0f2af8b): ReducedPrecisionFloatGemvFastPathKernel,
// SumKernel and FlashAttentionKernel. All fold orders are significant.
#include <metal_stdlib>
using namespace metal;

inline float weight_at(device const ushort *w, uint idx, uint storage) {
    if (storage == 0) return as_type<float>(uint(w[idx]) << 16);
    if (storage == 1) return float(as_type<half>(w[idx]));
    return reinterpret_cast<device const float *>(w)[idx];
}

// One SIMD group computes four rows of one output feature, reusing the
// weight stream. The patch projection alone has an incomplete 32-wide tile.
kernel void deepseek41_vision_linear_ordered(
    constant uint *p [[buffer(0)]], device const float *x [[buffer(1)]],
    device const ushort *w [[buffer(2)]], device const float *bias [[buffer(3)]],
    device float *out [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint rows=p[0], k=p[1], n=p[2], row=group.y*4, col=group.x;
    const uint count=min(4u, rows-row);
    float4 sums=0;
    const uint whole=k & ~31u;
    for (uint i=lane; i<whole; i+=32) {
        float value=weight_at(w,col*k+i,p[3]);
        for (uint r=0; r<count; ++r) sums[r]=fma(x[(row+r)*k+i],value,sums[r]);
    }
    for (ushort d=16; d>=4; d>>=1) sums+=simd_shuffle_xor(sums,d);
    sums+=simd_shuffle_xor(sums,1);
    sums+=simd_shuffle_xor(sums,2);
    if (lane!=0) return;
    for (uint r=0; r<count; ++r) {
        float dot=sums[r];
        if (whole!=k) {
            // 588 = 18 complete tiles, one eight-wide load, four scalars.
            float4 tail=0;
            for (uint i=whole; i<(k & ~7u); ++i)
                tail[i%4]=fma(x[(row+r)*k+i],weight_at(w,col*k+i,p[3]),tail[i%4]);
            dot+=(tail.x+tail.y)+(tail.z+tail.w);
            for (uint i=k & ~7u; i<k; ++i)
                dot=fma(x[(row+r)*k+i],weight_at(w,col*k+i,p[3]),dot);
        }
        if (p[4]) dot+=bias[col];
        out[(row+r)*n+col]=float(bfloat(dot));
    }
}

// Two independent halves of 16 by 32 values, followed by eight partials.
kernel void deepseek41_vision_rms_ordered(
    device const float *x [[buffer(0)]], device const float *gain [[buffer(1)]],
    device float *out [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint start=row*1024+lane;
    float2 sum=0;
    for (uint i=0; i<512; i+=32) {
        float2 v(x[start+i],x[start+i+512]);
        sum+=v*v;
    }
    float partial=sum.x+sum.y;
    float combined=partial;
    for (ushort i=8; i<32; i+=8) combined+=simd_shuffle_xor(partial,i);
    float total=0;
    for (ushort i=0; i<8; ++i) total+=simd_shuffle(combined,i);
    float inv=1.0f/precise::sqrt(total*(1.0f/1024.0f)+1.0e-6f);
    for (uint i=lane; i<1024; i+=32)
        out[row*1024+i]=float(bfloat((x[row*1024+i]*inv)*gain[i]));
}
#pragma clang fp contract(off)

// For full vector groups the reference uses a cubic range reduction before
// BF16 narrowing, not expf. Scalar remainders use the platform exponential.
inline float attention_exp(float x) {
    if (x < -0x1.5ebb82p+6f) return 0;
    float n=round(x*0x1.715476p+0f);
    float z=fma(-n,0x1.62e43p-1f,x);
    float c=fma(z,0x1.5592ecp-3f,0x1.017d34p-1f);
    return ldexp(fma(z*z,c,1.0f+z),int(n));
}

inline float dot4_order(float4 a) { return ((a.x+a.y)+a.z)+a.w; }

// The row peak is online across 512-key tiles. Store one numerator
// vector per tile, not the quadratic score matrix. Save the scalar
// exponent arguments separately for the pinned ARM libm evaluation.
kernel void deepseek41_vision_attention_ordered(
    constant uint *p [[buffer(0)]], device const float *q [[buffer(1)]],
    device const float *k [[buffer(2)]], device const float *v [[buffer(3)]],
    device float *partial [[buffer(4)]], device float *mass [[buffer(5)]],
    device float *scalar [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scores[512], peaks[8], high, sums[256];
    uint rows=p[0], base=(p[1]+group.x)*1024+group.y*64;
    uint dim=tid%64, shard=tid/64, head=group.x*16+group.y;
    uint tiles=(rows+511)/512, tail=rows%4, pitch=tiles+(tail ? 3 : 0);
    uint scalar_base=head*(tiles-1+tail);
    if (tid==0) high=-INFINITY;
    for (uint tile=0; tile<tiles; ++tile) {
        uint start=tile*512, count=min(512u,rows-start);
        float peak=-INFINITY;
        for (uint j=tid; j<count; j+=256) {
            const uint offset=(start+j)*1024+group.y*64;
            float4 dot=0;
            for (uint d=0; d<64; d+=4) {
                float4 a=*reinterpret_cast<device const float4 *>(q+base+d);
                float4 b=*reinterpret_cast<device const float4 *>(k+offset+d);
                dot=fma(a,b,dot);
            }
            float val=dot4_order(dot)*0.125f;
            scores[j]=val;
            peak=max(peak,val);
        }
        peak=simd_max(peak);
        if (tid%32==0) peaks[tid/32]=peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid==0) {
            float next=high;
            for (uint i=0;i<8;++i) next=max(next,peaks[i]);
            if (tile) scalar[scalar_base+tile-1]=high-next;
            high=next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint whole=count & ~3u;
        for (uint j=tid;j<count;j+=256) {
            float value=scores[j]-high;
            if (j<whole) scores[j]=attention_exp(value);
            else scalar[scalar_base+tiles-1+j-whole]=value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid<8) {
            float sum=0;
            for (uint j=tid;j<(count & ~7u);j+=8) sum+=scores[j];
            if (tid<4 && (count & 4u)) sum+=scores[(count & ~7u)+tid];
            sum+=simd_shuffle_xor(sum,4);
            sum+=simd_shuffle_xor(sum,2);
            sum+=simd_shuffle_xor(sum,1);
            if (tid==0) mass[head*tiles+tile]=sum;
        }
        float sum=0;
        for (uint j=shard;j<whole;j+=4)
            sum=fma(float(bfloat(scores[j])),v[(start+j)*1024+group.y*64+dim],sum);
        sums[tid]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dest=(head*pitch+tile)*64;
        if (whole<count) {
            // Scalar tail products are added to the first lane BEFORE folding.
            partial[dest+tid]=sum;
        } else if (shard==0) {
            partial[dest+dim]=((sums[dim]+sums[64+dim])+sums[128+dim])+sums[192+dim];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void deepseek41_vision_attention_fold(
    constant uint *p [[buffer(0)]], device const float *v [[buffer(1)]],
    device const float *partial [[buffer(2)]], device const float *mass [[buffer(3)]],
    device const float *scalar [[buffer(4)]], device float *out [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint dim [[thread_index_in_threadgroup]]) {
    uint rows=p[0], head=group.x*16+group.y;
    uint tiles=(rows+511)/512, tail=rows%4, pitch=tiles+(tail ? 3 : 0);
    uint scalar_base=head*(tiles-1+tail);
    float denom=0, acc=0;
    for (uint tile=0;tile<tiles;++tile) {
        float factor=tile ? scalar[scalar_base+tile-1] : 0;
        float sum=mass[head*tiles+tile];
        uint src=(head*pitch+tile)*64+dim;
        float part=partial[src];
        if (tail && tile+1==tiles) {
            for (uint j=0;j<tail;++j) {
                float score=scalar[scalar_base+tiles-1+j];
                sum+=score;
                part=fma(float(bfloat(score)),v[(rows-tail+j)*1024+group.y*64+dim],part);
            }
            part=((part+partial[src+64])+partial[src+128])+partial[src+192];
        }
        denom=fma(denom,factor,sum);
        acc=acc*factor+part;
    }
    out[(p[1]+group.x)*1024+group.y*64+dim]=float(bfloat(acc*(1.0f/denom)));
}

// Split fused projections and rotate the two halves of each 64-wide head.
// Use the precomputed axis table: no repeated transcendental work per head.
kernel void deepseek41_vision_split_rotate(
    constant uint &width [[buffer(0)]], device const float *qkv [[buffer(1)]],
    device const float2 *axis [[buffer(2)]], device float *q [[buffer(3)]],
    device float *k [[buffer(4)]], device float *v [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group.y, pair = tid % 32;
    uint position = pair < 16 ? row / width : row % width;
    float2 cs = axis[position * 16 + pair % 16];
    uint col = (group.x * 8 + tid / 32) * 64 + pair;
    uint dst = row * 1024 + col;
    uint src = row * 3072 + col;
    float2 a(qkv[src], qkv[src+1024]);
    float2 b(qkv[src+32], qkv[src+1056]);
    float2 first = a * cs.x - b * cs.y;
    float2 second = b * cs.x + a * cs.y;
    q[dst] = float(bfloat(first.x)); k[dst] = float(bfloat(first.y));
    q[dst+32] = float(bfloat(second.x)); k[dst+32] = float(bfloat(second.y));
    v[dst] = qkv[src+2048]; v[dst+32] = qkv[src+2080];
}

// ARM vector GELU uses the Abramowitz-Stegun 7.1.26 approximation to erf.
// This is not interchangeable with libc erf near BF16 rounding boundaries.
kernel void deepseek41_vision_gelu_ordered(
    device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    float a = x[i] * 0.7071067811865475f;
    float t = 1.0f / fma(0.3275911f, abs(a), 1.0f);
    float p = fma(1.061405429f,t,-1.453152027f);
    p = fma(p,t,1.421413741f);
    p = fma(p,t,-0.284496736f);
    p = fma(p,t,0.254829592f);
    float erf = fma(-t * precise::exp(-a*a), p, 1.0f);
    y[i] = float(bfloat(x[i] * 0.5f * (1.0f + copysign(erf,a))));
}

// The reference passes a transposed unfold view to w1. This selects the
// four-way strided dot, NOT the 32-lane contiguous projection used for w2.
// Eight independent output features per SIMD group, each reusing four rows.
kernel void deepseek41_vision_unfold_projection(
    constant uint *p [[buffer(0)]], device const float *x [[buffer(1)]],
    device const ushort *w [[buffer(2)]], device const float *bias [[buffer(3)]],
    device float *out [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.y * 4, col = group.x * 8 + lane / 4;
    uint count = min(4u, p[0] - row);
    float4 sums = 0;
    for (uint i = lane % 4; i < p[1]; i += 4) {
        float value = weight_at(w, col * p[1] + i, p[3]);
        for (uint r = 0; r < count; ++r)
            sums[r] = fma(x[(row + r) * p[1] + i], value, sums[r]);
    }
    float4 dot = sums;
    for (ushort j = 1; j < 4; ++j) dot += simd_shuffle_xor(sums, j);
    if (lane % 4 == 0) {
        for (uint r = 0; r < count; ++r)
            out[(row + r) * p[2] + col] = float(bfloat(dot[r] + bias[col]));
    }
}
