// Append to native.hip. One tile has at most 32 content tokens x 8 heads.
namespace features {
struct Normal { float lse, mean; };
struct Token { float high, centered, raw; };

#ifndef SPOTLIGHT_CUDA
using Frag = short __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(8)));

// One wave computes 32 query/head rows x 32 keys. Both inputs use the
// same octet order as g32_small; do not round the resulting logits to BF16.
extern "C" __global__ __launch_bounds__(32) void feature_logits(
    const Frag* __restrict__ q, const Frag* __restrict__ k, Acc* __restrict__ out,
    int rows, int keys, int pitch) {
    int lane = threadIdx.x & 15, half = threadIdx.x >> 4;
    int row = blockIdx.x / (pitch/32) * 32 + lane;
    int col = blockIdx.x % (pitch/32) * 32;
    int r0 = row < rows ? row : 0, r1 = row+16 < rows ? row+16 : 0;
    int c0 = col+lane < keys ? col+lane : 0, c1 = col+lane+16 < keys ? col+lane+16 : 0;
    Acc a = {}, b = {}, c = {}, d = {};
    #pragma unroll 4
    for (int i = 0; i < 64; i += 2) {
        int s = i + half;
        Frag x = q[r0*64+s], y = q[r1*64+s];
        Frag u = k[c0*64+s], v = k[c1*64+s];
        a = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(u, x, a);
        b = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(v, x, b);
        c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(u, y, c);
        d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(v, y, d);
    }
    int pos = (row*pitch+col)/8 + half;
    if (row < rows) { out[pos] = a; out[pos+2] = b; }
    if (row+16 < rows) { out[pos+2*pitch] = c; out[pos+2*pitch+2] = d; }
}

#endif
extern "C" __global__ __launch_bounds__(256) void feature_norm(
    const float* logits, Normal* norm, int pitch, int doc, int past) {
    __shared__ float maxima[8], sums[8], means[8];
    int row = blockIdx.x, visible = past + row/8 + 1;
    const float* x = logits + row*pitch;
    float peak = __uint_as_float(0xff800000U), total = 0.0f;
    for (int j = threadIdx.x; j < visible; j += 256) {
        float value = x[j];
        peak = fmaxf(peak, value);
        if (j < doc) total += value;  // BOS participates in centering.
    }
    peak = reduce<true, 256>(peak, maxima);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < visible; j += 256) sum += __expf(x[j] - peak);
    sum = reduce<false, 256>(sum, sums);
    total = reduce<false, 256>(total, means);
    if (!threadIdx.x) norm[row] = {peak + logf(sum), total / doc};
}

// Carry across question tiles: max log-probability, max centered logit,
// sum of raw logits. Exclude BOS only after computing the two normalizers.
extern "C" __global__ void feature_tokens(
    const float* logits, const Normal* norm, Token* stats,
    int pitch, int tokens, int questions, int first) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= tokens*8) return;
    int head = j / tokens, col = j % tokens + 1;
    float high = __uint_as_float(0xff800000U), centered = high, raw = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < questions; ++i) {
        int row = i*8 + head;
        float x = logits[row*pitch + col];
        high = fmaxf(high, x - norm[row].lse);
        centered = fmaxf(centered, x - norm[row].mean);
        raw += x;
    }
    if (!first) {
        Token prev = stats[j];
        high = fmaxf(high, prev.high);
        centered = fmaxf(centered, prev.centered);
        raw += prev.raw;
    }
    stats[j] = {high, centered, raw};
}

// One block per nonempty line, one wave per head.
extern "C" __global__ __launch_bounds__(256) void feature_lines(
    const Token* stats, const int* ends, float* out, int tokens, int questions) {
    int line = blockIdx.x, head = threadIdx.x / 32, lane = threadIdx.x % 32;
    int begin = line ? ends[line-1] : 0, end = ends[line];
    float high = __uint_as_float(0xff800000U), centered = high, raw = high, sum = 0.0f;
    for (int j = begin + lane; j < end; j += 32) {
        Token x = stats[head*tokens + j];
        high = fmaxf(high, x.high);
        centered = fmaxf(centered, x.centered);
        sum += x.centered;
        raw = fmaxf(raw, x.raw);
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        high = fmaxf(high, warp_xor(high, d));
        centered = fmaxf(centered, warp_xor(centered, d));
        sum += warp_xor(sum, d);
        raw = fmaxf(raw, warp_xor(raw, d));
    }
    if (!lane) {
        float* row = out + line*32 + head;
        row[0] = high;
        row[8] = centered;
        row[16] = sum / (end-begin);
        row[24] = raw / questions;
    }
}
} // namespace features
