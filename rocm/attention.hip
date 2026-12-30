// Append after native.hip and wmma.hip. Each 128x128 block shares both
// operands across 8 waves, retaining the original order of 16-wide WMMA dots.
namespace att {
#ifndef SPOTLIGHT_CUDA
template<bool PV>
__device__ __forceinline__ void panel_product(
        const Frag* __restrict__ a, const Frag* __restrict__ b, bf16* __restrict__ out,
        int m, int n, int k, int stride, int start, int step, int keys) {
    __shared__ Frag left[2][512], right[2][512];
    const int t = threadIdx.x, lane = t & 15, halfwave = (t >> 4) & 1;
    const int tiles = (n + 127) / 128;
    const int row = blockIdx.x / tiles * 128, col = blockIdx.x % tiles * 128;
    const int shift = start + (row / 1024) * step;
    const int r = t / 4, octet = t & 3;
    const int wave_m = (t >> 7) * 64, wave_n = ((t >> 5) & 3) * 32;
    int ai[2], bi[2];
    Frag x[2], y[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int u = row + r + i * 64, v = col + r + i * 64;
        ai[i] = (u < m ? u : 0) * (k / 8) + octet;
        if (PV) bi[i] = v * (stride / 8) + shift / 8 + octet;
        else bi[i] = (v + shift >= 0 && v + shift < keys ? v + shift : 0) * (stride / 8) + octet;
        x[i] = a[ai[i]];
        y[i] = b[bi[i]];
    }
    Acc sum[4][2] = {};
    #pragma unroll 1
    for (int g = 0; g < k / 32; ++g) {
        int bank = g & 1;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int slot = g32::slot(r + i * 64, octet);
            left[bank][slot] = x[i];
            right[bank][slot] = y[i];
        }
        // The preceding iteration's barrier also protects reuse of bank g-2.
        __syncthreads();
        if (g + 1 < k / 32) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                x[i] = a[ai[i] + 4 * (g + 1)];
                y[i] = b[bi[i] + 4 * (g + 1)];
            }
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int q = h * 2 + halfwave;
            Frag b0 = right[bank][g32::slot(wave_n + lane, q)];
            Frag b1 = right[bank][g32::slot(wave_n + lane + 16, q)];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                Frag a0 = left[bank][g32::slot(wave_m + lane + 16 * i, q)];
                sum[i][0] = dot(b0, a0, sum[i][0]);
                sum[i][1] = dot(b1, a0, sum[i][1]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int u = row + wave_m + lane + 16 * i;
        int v = col + wave_n + halfwave * 8;
        if (u < m && v < n) {
            store(out + u*n + v, sum[i][0]);
            store(out + u*n + v + 16, sum[i][1]);
        }
    }
}

#define PANEL(NAME, PV) \
extern "C" __global__ __launch_bounds__(256) void NAME( \
        const Frag* a, const Frag* b, bf16* out, int m, int n, int k, \
        int stride, int start, int step, int keys) { \
    panel_product<PV>(a, b, out, m, n, k, stride, start, step, keys); \
}
PANEL(panel_qk, false)
PANEL(panel_pv, true)
#undef PANEL
#endif

// A masked element participates as -inf exactly where post_mask used to
// overwrite it. Preserve the 256-way stripe and both reduction trees.
template<int Items>
__device__ __forceinline__ void masked_row(bf16* scores, int width, int first, int valid) {
    __shared__ float maxima[8], sums[8];
    const int r = blockIdx.x, token = r / 8;
    bf16* row = scores + r * width;
    // Sliding only uses the four-item specialization with first=-2.
    const bool slide = Items == 4 && first == -2;
    const int lo = slide ? max(1 + token % 128, -valid - token / 128 * 128) : 0;
    const int hi = slide ? 513 + token % 128 : (first < 0 ? valid : first + token + 1);
    const float neg_inf = __uint_as_float(0xff800000U);
    float values[Items], largest = neg_inf;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int j = threadIdx.x + i * 256;
        float x = j >= lo && j < hi ? widen(row[j]) : neg_inf;
        values[i] = x;
        largest = fmaxf(largest, x);
    }
    largest = reduce<true, 256>(largest, maxima);
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        values[i] = __expf(values[i] - largest);
        sum += values[i];
    }
    float inv = 1.0f / reduce<false, 256>(sum, sums);
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int j = threadIdx.x + i * 256;
        if (j < width) row[j] = narrow(values[i] * inv);
    }
}
#define MASKED(N) \
extern "C" __global__ void masked_##N(bf16* scores, int width, int first, int valid) { \
    masked_row<N>(scores, width, first, valid); \
}
MASKED(4)
MASKED(8)
MASKED(16)
MASKED(24)
MASKED(32)
MASKED(40)
#undef MASKED
} // namespace att
