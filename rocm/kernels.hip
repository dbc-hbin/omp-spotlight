// Header-free HIPRTC source for gfx1201 (wave32).
using bf16 = unsigned short;

__device__ __forceinline__ float widen(bf16 value) {
    return __uint_as_float(unsigned(value) << 16);
}

__device__ __forceinline__ bf16 narrow(float value) {
    unsigned bits = __float_as_uint(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}

template<bool Maximum>
__device__ __forceinline__ float combine(float a, float b) {
    return Maximum ? fmaxf(a, b) : a + b;
}

// Each wave reduces the same small list of partials, so no broadcast barrier.
// Separate scratch for successive calls prevents cross-wave reuse races.
template<bool Maximum, int Threads>
__device__ __forceinline__ float reduce(float x, float* scratch) {
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        x = combine<Maximum>(x, __shfl_xor(x, d, 32));
    if (lane == 0) scratch[threadIdx.x / 32] = x;
    __syncthreads();
    x = scratch[lane % (Threads / 32)];
    #pragma unroll
    for (int d = Threads / 64; d; d >>= 1)
        x = combine<Maximum>(x, __shfl_xor(x, d, 32));
    return x;
}

template<int Items>
__device__ __forceinline__ void softmax_row(bf16* scores, int keys, int past, int sliding) {
    __shared__ float maxima[8], sums[8];
    bf16* row = scores + (unsigned long long)blockIdx.x * keys;
    int pos = past + (sliding == 2 ? int((blockIdx.x / 8) % 128) : int(blockIdx.x / 8));
    int lo = past >= 0 && sliding ? pos - 511 : 0;
    int hi = past < 0 ? keys : pos + 1;
    const float neg_inf = __uint_as_float(0xff800000U);
    float values[Items], largest = neg_inf;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int k = threadIdx.x + i * 256;
        float x = k >= lo && k < hi && k < keys ? widen(row[k]) : neg_inf;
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
        int k = threadIdx.x + i * 256;
        if (k < keys) row[k] = narrow(values[i] * inv);
    }
}

#define SOFTMAX(N) \
extern "C" __global__ void softmax_##N(bf16* scores, int keys, int past, int sliding) { \
    softmax_row<N>(scores, keys, past, sliding); \
}
SOFTMAX(4)
SOFTMAX(8)
SOFTMAX(16)
SOFTMAX(24)
SOFTMAX(32)
SOFTMAX(40)

template<int Half>
__device__ __forceinline__ void rotate_row(const bf16* x, const bf16* weight,
                                          const float* cos, const float* sin,
                                          bf16* out, int heads, int pairs) {
    __shared__ float sums[Half / 32];
    int j = threadIdx.x;
    unsigned long long offset = (unsigned long long)blockIdx.x * (2 * Half) + j;
    float a = widen(x[offset]), b = widen(x[offset + Half]);
    float ss = reduce<false, Half>(a * a + b * b, sums);
    float inv = rsqrtf(ss / (2 * Half) + 1.0e-6f);
    bf16 left = narrow((a * inv) * widen(weight[j]));
    bf16 right = narrow((b * inv) * widen(weight[j + Half]));
    if (j < pairs) {
        unsigned long long index = (unsigned long long)(blockIdx.x / heads) * pairs + j;
        float c = cos[index], s = sin[index];
        a = widen(left);
        b = widen(right);
        left = narrow(a * c - b * s);
        right = narrow(b * c + a * s);
    }
    out[offset] = left;
    out[offset + Half] = right;
}

extern "C" __global__ void rotate_norm(const bf16* x, const bf16* weight,
                                       const float* cos, const float* sin,
                                       bf16* out, int heads, int pairs) {
    if (blockDim.x == 128)
        rotate_row<128>(x, weight, cos, sin, out, heads, pairs);
    else
        rotate_row<256>(x, weight, cos, sin, out, heads, pairs);
}

// G32 affine unpack. One thread writes eight adjacent BF16 values. A single
// row can also represent the concatenation of every matrix in a decoder layer.
extern "C" __global__ void unpack32(const unsigned* data, bf16* output, int words, int total) {
    int t = blockIdx.x * 256 + threadIdx.x;
    if (t >= total) return;
    int row = t / words;
    int col = t - row * words;
    const unsigned* base = data + row * (words + words / 4);
    const bf16* params = reinterpret_cast<const bf16*>(base + words);
    const float scale = widen(params[col / 4]);
    const float bias = widen(params[words / 4 + col / 4]);
    unsigned codes = base[col];
    using Vec = unsigned short __attribute__((ext_vector_type(8)));
    Vec result;
    #pragma unroll
    for (int j=0; j<8; ++j) result[j] = narrow(float((codes >> (j*4)) & 15) * scale + bias);
    reinterpret_cast<Vec*>(output)[t] = result;
}

// Avoid two activation-sized temporaries in the MLP. The lookup preserves
// PyTorch's BF16 GELU rounding, including negative values near zero.
extern "C" __global__ void gelu_mul(bf16* gate, const bf16* up, const bf16* gelu, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) gate[i] = narrow(widen(gelu[gate[i]]) * widen(up[i]));
}
