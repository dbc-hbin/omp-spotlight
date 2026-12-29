// Packed G32 projections. gfx12 wave32, FP32 accumulators, finite G32 parameters.
namespace g32 {
using Frag = short __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(8)));
using Pair = unsigned __attribute__((ext_vector_type(2)));

__device__ __forceinline__ Frag decode(unsigned word, float scale, float bias) {
    Frag w;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float f = float((word >> (4*i)) & 15) * scale + bias;
        // Same ties-to-even as narrow; a finite checkpoint cannot produce NaNs here.
        unsigned u = __float_as_uint(f);
        w[i] = (u + 0x7fffU + ((u >> 16) & 1)) >> 16;
    }
    return w;
}

__device__ __forceinline__ Acc dot(Frag w, Frag x, Acc a) {
    // Both operands use contiguous K octets: same permutation of the two middle
    // K quartets on gfx12. The result is transposed to store 8 adjacent columns.
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(w, x, a);
}

__device__ __forceinline__ void store(bf16* out, int row, int col, int n, Acc a) {
    Frag y;
    #pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = narrow(a[i]);
    *reinterpret_cast<Frag*>(out + row*n + col) = y;
}

// 4 octets per row. Rotate the octet index so an 8-lane LDS read spans all banks.
__device__ __forceinline__ int slot(int row, int octet) {
    return row*4 + (octet ^ ((row >> 1) & 3));
}

__device__ __forceinline__ Frag unpack_plane(unsigned word, unsigned params) {
    return decode(word, widen(bf16(params)), widen(bf16(params >> 16)));
}

// A 2W x W tile has four wave rows, each W/2 x 32. One thread stages
// two activation octets and one weight octet per G32 panel for either size.
template<unsigned W>
__device__ __forceinline__ void plane_tile(
    const Frag* __restrict__ x, const unsigned* __restrict__ codes,
    const unsigned* __restrict__ first, const unsigned* __restrict__ second,
    bf16* __restrict__ out, unsigned m, unsigned n, unsigned k) {
    __shared__ Frag xs[2][8*W], ws[2][4*W];
    const unsigned t = threadIdx.x, lane = t & 15, halfwave = (t >> 4) & 1;
    const unsigned tile_m = blockIdx.x / (n/W) * (2*W), tile_n = blockIdx.x % (n/W) * W;
    const unsigned wave_m = (t/W) * (W/2), wave_n = (t%W)/32 * 32;
    const unsigned groups = k/32, panel = (t/64)*16;
    const unsigned row = tile_m + t/4;
    const unsigned x0 = (row < m ? row : 0)*(k/8) + (t & 3);
    const unsigned x1 = (row+W < m ? row+W : 0)*(k/8) + (t & 3);
    // Each wave loads 32 consecutive words and 16 distinct scale/bias pairs.
    // Word order in a panel is [halfwave, channel, K step]. Restore octet
    // order in LDS so the two original K steps are consumed unchanged.
    const unsigned channel = (t >> 1) & 15;
    const unsigned octet = ((t >> 5) & 1) + 2*(t & 1);
    const unsigned word = (tile_n + panel)*groups*4 + (t & 63);
    const unsigned* params = tile_n < n/2 ? first : second;
    const unsigned col = tile_n < n/2 ? tile_n : tile_n - n/2;
    const unsigned param = (col + panel)*groups + channel;
    Frag top = x[x0], bottom = x[x1];
    unsigned packed = codes[word], pair = params[param];
    Acc sum[W/32][2] = {};
    #pragma unroll 2
    for (unsigned g = 0; g < groups; ++g) {
        const unsigned bank = g & 1;
        xs[bank][slot(t/4, t & 3)] = top;
        xs[bank][slot(t/4+W, t & 3)] = bottom;
        ws[bank][slot(panel + channel, octet)] = unpack_plane(packed, pair);
        __syncthreads();
        // Keep the scale/bias pair raw until the next panel, avoiding an
        // immediate wait on these loads before the current WMMA sequence.
        if (g+1 < groups) {
            top = x[x0 + 4*(g+1)];
            bottom = x[x1 + 4*(g+1)];
            packed = codes[word + 64*(g+1)];
            pair = params[param + 16*(g+1)];
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int q = 2*h + halfwave;
            Frag a = ws[bank][slot(wave_n + lane, q)];
            Frag b = ws[bank][slot(wave_n + lane + 16, q)];
            Frag v[W/32];
            #pragma unroll
            for (int i = 0; i < W/32; ++i)
                v[i] = xs[bank][slot(wave_m + lane + 16*i, q)];
            #pragma unroll
            for (int i = 0; i < W/32; ++i) {
                sum[i][0] = dot(a, v[i], sum[i][0]);
                sum[i][1] = dot(b, v[i], sum[i][1]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < W/32; ++i) {
        unsigned y = tile_m + wave_m + lane + 16*i;
        if (y < m) {
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                store(out, y, tile_n + wave_n + 16*j + 8*halfwave, n, sum[i][j]);
        }
    }
}

extern "C" __global__ __launch_bounds__(512) void layout_wide(
    const Frag* x, const unsigned* codes, const unsigned* first, const unsigned* second,
    bf16* out, int m, int n, int k) {
    plane_tile<128>(x, codes, first, second, out, m, n, k);
}

extern "C" __global__ __launch_bounds__(256) void layout_medium(
    const Frag* x, const unsigned* codes, const unsigned* first, const unsigned* second,
    bf16* out, int m, int n, int k) {
    plane_tile<64>(x, codes, first, second, out, m, n, k);
}

extern "C" __global__ __launch_bounds__(32) void layout_small(
    const Frag* __restrict__ x, const Pair* __restrict__ codes,
    const unsigned* __restrict__ first, const unsigned* __restrict__ second,
    bf16* __restrict__ out, unsigned m, unsigned n, unsigned k) {
    const unsigned t = threadIdx.x, lane = t & 15, halfwave = t >> 4;
    const unsigned row = blockIdx.x / (n/16)*32 + lane, col = blockIdx.x % (n/16)*16;
    const unsigned groups = k/32;
    const unsigned word = col*groups*2 + t;
    const unsigned* params = col < n/2 ? first : second;
    const unsigned param = (col < n/2 ? col : col - n/2)*groups + lane;
    const unsigned x0 = (row < m ? row : 0)*(k/8) + halfwave;
    const unsigned x1 = (row+16 < m ? row+16 : 0)*(k/8) + halfwave;
    Acc a = {}, b = {};
    #pragma unroll 2
    for (unsigned g = 0; g < groups; ++g) {
        Pair words = codes[word + 32*g];
        unsigned pair = params[param + 16*g];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            Frag w = unpack_plane(words[h], pair);
            a = dot(w, x[x0 + 4*g + 2*h], a);
            b = dot(w, x[x1 + 4*g + 2*h], b);
        }
    }
    if (row < m) store(out, row, col + 8*halfwave, n, a);
    if (row + 16 < m) store(out, row + 16, col + 8*halfwave, n, b);
}
} // namespace g32
