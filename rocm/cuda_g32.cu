// wmma.repack planes: [panel of 16, G32, octet % 2, channel, octet / 2].
namespace cuda_g32 {
struct Quant {
    float scale, bias;

    __device__ explicit Quant(unsigned params)
        : scale(widen(bf16(params))), bias(widen(bf16(params >> 16))) {}

    __device__ __forceinline__ unsigned pair(unsigned bits) const {
        float lo = float(bits & 15) * scale + bias;
        float hi = float((bits >> 4) & 15) * scale + bias;
        unsigned result;
        // PTX puts the first operand in the upper half. Round only after FP32 affine.
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(hi), "f"(lo));
        return result;
    }

    __device__ __forceinline__ uint4 octet(unsigned word) const {
        return make_uint4(pair(word), pair(word >> 8), pair(word >> 16), pair(word >> 24));
    }
};

template<int Rows, int Cols>
__device__ __forceinline__ void write_tile(bf16* out, unsigned row, unsigned col,
                                          unsigned m, unsigned n, float (&sum)[Rows][Cols][4]) {
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned r = row + 16*i + 8*h;
            if (r < m) {
                #pragma unroll
                for (int j = 0; j < Cols; ++j)
                    store_pair(out + r*n + col + 8*j, sum[i][j][2*h], sum[i][j][2*h+1]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void layout_small(
    const bf16* __restrict__ x, const uint2* __restrict__ codes,
    const unsigned* __restrict__ first, const unsigned* __restrict__ second,
    bf16* __restrict__ out, unsigned m, unsigned n, unsigned k) {
    const unsigned lane = threadIdx.x, channel = lane/4, offset = 2*(lane%4);
    const unsigned row = blockIdx.x / (n/16)*32 + channel, col = blockIdx.x % (n/16)*16;
    const unsigned groups = k/32;
    const unsigned local_col = col < n/2 ? col : col - n/2;
    const unsigned* params = (col < n/2 ? first : second) + local_col*groups + channel;
    codes += col*groups*2 + channel;
    float sum[2][2][4] = {};
    for (unsigned g = 0; g < groups; ++g) {
        // Each quad shares a channel and extracts its own adjacent pair per octet.
        unsigned w[2][4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            Quant q(params[16*g + 8*j]);
            uint2 even = codes[32*g + 8*j], odd = codes[32*g + 8*j + 16];
            w[j][0] = q.pair(even.x >> (4*offset));
            w[j][1] = q.pair(odd.x >> (4*offset));
            w[j][2] = q.pair(even.y >> (4*offset));
            w[j][3] = q.pair(odd.y >> (4*offset));
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            unsigned r = row + 16*i;
            const bf16* a = x + (r < m ? r : 0)*k + 32*g + offset;
            const bf16* b = x + (r+8 < m ? r+8 : 0)*k + 32*g + offset;
            #pragma unroll
            for (int h = 0; h < 4; h += 2) {
                unsigned a0 = load_pair(a + 8*h), a1 = load_pair(b + 8*h);
                unsigned a2 = load_pair(a + 8*h + 8), a3 = load_pair(b + 8*h + 8);
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    mma_bf16(sum[i][j], a0, a1, a2, a3, w[j][h], w[j][h+1]);
            }
        }
    }
    write_tile(out, row, col + offset, m, n, sum);
}

// Eight consecutive rows at a fixed octet occupy all 32 shared banks.
__device__ __forceinline__ unsigned slot(unsigned row, unsigned octet) {
    return 4*row + (octet ^ ((row >> 1) & 3));
}

// Four 8x8 matrices: low/high rows of the first octet, then of the second.
__device__ __forceinline__ uint4 fragment(const uint4* tile, unsigned row, unsigned h) {
    unsigned lane = threadIdx.x & 31;
    unsigned addr = __cvta_generic_to_shared(tile + slot(row + lane%16, h + lane/16));
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}

template<unsigned W>
__device__ __forceinline__ void plane_tile(
    const uint4* __restrict__ x, const unsigned* __restrict__ codes,
    const unsigned* __restrict__ first, const unsigned* __restrict__ second,
    bf16* __restrict__ out, unsigned m, unsigned n, unsigned k) {
    // Ping-pong medium. Wide prefetches into registers to stay below 48 KiB.
    constexpr unsigned banks = W == 64 ? 2 : 1;
    __shared__ uint4 xs[banks][8*W], ws[banks][4*W];
    const unsigned t = threadIdx.x, lane = t%32;
    const unsigned tile_m = blockIdx.x / (n/W)*(2*W), tile_n = blockIdx.x % (n/W)*W;
    const unsigned warp_m = t/W*(W/2), warp_n = t%W/32*32;
    const unsigned row = tile_m + t/4, groups = k/32;
    const unsigned x0 = (row < m ? row : 0)*(k/8) + t%4;
    const unsigned x1 = (row+W < m ? row+W : 0)*(k/8) + t%4;
    const unsigned panel = t/64*16, channel = t/2%16, octet = t/32%2 + 2*(t%2);
    const unsigned word = (tile_n + panel)*groups*4 + t%64;
    const unsigned* params = tile_n < n/2 ? first : second;
    const unsigned local_col = tile_n < n/2 ? tile_n : tile_n - n/2;
    const unsigned param = (local_col + panel)*groups + channel;
    uint4 top = x[x0], bottom = x[x1];
    unsigned packed = codes[word], pair = params[param];
    float sum[W/32][4][4] = {};
    for (unsigned g = 0; g < groups; ++g) {
        unsigned bank = g % banks;
        uint4 weights = Quant(pair).octet(packed);
        if constexpr (banks == 1) {
            if (g) __syncthreads();
        }
        xs[bank][slot(t/4, t%4)] = top;
        xs[bank][slot(t/4 + W, t%4)] = bottom;
        ws[bank][slot(panel + channel, octet)] = weights;
        __syncthreads();
        if (g+1 < groups) {
            top = x[x0 + 4*(g+1)];
            bottom = x[x1 + 4*(g+1)];
            packed = codes[word + 64*(g+1)];
            pair = params[param + 16*(g+1)];
        }
        #pragma unroll
        for (int h = 0; h < 4; h += 2) {
            uint4 b0 = fragment(ws[bank], warp_n, h);
            uint4 b1 = fragment(ws[bank], warp_n + 16, h);
            #pragma unroll
            for (int i = 0; i < W/32; ++i) {
                uint4 a = fragment(xs[bank], warp_m + 16*i, h);
                mma_bf16(sum[i][0], a.x, a.y, a.z, a.w, b0.x, b0.z);
                mma_bf16(sum[i][1], a.x, a.y, a.z, a.w, b0.y, b0.w);
                mma_bf16(sum[i][2], a.x, a.y, a.z, a.w, b1.x, b1.z);
                mma_bf16(sum[i][3], a.x, a.y, a.z, a.w, b1.y, b1.w);
            }
        }
    }
    write_tile(out, tile_m + warp_m + lane/4, tile_n + warp_n + 2*(lane%4), m, n, sum);
}

extern "C" __global__ __launch_bounds__(256) void layout_medium(
    const uint4* x, const unsigned* codes, const unsigned* first, const unsigned* second,
    bf16* out, int m, int n, int k) {
    plane_tile<64>(x, codes, first, second, out, m, n, k);
}

extern "C" __global__ __launch_bounds__(512) void layout_wide(
    const uint4* x, const unsigned* codes, const unsigned* first, const unsigned* second,
    bf16* out, int m, int n, int k) {
    plane_tile<128>(x, codes, first, second, out, m, n, k);
}
} // namespace cuda_g32
