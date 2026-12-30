namespace cuda_att {
// QK shifts key rows, whereas PV shifts along the padded transpose's K axis.
// Invalid keys read row zero, as in HIP; masked_* owns the visibility rules.
__device__ __forceinline__ int rhs_offset(bool pv, int col, int shift, int stride, int keys) {
    if (pv) return col * stride + shift;
    int key = col + shift;
    return key >= 0 && key < keys ? key * stride : 0;
}

// A warp computes 32 columns. Each group of four lanes owns two rows of
// each m16n8 accumulator, with two adjacent output columns per lane.
template<int Rows>
struct WarpTile {
    float sum[Rows / 16][4][4];

    __device__ __forceinline__ void accumulate(const bf16* const (&a)[Rows / 8],
                                               const bf16* const (&b)[4], int p) {
        unsigned y[4][2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            y[j][0] = load_pair(b[j] + p);
            y[j][1] = load_pair(b[j] + p + 8);
        }
        #pragma unroll
        for (int i = 0; i < Rows / 16; ++i) {
            const bf16* x = a[2*i] + p;
            const bf16* z = a[2*i+1] + p;
            unsigned x0 = load_pair(x), x1 = load_pair(z);
            unsigned x2 = load_pair(x + 8), x3 = load_pair(z + 8);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                mma_bf16(sum[i][j], x0, x1, x2, x3, y[j][0], y[j][1]);
        }
    }

    template<class Output>
    __device__ __forceinline__ void write(Output* out, int row, int col, int m, int n) const {
        #pragma unroll
        for (int i = 0; i < Rows / 8; ++i) {
            int r = row + i * 8 + (threadIdx.x & 31) / 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = col + j * 8 + (threadIdx.x & 3) * 2;
                if (r < m && c < n) {
                    const float* d = sum[i / 2][j] + (i & 1) * 2;
                    Output* dest = out + r * n + c;
                    if constexpr (sizeof(Output) == sizeof(bf16)) {
                        store_pair(dest, d[0], d[1]);
                    } else {
                        dest[0] = d[0];
                        dest[1] = d[1];
                    }
                }
            }
        }
    }
};

template<class Output>
__device__ __forceinline__ void direct(const bf16* a, const bf16* b, Output* out,
        int row, int col, int m, int n, int k, int stride, int shift, int keys, bool pv) {
    const int group = (threadIdx.x & 31) / 4;
    const bf16 *left[4], *right[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = row + i * 8 + group;
        int c = col + i * 8 + group;
        left[i] = a + (r < m ? r * k : 0);
        right[i] = b + rhs_offset(pv, c, shift, stride, keys);
    }
    WarpTile<32> tile = {};
    // Head dimensions and padded score widths are multiples of 64.
    for (int base = 0; base < k; base += 64) {
        #pragma unroll
        for (int p = 0; p < 64; p += 16)
            tile.accumulate(left, right, base + p + (threadIdx.x & 3) * 2);
    }
    tile.write(out, row, col, m, n);
}

extern "C" __global__ __launch_bounds__(128) void product(
        const bf16* a, const bf16* b, bf16* out, int m, int n, int k,
        int stride, int start, int step, int keys, int second) {
    int warp = threadIdx.x / 32;
    int row = blockIdx.x / (n / 64) * 64 + warp / 2 * 32;
    int col = blockIdx.x % (n / 64) * 64 + warp % 2 * 32;
    direct(a, b, out, row, col, m, n, k, stride, start + row / 1024 * step, keys, second != 0);
}

extern "C" __global__ __launch_bounds__(32) void feature_logits(
        const bf16* q, const bf16* k, float* out, int rows, int keys, int pitch) {
    int row = blockIdx.x / (pitch / 32) * 32;
    int col = blockIdx.x % (pitch / 32) * 32;
    direct(q, k, out, row, col, rows, pitch, 512, 512, 0, keys, false);
}

// Two threads stage a 16-element row. Padding to 12 words lets the eight
// lane groups read four distinct banks each for a packed-pair load.
using Octet = uint4;

template<bool PV>
__device__ __forceinline__ void panel(const bf16* a, const bf16* b, bf16* out,
        int m, int n, int k, int stride, int start, int step, int keys) {
    __shared__ __align__(16) bf16 left[2][128][24], right[2][128][24];
    const int t = threadIdx.x, warp = t / 32, group = (t & 31) / 4;
    const int tiles = (n + 127) / 128;
    const int row = blockIdx.x / tiles * 128, col = blockIdx.x % tiles * 128;
    const int shift = start + row / 1024 * step;
    const int r = row + t / 2, c = col + t / 2;
    const int half = (t & 1) * 8;
    const Octet* x = reinterpret_cast<const Octet*>(a + (r < m ? r * k : 0) + half);
    const Octet* y = reinterpret_cast<const Octet*>(b + rhs_offset(PV, c, shift, stride, keys) + half);
    const int wr = warp / 4 * 64, wc = warp % 4 * 32;
    WarpTile<64> tile = {};
    Octet ax = *x, by = *y;
    #pragma unroll 1
    for (int p = 0; p < k; p += 16) {
        int bank = (p / 16) & 1;
        *reinterpret_cast<Octet*>(&left[bank][t / 2][half]) = ax;
        *reinterpret_cast<Octet*>(&right[bank][t / 2][half]) = by;
        // Alternating banks protect the preceding tile during this write.
        __syncthreads();
        if (p + 16 < k) {
            ax = x[p / 8 + 2];
            by = y[p / 8 + 2];
        }
        const bf16 *lhs[8], *rhs[4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) lhs[i] = left[bank][wr + group + i * 8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) rhs[i] = right[bank][wc + group + i * 8];
        tile.accumulate(lhs, rhs, (t & 3) * 2);
    }
    tile.write(out, row + wr, col + wc, m, n);
}

extern "C" __global__ __launch_bounds__(256) void panel_qk(
        const bf16* a, const bf16* b, bf16* out, int m, int n, int k,
        int stride, int start, int step, int keys) {
    panel<false>(a, b, out, m, n, k, stride, start, step, keys);
}

extern "C" __global__ __launch_bounds__(256) void panel_pv(
        const bf16* a, const bf16* b, bf16* out, int m, int n, int k,
        int stride, int start, int step, int keys) {
    panel<true>(a, b, out, m, n, k, stride, start, step, keys);
}
} // namespace cuda_att
