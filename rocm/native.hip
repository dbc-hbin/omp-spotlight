// Shared header-free HIPRTC and NVRTC kernels. Each reduction uses a full warp.
using bf16 = unsigned short;

__device__ __forceinline__ float widen(bf16 value) {
    return __uint_as_float(unsigned(value) << 16);
}

__device__ __forceinline__ bf16 narrow(float value) {
    unsigned bits = __float_as_uint(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}

#ifdef SPOTLIGHT_CUDA
__device__ __forceinline__ unsigned load_pair(const bf16* p) {
    return *reinterpret_cast<const unsigned*>(p);
}

__device__ __forceinline__ void store_pair(bf16* p, float x, float y) {
    *reinterpret_cast<unsigned*>(p) = unsigned(narrow(x)) | (unsigned(narrow(y)) << 16);
}

// A lane owns two columns of rows lane/4 and lane/4+8. Both input
// fragments pack adjacent K values; the accumulator stays FP32 across K.
__device__ __forceinline__ void mma_bf16(
        float (&sum)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
        unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ float warp_xor(float x, int d) {
#ifdef SPOTLIGHT_CUDA
    return __shfl_xor_sync(0xffffffffu, x, d, 32);
#else
    return __shfl_xor(x, d, 32);
#endif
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
        x = combine<Maximum>(x, warp_xor(x, d));
    if (lane == 0) scratch[threadIdx.x / 32] = x;
    __syncthreads();
    x = scratch[lane % (Threads / 32)];
    #pragma unroll
    for (int d = Threads / 64; d; d >>= 1)
        x = combine<Maximum>(x, warp_xor(x, d));
    return x;
}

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
    struct alignas(16) Vec { bf16 v[8]; };
    Vec result;
    #pragma unroll
    for (int j=0; j<8; ++j) result.v[j] = narrow(float((codes >> (j*4)) & 15) * scale + bias);
    reinterpret_cast<Vec*>(output)[t] = result;
}

// Normalize a row and optionally add its gated residual, without a workspace.
extern "C" __global__ void rms(const bf16* x, const bf16* w, bf16* y, int width,
                                 const bf16* residual, const bf16* factor) {
    __shared__ float sums[8];
    int i = blockIdx.x*width + threadIdx.x;
    float vals[6], s=0;
    #pragma unroll
    for(int j=0;j<6;j++) {
        float a=j*256+threadIdx.x<width ? widen(x[i+j*256]) : 0;
        vals[j]=a;
        s+=a*a;
    }
    float inv=rsqrtf(reduce<false,256>(s,sums)/width+1.e-6f);
    #pragma unroll
    for(int j=0;j<6;j++) {
        if (j*256+threadIdx.x>=width) continue;
        int pos=i+j*256;
        bf16 b=narrow((vals[j]*inv)*(w?widen(w[j*256+threadIdx.x]):1));
        if(residual) b=narrow(widen(b)+widen(residual[pos]));
        y[pos]=factor?narrow(widen(b)*widen(*factor)):b;
    }
}

extern "C" __global__ void prepare_extra(bf16* x,const bf16* w,const bf16* extra, int rows) {
    __shared__ float sums[8];
    int i=blockIdx.x*256+threadIdx.x;
    float a=widen(narrow(widen(x[i])*0.02551551815f));
    float inv=rsqrtf(reduce<false,256>(a*a,sums)/256+1.e-6f);
    bf16 b=narrow(a*inv*widen(w[threadIdx.x]));
    x[i]=narrow(widen(narrow(widen(b)+widen(extra[i])*16))*0.707106781187f);
}

extern "C" __global__ void gated(bf16* g,const bf16* u,int n) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n)return;
    float z=widen(g[i]);
    g[i]=narrow(widen(narrow(.5f*z*(1.f+tanhf(.7978845608f*z*(1.f+.044715f*z*z)))))*widen(u[i]));
}

extern "C" __global__ void layer_gate(bf16* gate,const bf16* extra,const int* ids,int layer,int width){
    int i=blockIdx.x*256+threadIdx.x;
    int j=ids[blockIdx.x]*width+layer*256+threadIdx.x;
    float z=widen(gate[i]);
    gate[i]=narrow(widen(narrow(.5f*z*(1.f+tanhf(.7978845608f*z*(1.f+.044715f*z*z)))))*widen(extra[j]));
}

template<int Rank>
__device__ __forceinline__ void delta_row(bf16* out,const bf16* x,const float* a,const float* b,int width) {
    __shared__ float sums[Rank][8];
    float z[Rank]={};int t=threadIdx.x;
    for(int i=t;i<1536;i+=256){
        float v=widen(x[blockIdx.x*1536+i]);
        #pragma unroll
        for(int r=0;r<Rank;++r) z[r]+=v*a[Rank*i+r];
    }
    #pragma unroll
    for(int r=0;r<Rank;r++)z[r]=reduce<false,256>(z[r],sums[r]);
    for(int i=t;i<width;i+=256){
        int idx=blockIdx.x*width+i;
        float d=0;
        #pragma unroll
        for(int r=0;r<Rank;++r)d+=z[r]*b[r*width+i];
        out[idx]=narrow(widen(out[idx])+d);
    }
}

extern "C" __global__ void delta(bf16* out,const bf16* x,const float* a,const float* b,int width,int rank) {
    if(rank==4) delta_row<4>(out,x,a,b,width);
    else if(rank==8) delta_row<8>(out,x,a,b,width);
    else delta_row<12>(out,x,a,b,width);
}

// All eight Q heads share K and V. Blocks of 16 positions by 64 keys;
// causal bands use a common slab of up to 640 keys per 128 prompt positions.
namespace att {
#ifndef SPOTLIGHT_CUDA
using Frag = short __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ Acc dot(Frag w,Frag x,Acc a){
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(w,x,a);
}
__device__ __forceinline__ void store(bf16* p,Acc a){
    Frag f;
    for(int i=0;i<8;i++)f[i]=narrow(a[i]);
    *reinterpret_cast<Frag*>(p)=f;
}
// Each wave computes a 32x32 tile. K is row-major; V is tiled-transposed on write.
extern "C" __global__ void product(const bf16* a,const bf16* b,bf16* out,
        int m,int n,int k,int stride,int start,int step,int keys,int second) {
    int wave=threadIdx.x/32;
    int lane=threadIdx.x%16,half=(threadIdx.x/16)%2;
    int r=blockIdx.x/(n/64)*64+32*(wave/2);
    int col=blockIdx.x%(n/64)*64+32*(wave%2);
    int shift=start+(r/1024)*step;
    const bf16* aa=a+(r+lane<m ? r+lane : 0)*k;
    const bf16* ab=a+(r+lane+16<m?r+lane+16:0)*k;
    int p=col+lane;
    const bf16* ba=b+(second?p*stride+shift:((p+shift<keys && p+shift>=0)?(p+shift)*stride:0));
    const bf16* bb=b+(second?(p+16)*stride+shift:((p+16+shift<keys && p+16+shift>=0)?(p+16+shift)*stride:0));
    Acc y0={},y1={},y2={},y3={};
    #pragma unroll 4
    for(int j=0;j<k;j+=16){
        int i=j+half*8;
        Frag a0=*reinterpret_cast<const Frag*>(aa+i),a1=*reinterpret_cast<const Frag*>(ab+i);
        Frag b0=*reinterpret_cast<const Frag*>(ba+i),b1=*reinterpret_cast<const Frag*>(bb+i);
        y0=dot(b0,a0,y0);y1=dot(b1,a0,y1);y2=dot(b0,a1,y2);y3=dot(b1,a1,y3);
    }
    int offset=(r+lane)*n+col+half*8;
    if(r+lane<m){store(out+offset,y0);store(out+offset+16,y1);}
    if(r+lane+16<m){store(out+offset+16*n,y2);store(out+offset+16*n+16,y3);}
}
#endif
extern "C" __global__ void transpose(const bf16* v,bf16* out,int rows,int stride,int dim,int pad){
    __shared__ bf16 sm[32][34];
    int x=blockIdx.x%(dim/32)*32,y=blockIdx.x/(dim/32)*32;
    int a=threadIdx.x%32,b=threadIdx.x/32;
    for(int j=b;j<32;j+=8){
        int row=y+j-pad;
        sm[j][a]=(row>=0 && row<rows)?v[row*dim+x+a]:0;
    }
    __syncthreads();
    for(int j=b;j<32;j+=8)out[(x+j)*stride+y+a]=sm[a][j];
}
} // namespace att

extern "C" __global__ void scale_input(const bf16* x,bf16* y){
    int i=blockIdx.x*256+threadIdx.x;
    y[i]=narrow(widen(x[i])*39.191835885f);
}
extern "C" __global__ void lookup_input(bf16* out,const bf16* in,const int* idx){
    int i=blockIdx.x*256+threadIdx.x;
    out[i]=in[idx[i/1536]*1536+i%1536];
}
