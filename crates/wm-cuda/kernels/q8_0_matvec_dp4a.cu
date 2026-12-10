// Q8_0 x int8-activation matvec with DP4A, T = 1..4 tokens (ROADMAP H4).
//
// Activations: wm_quantize_x_q8 turns x[T][k] f32 into int8 per 32-value block with an f32 scale (d = amax/127),
// laid out xq[T][k] int8 + xd[T][k/32] f32. Weights: ggml Q8_0 rows (34-byte blocks, 2-byte aligned).
// Work split: 4 lanes per weight block (8 weights each), so one warp covers 8 consecutive blocks = 272 contiguous
// bytes per load step; ROWS warps per CTA, one row per warp. Each lane's 8 weights are 4 x u16 loads packed into
// two int32 for two DP4A per token; the block's partial is scaled by d_w * d_x[t].
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>

namespace {
constexpr int QK = 32, BB = 34, WARPS = 4;

__global__ void quantize_x_k(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd, int n_blocks) {
    // one warp per 32-value block: lane i owns value i
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const float v = x[(size_t) b * QK + lane];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    xq[(size_t) b * QK + lane] = (int8_t) __float2int_rn(v * id);
    if (lane == 0) xd[b] = d;
}

// Planes puts all signed quants first, then all original fp16 scales. Four lanes still
// own each block, preserving the DP4A groupings and floating-point reduction order.
template <int T, bool Planes = false, int RowsPerCTA = WARPS, bool SwiGLU = false>
__global__ void q8_0_matvec_dp4a_k(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                   float* __restrict__ y, int rows, int k, const uint8_t* __restrict__ gate = nullptr,
                                   float* __restrict__ y2 = nullptr) {
    static_assert(!SwiGLU || (T == 1 && Planes));
    const int row = blockIdx.x * RowsPerCTA + threadIdx.y;
    if (row >= rows) return;
    const int lane = threadIdx.x, nb = k / QK, sub = lane & 3;
    float acc[T];
    float gate_acc = 0.f;
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const size_t block = (size_t) row * nb + b;
        unsigned short scale;
        int2 weights;
        if constexpr (Planes) {
            scale = __ldg((const unsigned short*) (w + (size_t) rows * k) + block);
            weights = __ldg((const int2*) (w + block * QK) + sub);
        } else {
            const uint8_t* blk = w + block * BB;
            scale = __ldg((const unsigned short*) blk);
            const unsigned short* q16 = (const unsigned short*) (blk + 2 + 8 * sub);
            weights.x = (int) __ldg(q16) | ((int) __ldg(q16 + 1) << 16);
            weights.y = (int) __ldg(q16 + 2) | ((int) __ldg(q16 + 3) << 16);
        }
        const float dw = __half2float(__ushort_as_half(scale));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int2 xv = __ldg((const int2*) (xq + (size_t) t * k + (size_t) b * QK + 8 * sub));
            int s = __dp4a(weights.x, xv.x, 0);
            s = __dp4a(weights.y, xv.y, s);
            const float dx = __ldg(xd + (size_t) t * nb + b);
            acc[t] += dw * dx * (float) s;
            if constexpr (SwiGLU) {
                const int2 g = __ldg((const int2*) (gate + block * QK) + sub);
                const unsigned short scale_g = __ldg((const unsigned short*) (gate + (size_t) rows * k) + block);
                const float dg = __half2float(__ushort_as_half(scale_g));
                gate_acc += dg * dx * (float) __dp4a(g.y, xv.y, __dp4a(g.x, xv.x, 0));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if constexpr (SwiGLU) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) gate_acc += __shfl_xor_sync(0xffffffffu, gate_acc, o);
            if (lane == 0) y[row] = gate_acc * (1.f / (1.f + __expf(-gate_acc))) * v;
        } else if (lane == 0) {
            y[(size_t) t * rows + row] = v;
            if (y2 != nullptr) y2[(size_t) t * rows + row] = v;   // E051: second copy (e.g. a mapped exchange slot)
        }
    }
}

// E085: planar T-row matvec with the activations staged in shared memory once per persistent CTA (T >= 2). The
// T-row kernel above issues T x-loads + T scale loads per 8 weight bytes (load-instruction bound at T = 4: the
// head takes 1.57 ms at T = 4 vs 1.02 ms at T = 1). Same per-row arithmetic and reduction order: bit-identical.
template <int T>
__global__ void __launch_bounds__(256) q8p_t_smem_k(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                   float* __restrict__ y, int rows, int k) {
    extern __shared__ int4 smem4[];
    int8_t* xs = (int8_t*) smem4;
    const int nb = k / QK;
    float* ds = (float*) (xs + (size_t) T * k);
    const int tid = threadIdx.y * 32 + threadIdx.x, nth = blockDim.x * blockDim.y;
    for (int i = tid; i < T * k / 16; i += nth) smem4[i] = __ldg((const int4*) xq + i);
    for (int i = tid; i < T * nb; i += nth) ds[i] = __ldg(xd + i);
    __syncthreads();
    const int lane = threadIdx.x, sub = lane & 3;
    for (int row = blockIdx.x * blockDim.y + threadIdx.y; row < rows; row += gridDim.x * blockDim.y) {
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.f;
        for (int b = lane >> 2; b < nb; b += 8) {
            const size_t block = (size_t) row * nb + b;
            const unsigned short scale = __ldg((const unsigned short*) (w + (size_t) rows * k) + block);
            const int2 weights = __ldg((const int2*) (w + block * QK) + sub);
            const float dw = __half2float(__ushort_as_half(scale));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int2 xv = *(const int2*) (xs + (size_t) t * k + (size_t) b * QK + 8 * sub);
                int s = __dp4a(weights.x, xv.x, 0);
                s = __dp4a(weights.y, xv.y, s);
                const float dx = ds[t * nb + b];
                acc[t] += dw * dx * (float) s;
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) y[(size_t) t * rows + row] = v;
        }
    }
}

int q8t_smem_on() {
    static int on = -1;
    if (on < 0) {
        const char* v = getenv("WM_Q8T_SMEM");
        on = !(v && v[0] == '0');
    }
    return on;
}
int sm_count() {
    static int n = 0;
    if (n == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        if (n <= 0) n = 20;
    }
    return n;
}
}  // namespace

extern "C" int wm_quantize_x_q8(const float* x, int8_t* xq, float* xd, int n, void* stream) {
    if (n % QK != 0) return 1;
    const int nb = n / QK, per = 8;   // 8 warps per CTA
    quantize_x_k<<<(nb + per - 1) / per, 32 * per, 0, (cudaStream_t) stream>>>(x, xq, xd, nb);
    return (int) cudaGetLastError();
}

extern "C" int wm_q8_planes_matvec(const uint8_t* w, const int8_t* xq, const float* xd, float* y, int rows, int k, void* stream) {
    q8_0_matvec_dp4a_k<1, true><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(w, xq, xd, y, rows, k);
    return (int) cudaGetLastError();
}

extern "C" int wm_q8_planes_swiglu(const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd, float* a, int rows, int k, void* stream) {
    q8_0_matvec_dp4a_k<1, true, WARPS, true><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(up, xq, xd, a, rows, k, gate);
    return (int) cudaGetLastError();
}

extern "C" int wm_q8_0_matvec_dp4a(const void* w, const int8_t* xq, const float* xd, float* y, int rows, int k, int t, void* stream) {
    if (k % QK != 0 || t < 1 || t > 4) return 1;
    const dim3 blk(32, WARPS), grid((rows + WARPS - 1) / WARPS);
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* wb = (const uint8_t*) w;
    switch (t) {
        case 1: q8_0_matvec_dp4a_k<1><<<grid, blk, 0, s>>>(wb, xq, xd, y, rows, k); break;
        case 2: q8_0_matvec_dp4a_k<2><<<grid, blk, 0, s>>>(wb, xq, xd, y, rows, k); break;
        case 3: q8_0_matvec_dp4a_k<3><<<grid, blk, 0, s>>>(wb, xq, xd, y, rows, k); break;
        case 4: q8_0_matvec_dp4a_k<4><<<grid, blk, 0, s>>>(wb, xq, xd, y, rows, k); break;
    }
    return (int) cudaGetLastError();
}

// E051: planar T=1 matvec writing y and an identical copy y2 (the next all-reduce slot in mapped host memory).
extern "C" int wm_q8_planes_matvec2(const uint8_t* w, const int8_t* xq, const float* xd, float* y, float* y2, int rows, int k, void* stream) {
    q8_0_matvec_dp4a_k<1, true><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(w, xq, xd, y, rows, k, nullptr, y2);
    return (int) cudaGetLastError();
}

// Verifier pricing (OPTIMIZATION_TRIALS, large experiment step 1): planar matvec over T = 1..4 rows; xq [T][k], xd [T][k/32],
// y [T][rows]. Each row's accumulation order equals the T = 1 kernel's, so every output is bit-identical to it.
extern "C" int wm_q8_planes_matvec_t(const uint8_t* w, const int8_t* xq, const float* xd, float* y, int rows, int k, int t, void* stream) {
    const dim3 grid((rows + WARPS - 1) / WARPS), blk(32, WARPS);
    cudaStream_t s = (cudaStream_t) stream;
    const size_t smem = (size_t) t * k + (size_t) t * (k / QK) * 4;
    if (t >= 2 && q8t_smem_on() && smem <= 48 * 1024 && k % 16 == 0) {
        const dim3 b2(32, 8);
        const int g2 = min((rows + 7) / 8, sm_count() * 8);
        switch (t) {
            case 2: q8p_t_smem_k<2><<<g2, b2, smem, s>>>(w, xq, xd, y, rows, k); break;
            case 3: q8p_t_smem_k<3><<<g2, b2, smem, s>>>(w, xq, xd, y, rows, k); break;
            case 4: q8p_t_smem_k<4><<<g2, b2, smem, s>>>(w, xq, xd, y, rows, k); break;
            case 5: q8p_t_smem_k<5><<<g2, b2, smem, s>>>(w, xq, xd, y, rows, k); break;
            case 6: q8p_t_smem_k<6><<<g2, b2, smem, s>>>(w, xq, xd, y, rows, k); break;
            case 7: q8p_t_smem_k<7><<<g2, b2, smem, s>>>(w, xq, xd, y, rows, k); break;
            case 8: q8p_t_smem_k<8><<<g2, b2, smem, s>>>(w, xq, xd, y, rows, k); break;
            default: return 1;
        }
        return (int) cudaGetLastError();
    }
    switch (t) {
        case 1: q8_0_matvec_dp4a_k<1, true><<<grid, blk, 0, s>>>(w, xq, xd, y, rows, k); break;
        case 2: q8_0_matvec_dp4a_k<2, true><<<grid, blk, 0, s>>>(w, xq, xd, y, rows, k); break;
        case 3: q8_0_matvec_dp4a_k<3, true><<<grid, blk, 0, s>>>(w, xq, xd, y, rows, k); break;
        case 4: q8_0_matvec_dp4a_k<4, true><<<grid, blk, 0, s>>>(w, xq, xd, y, rows, k); break;
        case 5: q8_0_matvec_dp4a_k<5, true><<<grid, blk, 0, s>>>(w, xq, xd, y, rows, k); break;
        case 6: q8_0_matvec_dp4a_k<6, true><<<grid, blk, 0, s>>>(w, xq, xd, y, rows, k); break;
        case 7: q8_0_matvec_dp4a_k<7, true><<<grid, blk, 0, s>>>(w, xq, xd, y, rows, k); break;
        case 8: q8_0_matvec_dp4a_k<8, true><<<grid, blk, 0, s>>>(w, xq, xd, y, rows, k); break;
        default: return 1;
    }
    return (int) cudaGetLastError();
}
