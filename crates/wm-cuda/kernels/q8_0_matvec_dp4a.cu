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
#include <cstring>

namespace {
constexpr int QK = 32, BB = 34, WARPS = 4;

// E091: extra int8 residual passes of the activations (WM_ACT=x2|x3): plane p has the layout of pass 1 (q [T][k],
// d [T][k/32]); x = d1 q1 + d2 q2 (+ d3 q3).
struct MP {
    const int8_t* q[2];
    const float* d[2];
};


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

// E091: pass 1 exactly as quantize_x_k, then NP - 1 residual passes, each with its own scale
template <int NP>
__global__ void quantize_x_mp_k(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd, int n_blocks, MP mp) {
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const float v = x[(size_t) b * QK + lane];
    float r = v;
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        float a = fabsf(r);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        const float d = a / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        const int q = __float2int_rn(r * id);
        int8_t* qo = p == 0 ? xq : (int8_t*) mp.q[p - 1];
        float* dout = p == 0 ? xd : (float*) mp.d[p - 1];
        qo[(size_t) b * QK + lane] = (int8_t) q;
        if (lane == 0) dout[b] = d;
        r = r - (float) q * d;
    }
}

// Planes puts all signed quants first, then all original fp16 scales. Four lanes still
// own each block, preserving the DP4A groupings and floating-point reduction order.
// E089: F = f32 activations (WM_ACT=f32): the same lanes and blocks, the int8 weights times the unrounded x (xf) in
// fixed order, the block partial scaled by d_w only.
__device__ __forceinline__ float dot8_f32(int2 wv, const float* __restrict__ xp) {
    const float4 a = __ldg((const float4*) xp), c = __ldg((const float4*) (xp + 4));
    float p = (float) (int8_t) (wv.x) * a.x;
    p = fmaf((float) (int8_t) (wv.x >> 8), a.y, p);
    p = fmaf((float) (int8_t) (wv.x >> 16), a.z, p);
    p = fmaf((float) (int8_t) (wv.x >> 24), a.w, p);
    p = fmaf((float) (int8_t) (wv.y), c.x, p);
    p = fmaf((float) (int8_t) (wv.y >> 8), c.y, p);
    p = fmaf((float) (int8_t) (wv.y >> 16), c.z, p);
    return fmaf((float) (int8_t) (wv.y >> 24), c.w, p);
}

template <int T, bool Planes = false, int RowsPerCTA = WARPS, bool SwiGLU = false, bool F = false, int NP = 1>
__global__ void q8_0_matvec_dp4a_k(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                   float* __restrict__ y, int rows, int k, const uint8_t* __restrict__ gate = nullptr,
                                   float* __restrict__ y2 = nullptr, const float* __restrict__ xf = nullptr, MP mp = MP{}) {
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
            if constexpr (F) {
                const float* xp = xf + (size_t) t * k + (size_t) b * QK + 8 * sub;
                acc[t] += dw * dot8_f32(weights, xp);
                if constexpr (SwiGLU) {
                    const int2 g = __ldg((const int2*) (gate + block * QK) + sub);
                    const unsigned short scale_g = __ldg((const unsigned short*) (gate + (size_t) rows * k) + block);
                    gate_acc += __half2float(__ushort_as_half(scale_g)) * dot8_f32(g, xp);
                }
                continue;
            }
            const int2 xv = __ldg((const int2*) (xq + (size_t) t * k + (size_t) b * QK + 8 * sub));
            int s = __dp4a(weights.x, xv.x, 0);
            s = __dp4a(weights.y, xv.y, s);
            const float dx = __ldg(xd + (size_t) t * nb + b);
            if constexpr (NP == 1) {
                acc[t] += dw * dx * (float) s;
            } else {
                float part = dx * (float) s;
#pragma unroll
                for (int p = 0; p < NP - 1; ++p) {
                    const int2 xp = __ldg((const int2*) (mp.q[p] + (size_t) t * k + (size_t) b * QK + 8 * sub));
                    part += __ldg(mp.d[p] + (size_t) t * nb + b) * (float) __dp4a(weights.y, xp.y, __dp4a(weights.x, xp.x, 0));
                }
                acc[t] += dw * part;
            }
            if constexpr (SwiGLU) {
                const int2 g = __ldg((const int2*) (gate + block * QK) + sub);
                const unsigned short scale_g = __ldg((const unsigned short*) (gate + (size_t) rows * k) + block);
                const float dg = __half2float(__ushort_as_half(scale_g));
                if constexpr (NP == 1) {
                    gate_acc += dg * dx * (float) __dp4a(g.y, xv.y, __dp4a(g.x, xv.x, 0));
                } else {
                    float part = dx * (float) __dp4a(g.y, xv.y, __dp4a(g.x, xv.x, 0));
#pragma unroll
                    for (int p = 0; p < NP - 1; ++p) {
                        const int2 xp = __ldg((const int2*) (mp.q[p] + (size_t) t * k + (size_t) b * QK + 8 * sub));
                        part += __ldg(mp.d[p] + (size_t) t * nb + b) * (float) __dp4a(g.y, xp.y, __dp4a(g.x, xp.x, 0));
                    }
                    gate_acc += dg * part;
                }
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
template <int T, int NP = 1>
__global__ void __launch_bounds__(256) q8p_t_smem_k(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                   float* __restrict__ y, int rows, int k, MP mp = MP{}) {
    extern __shared__ int4 smem4[];
    int8_t* xs = (int8_t*) smem4;
    const int nb = k / QK;
    float* ds = (float*) (xs + (size_t) NP * T * k);   // E091: NP quant planes, then NP scale planes
    const int tid = threadIdx.y * 32 + threadIdx.x, nth = blockDim.x * blockDim.y;
    for (int i = tid; i < T * k / 16; i += nth) smem4[i] = __ldg((const int4*) xq + i);
    for (int i = tid; i < T * nb; i += nth) ds[i] = __ldg(xd + i);
#pragma unroll
    for (int p = 0; p < NP - 1; ++p) {
        for (int i = tid; i < T * k / 16; i += nth) smem4[(size_t) (p + 1) * T * k / 16 + i] = __ldg((const int4*) mp.q[p] + i);
        for (int i = tid; i < T * nb; i += nth) ds[(size_t) (p + 1) * T * nb + i] = __ldg(mp.d[p] + i);
    }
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
                if constexpr (NP == 1) {
                    acc[t] += dw * dx * (float) s;
                } else {
                    float part = dx * (float) s;
#pragma unroll
                    for (int p = 1; p < NP; ++p) {
                        const int2 xp = *(const int2*) (xs + (size_t) p * T * k + (size_t) t * k + (size_t) b * QK + 8 * sub);
                        part += ds[(size_t) p * T * nb + t * nb + b] * (float) __dp4a(weights.y, xp.y, __dp4a(weights.x, xp.x, 0));
                    }
                    acc[t] += dw * part;
                }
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

// T008 (sm_70+, `WM_Q8T_TU=0` reverts): q8p_t_smem_k for SMs of 32 warps. The launch holds what fits on the cards at once
// (Pascal runs 64 warps per SM, so the E085 grid of 8 CTAs per SM ran in two waves here), and the weights of the next
// AH block groups are requested before the current one is computed. Same arithmetic per lane: bit-identical.
template <int T, int AH>
__global__ void __launch_bounds__(256) q8p_t_tu_k(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                 float* __restrict__ y, int rows, int k) {
    extern __shared__ int4 smem4[];
    int8_t* xs = (int8_t*) smem4;
    const int nb = k / QK;
    float* ds = (float*) (xs + (size_t) T * k);
    const int tid = threadIdx.y * 32 + threadIdx.x, nth = blockDim.x * blockDim.y;
    const int lane = threadIdx.x, sub = lane & 3, b0 = lane >> 2;
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int step = gridDim.x * blockDim.y;
    // ring of AH + 1 requested groups
    int2 wv[AH + 1];
    unsigned short sv[AH + 1];
    auto req = [&](int slot, int r, int b) {
        if (r < rows) {
            const size_t block = (size_t) r * nb + b;
            sv[slot] = __ldg((const unsigned short*) (w + (size_t) rows * k) + block);
            wv[slot] = __ldg((const int2*) (w + block * QK) + sub);
        }
    };
#pragma unroll
    for (int a = 0; a < AH; ++a) req(a, row, b0 + 8 * a);  // before the staging
    for (int i = tid; i < T * k / 16; i += nth) smem4[i] = __ldg((const int4*) xq + i);
    for (int i = tid; i < T * nb; i += nth) ds[i] = __ldg(xd + i);
    __syncthreads();
    const int ng = nb / 8;
    for (; row < rows; row += step) {
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.f;
        for (int g = 0; g < ng; ++g) {
            const int b = b0 + 8 * g;
            // the group AH ahead (wrapping into this warp's next row)
            if (g + AH < ng) req(AH, row, b + 8 * AH);
            else req(AH, row + step, b0 + 8 * (g + AH - ng));
            const int2 weights = wv[0];
            const float dw = __half2float(__ushort_as_half(sv[0]));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int2 xv = *(const int2*) (xs + (size_t) t * k + (size_t) b * QK + 8 * sub);
                int s = __dp4a(weights.x, xv.x, 0);
                s = __dp4a(weights.y, xv.y, s);
                acc[t] += dw * ds[t * nb + b] * (float) s;
            }
#pragma unroll
            for (int a = 0; a < AH; ++a) wv[a] = wv[a + 1], sv[a] = sv[a + 1];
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
// T012 (sm_70+, `WM_QFUSE=0` reverts): the matvec quantises its own activations. Every CTA turns the T rows of f32 x into
// the int8 codes and scales of quantize_x_k in its shared memory (the same per-block expressions), so the separate
// quantise launch disappears (about 160 per token and card, each ~2-3 us of mostly fixed cost on Turing). The product
// part is q8p_t_tu_k's (or, SWI, q8p_swiglu_t_k's: y = silu(gate . x) * (up . x)): bit-identical to the two launches.
template <int T, int AH, bool SWI>
__global__ void __launch_bounds__(1024) q8p_tq_k(const uint8_t* __restrict__ w, const uint8_t* __restrict__ wg, const float* __restrict__ x,
                                               float* __restrict__ y, int rows, int k) {
    extern __shared__ int4 smem4[];
    int* xs = (int*) smem4;
    const int nb = k / QK;
    float* ds = (float*) (xs + (size_t) T * k / 4);
    const int tid = threadIdx.y * 32 + threadIdx.x, nth = blockDim.x * blockDim.y;
    const int lane = threadIdx.x, sub = lane & 3, b0 = lane >> 2;
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int step = gridDim.x * blockDim.y;
    int2 wv[AH + 1], gv[SWI ? AH + 1 : 1];
    unsigned short sv[AH + 1], hv[SWI ? AH + 1 : 1];
    auto req = [&](int slot, int r, int b) {
        if (r < rows) {
            const size_t block = (size_t) r * nb + b;
            sv[slot] = __ldg((const unsigned short*) (w + (size_t) rows * k) + block);
            wv[slot] = __ldg((const int2*) (w + block * QK) + sub);
            if constexpr (SWI) {
                hv[slot] = __ldg((const unsigned short*) (wg + (size_t) rows * k) + block);
                gv[slot] = __ldg((const int2*) (wg + block * QK) + sub);
            }
        }
    };
#pragma unroll
    for (int a = 0; a < AH; ++a) req(a, row, b0 + 8 * a);
    // quantise: 8 threads per 32-value block, 4 values each; the loads of up to LU blocks are issued together
    constexpr int LU = 4;
    for (int i0 = tid; i0 < T * k / 4; i0 += LU * nth) {
        float4 v[LU];
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            const int i = i0 + u * nth;
            v[u] = i < T * k / 4 ? __ldg((const float4*) x + i) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            const int i = i0 + u * nth;
            if (i >= T * k / 4) break;
            float a = fmaxf(fmaxf(fabsf(v[u].x), fabsf(v[u].y)), fmaxf(fabsf(v[u].z), fabsf(v[u].w)));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            const float d = a / 127.f, id = d != 0.f ? 1.f / d : 0.f;
            // round to nearest even by adding 1.5 * 2^23 (|v id| <= 127: the low byte is __float2int_rn's; F2I is quarter rate)
            auto q8 = [&](float f) { return (uint32_t) __float_as_int(__fadd_rn(__fmul_rn(f, id), 12582912.f)) & 255u; };
            xs[i] = (int) (q8(v[u].x) | q8(v[u].y) << 8 | q8(v[u].z) << 16 | q8(v[u].w) << 24);
            if ((lane & 7) == 0) ds[i >> 3] = d;
        }
    }
    __syncthreads();
    const int ng = nb / 8;
    for (; row < rows; row += step) {
        float acc[T], gacc[SWI ? T : 1];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[t] = 0.f;
            if constexpr (SWI) gacc[t] = 0.f;
        }
        for (int g = 0; g < ng; ++g) {
            const int b = b0 + 8 * g;
            if (g + AH < ng) req(AH, row, b + 8 * AH);
            else req(AH, row + step, b0 + 8 * (g + AH - ng));
            const int2 weights = wv[0];
            const float dw = __half2float(__ushort_as_half(sv[0]));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int2 xv = *(const int2*) (xs + (size_t) t * (k / 4) + (size_t) b * (QK / 4) + 2 * sub);
                const float dx = ds[t * nb + b];
                int s = __dp4a(weights.x, xv.x, 0);
                s = __dp4a(weights.y, xv.y, s);
                acc[t] += dw * dx * (float) s;
                if constexpr (SWI) gacc[t] += __half2float(__ushort_as_half(hv[0])) * dx * (float) __dp4a(gv[0].y, xv.y, __dp4a(gv[0].x, xv.x, 0));
            }
#pragma unroll
            for (int a = 0; a < AH; ++a) {
                wv[a] = wv[a + 1], sv[a] = sv[a + 1];
                if constexpr (SWI) gv[a] = gv[a + 1], hv[a] = hv[a + 1];
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if constexpr (SWI) {
                float ga = gacc[t];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) ga += __shfl_xor_sync(0xffffffffu, ga, o);
                if (lane == 0) y[(size_t) t * rows + row] = ga * (1.f / (1.f + __expf(-ga))) * v;
            } else if (lane == 0) {
                y[(size_t) t * rows + row] = v;
            }
        }
    }
}
// 32-warp SMs (compute capability 7.0+)
bool sm32() {
    static int v = -1;
    if (v < 0) {
        int d = 0, m = 0;
        cudaGetDevice(&d);
        cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d);
        v = m >= 7;
    }
    return v;
}

// E089 registry: the f32 copy of each activation buffer (registered by the engine's Qx), found from the int8 pointer
// the wrappers already receive (also at an offset into it).
struct QxF {
    const int8_t* q;
    size_t cap;
    float* f;
    int8_t* qp[2];   // E091 residual planes
    float* dp[2];
    const float* d0;   // the pass-1 scale buffer (registered with it)
};
QxF g_qxf[512];
int g_nqxf = 0;
bool act_f32() {
    static int on = -1;
    if (on < 0) {
        const char* v = getenv("WM_ACT");
        on = v && strcmp(v, "f32") == 0;
    }
    return on;
}
int act_passes() {
    static int n = -1;
    if (n < 0) {
        const char* v = getenv("WM_ACT");
        n = v && strcmp(v, "x2") == 0 ? 2 : v && strcmp(v, "x3") == 0 ? 3 : 1;
    }
    return n;
}
// the residual planes for the pass-1 pointers q (int8) at any offset into a registered buffer
MP qx_mp(const int8_t* q) {
    MP m{};
    for (int i = 0; i < g_nqxf; ++i)
        if (q >= g_qxf[i].q && q < g_qxf[i].q + g_qxf[i].cap) {
            const size_t off = q - g_qxf[i].q;
            for (int p = 0; p < 2; ++p) {
                m.q[p] = g_qxf[i].qp[p] ? g_qxf[i].qp[p] + off : nullptr;
                m.d[p] = g_qxf[i].dp[p] ? g_qxf[i].dp[p] + off / QK : nullptr;
            }
        }
    return m;
}
const float* qx_f32(const int8_t* q) {
    for (int i = 0; i < g_nqxf; ++i)
        if (q >= g_qxf[i].q && q < g_qxf[i].q + g_qxf[i].cap) return g_qxf[i].f + (q - g_qxf[i].q);
    return nullptr;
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

extern "C" int wm_qx_register(const int8_t* q, size_t cap) {
    const int np = act_passes();
    if (!act_f32() && np == 1) return 0;
    for (int i = 0; i < g_nqxf; ++i)
        if (g_qxf[i].q == q) return 0;
    if (g_nqxf >= 512) return 1;
    QxF e{q, cap, nullptr, {nullptr, nullptr}, {nullptr, nullptr}, nullptr};
    if (act_f32() && cudaMalloc(&e.f, cap * sizeof(float))) return 2;
    for (int p = 0; p < np - 1; ++p)
        if (cudaMalloc(&e.qp[p], cap) || cudaMalloc(&e.dp[p], (cap / QK + 1) * sizeof(float))) return 2;
    g_qxf[g_nqxf++] = e;
    return 0;
}
extern "C" int wm_act_f32() { return act_f32(); }

extern "C" int wm_quantize_x_q8(const float* x, int8_t* xq, float* xd, int n, void* stream) {
    if (n % QK != 0) return 1;
    if (act_f32()) {
        float* f = (float*) qx_f32(xq);
        if (f == nullptr) return 2;   // a Qx buffer that was not registered
        cudaMemcpyAsync(f, x, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    }
    if (act_passes() > 1) {
        const MP m = qx_mp(xq);
        if (m.q[0] == nullptr) return 2;
        const int nb = n / QK, per = 8;
        if (act_passes() == 2) quantize_x_mp_k<2><<<(nb + per - 1) / per, 32 * per, 0, (cudaStream_t) stream>>>(x, xq, xd, nb, m);
        else quantize_x_mp_k<3><<<(nb + per - 1) / per, 32 * per, 0, (cudaStream_t) stream>>>(x, xq, xd, nb, m);
        return (int) cudaGetLastError();
    }
    const int nb = n / QK, per = 8;   // 8 warps per CTA
    quantize_x_k<<<(nb + per - 1) / per, 32 * per, 0, (cudaStream_t) stream>>>(x, xq, xd, nb);
    return (int) cudaGetLastError();
}

extern "C" int wm_q8_planes_matvec(const uint8_t* w, const int8_t* xq, const float* xd, float* y, int rows, int k, void* stream) {
    if (act_f32()) {
        q8_0_matvec_dp4a_k<1, true, WARPS, false, true><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(w, xq, xd, y, rows, k, nullptr, nullptr, qx_f32(xq));
        return (int) cudaGetLastError();
    }
    if (act_passes() == 2) q8_0_matvec_dp4a_k<1, true, WARPS, false, false, 2><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(w, xq, xd, y, rows, k, nullptr, nullptr, nullptr, qx_mp(xq));
    else if (act_passes() == 3) q8_0_matvec_dp4a_k<1, true, WARPS, false, false, 3><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(w, xq, xd, y, rows, k, nullptr, nullptr, nullptr, qx_mp(xq));
    else q8_0_matvec_dp4a_k<1, true><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(w, xq, xd, y, rows, k);
    return (int) cudaGetLastError();
}

extern "C" int wm_q8_planes_swiglu(const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd, float* a, int rows, int k, void* stream) {
    if (act_f32()) {
        q8_0_matvec_dp4a_k<1, true, WARPS, true, true><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(up, xq, xd, a, rows, k, gate, nullptr, qx_f32(xq));
        return (int) cudaGetLastError();
    }
    if (act_passes() == 2) q8_0_matvec_dp4a_k<1, true, WARPS, true, false, 2><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(up, xq, xd, a, rows, k, gate, nullptr, nullptr, qx_mp(xq));
    else if (act_passes() == 3) q8_0_matvec_dp4a_k<1, true, WARPS, true, false, 3><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(up, xq, xd, a, rows, k, gate, nullptr, nullptr, qx_mp(xq));
    else q8_0_matvec_dp4a_k<1, true, WARPS, true><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(up, xq, xd, a, rows, k, gate);
    return (int) cudaGetLastError();
}

// RC2-G3: the shared expert's fused gate/up + SwiGLU over T rows (planes, one int8 plane): each weight block (gate and
// up) is loaded once for all rows; row t's accumulators take the same products in the same order as the T = 1 kernel
// (q8_0_matvec_dp4a_k<1, true, WARPS, true>), so every row is bit-identical to it. a [t][rows].
template <int T>
__global__ void q8p_swiglu_t_k(const uint8_t* __restrict__ up, const uint8_t* __restrict__ gate, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                               float* __restrict__ y, int rows, int k) {
    const int row = blockIdx.x * WARPS + threadIdx.y;
    if (row >= rows) return;
    const int lane = threadIdx.x, nb = k / QK, sub = lane & 3;
    float acc[T], gacc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f, gacc[t] = 0.f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const size_t block = (size_t) row * nb + b;
        const float dw = __half2float(__ushort_as_half(__ldg((const unsigned short*) (up + (size_t) rows * k) + block)));
        const int2 weights = __ldg((const int2*) (up + block * QK) + sub);
        const float dg = __half2float(__ushort_as_half(__ldg((const unsigned short*) (gate + (size_t) rows * k) + block)));
        const int2 g = __ldg((const int2*) (gate + block * QK) + sub);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int2 xv = __ldg((const int2*) (xq + (size_t) t * k + (size_t) b * QK + 8 * sub));
            int s = __dp4a(weights.x, xv.x, 0);
            s = __dp4a(weights.y, xv.y, s);
            const float dx = __ldg(xd + (size_t) t * nb + b);
            acc[t] += dw * dx * (float) s;
            gacc[t] += dg * dx * (float) __dp4a(g.y, xv.y, __dp4a(g.x, xv.x, 0));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t], ga = gacc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ga += __shfl_xor_sync(0xffffffffu, ga, o);
        if (lane == 0) y[(size_t) t * rows + row] = ga * (1.f / (1.f + __expf(-ga))) * v;
    }
}

extern "C" int wm_q8_planes_swiglu_t(const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd, float* a, int rows, int k, int t, void* stream) {
    if (t < 1 || t > 8) return 1;
    if (act_f32() || act_passes() != 1) {   // other activation modes: the per-row kernel
        for (int j = 0; j < t; ++j) {
            const int r = wm_q8_planes_swiglu(gate, up, xq + (size_t) j * k, xd + (size_t) j * (k / QK), a + (size_t) j * rows, rows, k, stream);
            if (r) return r;
        }
        return 0;
    }
    const dim3 g((rows + WARPS - 1) / WARPS), b(32, WARPS);
    cudaStream_t s = (cudaStream_t) stream;
    switch (t) {
        case 1: q8p_swiglu_t_k<1><<<g, b, 0, s>>>(up, gate, xq, xd, a, rows, k); break;
        case 2: q8p_swiglu_t_k<2><<<g, b, 0, s>>>(up, gate, xq, xd, a, rows, k); break;
        case 3: q8p_swiglu_t_k<3><<<g, b, 0, s>>>(up, gate, xq, xd, a, rows, k); break;
        case 4: q8p_swiglu_t_k<4><<<g, b, 0, s>>>(up, gate, xq, xd, a, rows, k); break;
        case 5: q8p_swiglu_t_k<5><<<g, b, 0, s>>>(up, gate, xq, xd, a, rows, k); break;
        case 6: q8p_swiglu_t_k<6><<<g, b, 0, s>>>(up, gate, xq, xd, a, rows, k); break;
        case 7: q8p_swiglu_t_k<7><<<g, b, 0, s>>>(up, gate, xq, xd, a, rows, k); break;
        default: q8p_swiglu_t_k<8><<<g, b, 0, s>>>(up, gate, xq, xd, a, rows, k); break;
    }
    return (int) cudaGetLastError();
}

// T012: y [t][rows] from f32 x [t][k], planar weights (gate != nullptr: silu(gate . x) * (w . x)). Returns 100 when this
// device / mode keeps the separate quantise launch (the caller then runs the two-launch path).
extern "C" int wm_q8_planes_matvec_x(const uint8_t* w, const uint8_t* gate, const float* x, float* y, int rows, int k, int t, void* stream) {
    static int on = -1;
    if (on < 0) {
        const char* v = getenv("WM_QFUSE");
        on = v ? atoi(v) : 1;
    }
    const size_t sm = (size_t) t * k + (size_t) t * (k / QK) * 4;
    if (!on || !sm32() || act_f32() || act_passes() != 1 || k % 256 || t < 1 || t > 8 || sm > 40 * 1024) return 100;
    // where the fused kernel measured faster (bench/kern/qf_bench.cu): past T = 2 the CTAs' f32 reads of x cost more than
    // the launch saved, except for short rows and the SwiGLU
    if (on < 2 && gate == nullptr && t > 2 && k > 512) return 100;
    static int vw = 0;  // warps per CTA: every CTA stages x once, so fewer, larger CTAs read it less often
    if (!vw) {
        const char* v = getenv("WM_QFUSE_W");
        vw = v ? atoi(v) : 16;
    }
    const dim3 b(32, vw);
    const int g = min((rows + vw - 1) / vw, sm_count() * 32 / vw);
    cudaStream_t s = (cudaStream_t) stream;
#define QX(TT) case TT: \
        if (gate != nullptr) { if (k >= 512) q8p_tq_k<TT, 2, true><<<g, b, sm, s>>>(w, gate, x, y, rows, k); else q8p_tq_k<TT, 1, true><<<g, b, sm, s>>>(w, gate, x, y, rows, k); } \
        else { if (k >= 512) q8p_tq_k<TT, 2, false><<<g, b, sm, s>>>(w, nullptr, x, y, rows, k); else q8p_tq_k<TT, 1, false><<<g, b, sm, s>>>(w, nullptr, x, y, rows, k); } \
        break;
    switch (t) { QX(1) QX(2) QX(3) QX(4) QX(5) QX(6) QX(7) QX(8) default: return 1; }
#undef QX
    return (int) cudaGetLastError();
}

extern "C" int wm_q8_0_matvec_dp4a(const void* w, const int8_t* xq, const float* xd, float* y, int rows, int k, int t, void* stream) {
    if (k % QK != 0 || t < 1 || t > 4) return 1;
    const dim3 blk(32, WARPS), grid((rows + WARPS - 1) / WARPS);
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* wb = (const uint8_t*) w;
    if (act_f32()) {
        const float* f = qx_f32(xq);
        switch (t) {
            case 1: q8_0_matvec_dp4a_k<1, false, WARPS, false, true><<<grid, blk, 0, s>>>(wb, xq, xd, y, rows, k, nullptr, nullptr, f); break;
            case 2: q8_0_matvec_dp4a_k<2, false, WARPS, false, true><<<grid, blk, 0, s>>>(wb, xq, xd, y, rows, k, nullptr, nullptr, f); break;
            case 3: q8_0_matvec_dp4a_k<3, false, WARPS, false, true><<<grid, blk, 0, s>>>(wb, xq, xd, y, rows, k, nullptr, nullptr, f); break;
            case 4: q8_0_matvec_dp4a_k<4, false, WARPS, false, true><<<grid, blk, 0, s>>>(wb, xq, xd, y, rows, k, nullptr, nullptr, f); break;
        }
        return (int) cudaGetLastError();
    }
    if (act_passes() > 1) {
        const MP m = qx_mp(xq);
#define QN(TT, NP) q8_0_matvec_dp4a_k<TT, false, WARPS, false, false, NP><<<grid, blk, 0, s>>>(wb, xq, xd, y, rows, k, nullptr, nullptr, nullptr, m)
        if (act_passes() == 2) {
            switch (t) { case 1: QN(1, 2); break; case 2: QN(2, 2); break; case 3: QN(3, 2); break; case 4: QN(4, 2); break; }
        } else {
            switch (t) { case 1: QN(1, 3); break; case 2: QN(2, 3); break; case 3: QN(3, 3); break; case 4: QN(4, 3); break; }
        }
#undef QN
        return (int) cudaGetLastError();
    }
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
    if (act_f32()) {
        q8_0_matvec_dp4a_k<1, true, WARPS, false, true><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(w, xq, xd, y, rows, k, nullptr, y2, qx_f32(xq));
        return (int) cudaGetLastError();
    }
    if (act_passes() == 2) q8_0_matvec_dp4a_k<1, true, WARPS, false, false, 2><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(w, xq, xd, y, rows, k, nullptr, y2, nullptr, qx_mp(xq));
    else if (act_passes() == 3) q8_0_matvec_dp4a_k<1, true, WARPS, false, false, 3><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(w, xq, xd, y, rows, k, nullptr, y2, nullptr, qx_mp(xq));
    else q8_0_matvec_dp4a_k<1, true><<<(rows + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(w, xq, xd, y, rows, k, nullptr, y2);
    return (int) cudaGetLastError();
}

// Verifier pricing (OPTIMIZATION_TRIALS, large experiment step 1): planar matvec over T = 1..4 rows; xq [T][k], xd [T][k/32],
// y [T][rows]. Each row's accumulation order equals the T = 1 kernel's, so every output is bit-identical to it.
extern "C" int wm_q8_planes_matvec_t(const uint8_t* w, const int8_t* xq, const float* xd, float* y, int rows, int k, int t, void* stream) {
    const dim3 grid((rows + WARPS - 1) / WARPS), blk(32, WARPS);
    cudaStream_t s = (cudaStream_t) stream;
    if (act_f32()) {
        const float* f = qx_f32(xq);
#define QF(TT) q8_0_matvec_dp4a_k<TT, true, WARPS, false, true><<<grid, blk, 0, s>>>(w, xq, xd, y, rows, k, nullptr, nullptr, f); break;
        switch (t) {
            case 1: QF(1)
            case 2: QF(2)
            case 3: QF(3)
            case 4: QF(4)
            case 5: QF(5)
            case 6: QF(6)
            case 7: QF(7)
            case 8: QF(8)
            default: return 1;
        }
#undef QF
        return (int) cudaGetLastError();
    }
    if (act_passes() > 1) {
        const int np = act_passes();
        const MP m = qx_mp(xq);
        const size_t sm = (size_t) np * ((size_t) t * k + (size_t) t * (k / QK) * 4);
        if (t >= 2 && q8t_smem_on() && sm <= 48 * 1024 && k % 16 == 0) {
            const dim3 b2(32, 8);
            const int g2 = min((rows + 7) / 8, sm_count() * 8);
#define QS(TT) (np == 2 ? (q8p_t_smem_k<TT, 2><<<g2, b2, sm, s>>>(w, xq, xd, y, rows, k, m), 0) : (q8p_t_smem_k<TT, 3><<<g2, b2, sm, s>>>(w, xq, xd, y, rows, k, m), 0))
            switch (t) { case 2: QS(2); break; case 3: QS(3); break; case 4: QS(4); break; case 5: QS(5); break;
                         case 6: QS(6); break; case 7: QS(7); break; case 8: QS(8); break; default: return 1; }
#undef QS
            return (int) cudaGetLastError();
        }
#define QG(TT) (np == 2 ? (q8_0_matvec_dp4a_k<TT, true, WARPS, false, false, 2><<<grid, blk, 0, s>>>(w, xq, xd, y, rows, k, nullptr, nullptr, nullptr, m), 0) \
                        : (q8_0_matvec_dp4a_k<TT, true, WARPS, false, false, 3><<<grid, blk, 0, s>>>(w, xq, xd, y, rows, k, nullptr, nullptr, nullptr, m), 0))
        switch (t) { case 1: QG(1); break; case 2: QG(2); break; case 3: QG(3); break; case 4: QG(4); break; case 5: QG(5); break;
                     case 6: QG(6); break; case 7: QG(7); break; case 8: QG(8); break; default: return 1; }
#undef QG
        return (int) cudaGetLastError();
    }
    const size_t smem = (size_t) t * k + (size_t) t * (k / QK) * 4;
    if (t >= 2 && q8t_smem_on() && smem <= 48 * 1024 && k % 16 == 0) {
        const dim3 b2(32, 8);
        static int tu = -1;
        if (tu < 0) {
            const char* v = getenv("WM_Q8T_TU");
            tu = !(v && v[0] == '0');
        }
        if (tu && sm32() && k % 256 == 0 && k >= 512) {  // T008
            const int g4 = min((rows + 7) / 8, sm_count() * 4);
#define QT(TT) case TT: q8p_t_tu_k<TT, 2><<<g4, b2, smem, s>>>(w, xq, xd, y, rows, k); break;
            switch (t) { QT(2) QT(3) QT(4) QT(5) QT(6) QT(7) QT(8) default: return 1; }
#undef QT
            return (int) cudaGetLastError();
        }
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

// V5: the T = 1 planes matvec over a row subset: y[i] = W[idx[i]] . x for i < n, W [wrows][k] in the planes layout.
// The same lanes, block order and reduction as q8_0_matvec_dp4a_k<1, true> (int8 activations, one pass), so each
// output is bit-identical to the native Q8_0 kernel on a copy of that row.
namespace {
__global__ void q8_planes_gather_k(const uint8_t* __restrict__ w, const int* __restrict__ idx, const int8_t* __restrict__ xq,
                                   const float* __restrict__ xd, float* __restrict__ y, int n, int wrows, int k) {
    const int i = blockIdx.x * WARPS + threadIdx.y;
    if (i >= n) return;
    const int row = __ldg(idx + i);
    const int lane = threadIdx.x, nb = k / QK, sub = lane & 3;
    float acc = 0.f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const size_t block = (size_t) row * nb + b;
        const unsigned short scale = __ldg((const unsigned short*) (w + (size_t) wrows * k) + block);
        const int2 weights = __ldg((const int2*) (w + block * QK) + sub);
        const float dw = __half2float(__ushort_as_half(scale));
        const int2 xv = __ldg((const int2*) (xq + (size_t) b * QK + 8 * sub));
        int s = __dp4a(weights.x, xv.x, 0);
        s = __dp4a(weights.y, xv.y, s);
        const float dx = __ldg(xd + b);
        acc += dw * dx * (float) s;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[i] = acc;
}
}  // namespace
extern "C" int wm_q8_planes_gather(const uint8_t* w, const int* idx, const int8_t* xq, const float* xd, float* y, int n, int wrows, int k, void* stream) {
    if (act_f32() || act_passes() != 1) return 2;  // the subset path is for the default int8 activations only
    q8_planes_gather_k<<<(n + WARPS - 1) / WARPS, dim3(32, WARPS), 0, (cudaStream_t) stream>>>(w, idx, xq, xd, y, n, wrows, k);
    return (int) cudaGetLastError();
}
