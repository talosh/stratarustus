// T1 (docs/RTX6000_PLAN.md): kernels for the UD-Q8_K_XL file at its native precision, f32 activations throughout.
//   bf16_mv_t_k   : y[t][r] = sum_k bf16(W[r][k]) * x[t][k]            (BF16 dense: attention, GDN, shared expert)
//   moe_gu_q8_k   : a[j][r] = silu(gate_e[r] . x) * (up_e[r] . x)        (Q8_0 routed experts, j = token row * K + slot)
//   moe_dn_q8_k   : y[t][d] = sum_j w[j] * (down_e[d] . a[j])
// One kernel body serves one token (T = 1) and verify windows (T rows): each row's arithmetic, lane assignment and
// reduction order are the same, so window rows are bit-identical to serial tokens. Products and sums use the _rn
// intrinsics so the compiler cannot contract them differently between instantiations.
// No architecture-specific instructions: builds and runs on sm_61 and sm_75.
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int QB = 34;   // Q8_0 block: fp16 d + 32 int8

__device__ __forceinline__ float warp_sum_q8n(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float silu_q8n(float v) { return v / (1.f + __expf(-v)); }
__device__ __forceinline__ float bf16f(uint32_t u16) { return __uint_as_float(u16 << 16); }

// 8 BF16 weights (one uint4) times 8 f32 x, fixed order
__device__ __forceinline__ float dot8_bf16(const uint4 q, const float4 a, const float4 b) {
    float p = __fmul_rn(bf16f(q.x & 0xffff), a.x);
    p = fmaf(bf16f(q.x >> 16), a.y, p);
    p = fmaf(bf16f(q.y & 0xffff), a.z, p);
    p = fmaf(bf16f(q.y >> 16), a.w, p);
    p = fmaf(bf16f(q.z & 0xffff), b.x, p);
    p = fmaf(bf16f(q.z >> 16), b.y, p);
    p = fmaf(bf16f(q.w & 0xffff), b.z, p);
    return fmaf(bf16f(q.w >> 16), b.w, p);
}

// grid ceil(rows / 8), 256 threads: warp = output row; lane takes 8 weights (16 bytes) at 8 (lane + 32 i). k % 8 == 0.
template <int T>
__global__ void __launch_bounds__(256) bf16_mv_t_k(const uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                                   int rows, int k) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const uint4* wr = (const uint4*) (w + (size_t) r * k);
    const int n8 = k >> 3;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 q = __ldg(wr + i);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* xp = (const float4*) (x + (size_t) t * k) + 2 * i;
            acc[t] = __fadd_rn(acc[t], dot8_bf16(q, __ldg(xp), __ldg(xp + 1)));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum_q8n(acc[t]);
        if (lane == 0) y[(size_t) t * rows + r] = v;
    }
}

// 4 int8 weights of a Q8_0 block (2-byte aligned: blocks are 34 bytes) times 4 f32 x, fixed order
__device__ __forceinline__ float dot4_q8(const uint8_t* __restrict__ q, const float4 a) {
    const unsigned short q0 = __ldg((const unsigned short*) q), q1 = __ldg((const unsigned short*) q + 1);
    float p = __fmul_rn((float) (int8_t) (q0 & 0xff), a.x);
    p = fmaf((float) (int8_t) (q0 >> 8), a.y, p);
    p = fmaf((float) (int8_t) (q1 & 0xff), a.z, p);
    return fmaf((float) (int8_t) (q1 >> 8), a.w, p);
}
__device__ __forceinline__ float q8_d(const uint8_t* __restrict__ blk) {
    return __half2float(__ushort_as_half(__ldg((const unsigned short*) blk)));
}

// Experts (one card's ff shard): gate / up [n_exp][ff][D / 32 blocks], down [n_exp][D][ff / 32 blocks], native Q8_0.
// grid (t * K, ff / 8), 256 threads: CTA x = (token row, slot) j; warp = expert row r. A warp step covers 4 blocks:
// lane l takes weights 4 (l % 8) .. + 3 of block 4 it + l / 8, i.e. x[128 it + 4 l .. + 3] (conflict-free float4).
template <int DIM>
__global__ void __launch_bounds__(256) moe_gu_q8_k(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up, const int* __restrict__ ids,
                                                   const float* __restrict__ x, float* __restrict__ a, int ff, int k) {
    __shared__ __align__(16) float xs[DIM];
    const int j = blockIdx.x, t = j / k;
    const float* xr = x + (size_t) t * DIM;
    for (int i = threadIdx.x; i < DIM; i += 256) xs[i] = xr[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (r >= ff) return;
    constexpr int NB = DIM / 32;
    const size_t rowb = (size_t) NB * QB, e = (size_t) ids[j];
    const uint8_t* g = gate + (e * ff + r) * rowb;
    const uint8_t* u = up + (e * ff + r) * rowb;
    const int sub = lane & 7;
    float sg = 0.f, su = 0.f;
#pragma unroll 4
    for (int it = 0; it < NB / 4; ++it) {
        const int b = 4 * it + (lane >> 3);
        const float4 xv = *(const float4*) (xs + 128 * it + 4 * lane);
        const uint8_t* gb = g + b * QB;
        const uint8_t* ub = u + b * QB;
        sg = __fadd_rn(sg, __fmul_rn(q8_d(gb), dot4_q8(gb + 2 + 4 * sub, xv)));
        su = __fadd_rn(su, __fmul_rn(q8_d(ub), dot4_q8(ub + 2 + 4 * sub, xv)));
    }
    sg = warp_sum_q8n(sg);
    su = warp_sum_q8n(su);
    if (lane == 0) a[(size_t) j * ff + r] = silu_q8n(sg) * su;
}

// grid (t, dim / 8), 256 threads: CTA x = token row; warp = output row d. The (slot, block) pairs jb = 4 it + l / 8 of
// the row's K * NB blocks; lane l takes weights 4 (l % 8) .. + 3. a [t][K][ff] staged in shared memory.
template <int NB, int K>
__global__ void __launch_bounds__(256) moe_dn_q8_k(const uint8_t* __restrict__ down, const int* __restrict__ ids, const float* __restrict__ w,
                                                   const float* __restrict__ a, float* __restrict__ y, int dim) {
    constexpr int ff = NB * 32;
    __shared__ __align__(16) float as[K * ff];
    const int t = blockIdx.x;
    ids += t * K;
    w += t * K;
    a += (size_t) t * K * ff;
    y += (size_t) t * dim;
    for (int i = threadIdx.x; i < K * ff; i += 256) as[i] = a[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, d = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (d >= dim) return;
    const int sub = lane & 7;
    const size_t rowb = (size_t) NB * QB;
    float acc = 0.f;
#pragma unroll 4
    for (int it = 0; it < K * NB / 4; ++it) {
        const int jb = 4 * it + (lane >> 3), jj = jb / NB, b = jb % NB;
        const uint8_t* blk = down + ((size_t) __ldg(ids + jj) * dim + d) * rowb + (size_t) b * QB;
        const float4 av = *(const float4*) (as + jj * ff + b * 32 + 4 * sub);
        acc = __fadd_rn(acc, __fmul_rn(__ldg(w + jj), __fmul_rn(q8_d(blk), dot4_q8(blk + 2 + 4 * sub, av))));
    }
    acc = warp_sum_q8n(acc);
    if (lane == 0) y[d] = acc;
}
}  // namespace

extern "C" {
// y [t][rows] = W (BF16 [rows][k]) x [t][k]; t = 1..8, k % 8 == 0.
int wm_bf16_matvec_t(const void* w, const float* x, float* y, int rows, int k, int t, void* s) {
    if (k % 8 != 0) return 1;
    const dim3 grid((rows + 7) / 8);
    const cudaStream_t st = (cudaStream_t) s;
    const uint16_t* wp = (const uint16_t*) w;
    switch (t) {
        case 1: bf16_mv_t_k<1><<<grid, 256, 0, st>>>(wp, x, y, rows, k); break;
        case 2: bf16_mv_t_k<2><<<grid, 256, 0, st>>>(wp, x, y, rows, k); break;
        case 3: bf16_mv_t_k<3><<<grid, 256, 0, st>>>(wp, x, y, rows, k); break;
        case 4: bf16_mv_t_k<4><<<grid, 256, 0, st>>>(wp, x, y, rows, k); break;
        case 5: bf16_mv_t_k<5><<<grid, 256, 0, st>>>(wp, x, y, rows, k); break;
        case 6: bf16_mv_t_k<6><<<grid, 256, 0, st>>>(wp, x, y, rows, k); break;
        case 7: bf16_mv_t_k<7><<<grid, 256, 0, st>>>(wp, x, y, rows, k); break;
        case 8: bf16_mv_t_k<8><<<grid, 256, 0, st>>>(wp, x, y, rows, k); break;
        default: return 1;
    }
    return (int) cudaGetLastError();
}
// a [t][k][ff]; ids [t][k] (row stride k); x [t][dim]
int wm_moe_gate_up_q8(const void* gate, const void* up, const int* ids, const float* x, float* a, int ff, int dim, int k, int t, void* s) {
    if (dim != 2048 || t < 1 || t > 8 || k < 1 || k > 8) return 1;
    moe_gu_q8_k<2048><<<dim3(t * k, (ff + 7) / 8), 256, 0, (cudaStream_t) s>>>((const uint8_t*) gate, (const uint8_t*) up, ids, x, a, ff, k);
    return (int) cudaGetLastError();
}
// y [t][dim] = sum_j w[t][j] down_{ids[t][j]} a[t][j]
int wm_moe_down_q8(const void* down, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int k, int t, void* s) {
    if (k != 8 || t < 1 || t > 8) return 1;
    const cudaStream_t st = (cudaStream_t) s;
    if (ff == 256)
        moe_dn_q8_k<8, 8><<<dim3(t, (dim + 7) / 8), 256, 0, st>>>((const uint8_t*) down, ids, w, a, y, dim);
    else if (ff == 512)
        moe_dn_q8_k<16, 8><<<dim3(t, (dim + 7) / 8), 256, 0, st>>>((const uint8_t*) down, ids, w, a, y, dim);
    else
        return 1;
    return (int) cudaGetLastError();
}
}
