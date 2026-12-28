// AQ1: routed experts at the file's own precision (Q8_0 weights, f32 activations), for verify windows and single tokens.
//   moe_gu_q8_k   : a[j][r] = silu(gate_e[r] . x) * (up_e[r] . x)        (j = token row * K + slot)
//   moe_dn_q8_k   : y[t][d] = sum_j w[j] * (down_e[d] . a[j])
// An expert is one block of `blob` bytes, a card's half of it: the codes of gate [ff][dim], up [ff][dim], down [dim][ff], then their fp16 scales, one per 32
// codes, in the same order but for a row's own (q8_si, AQ5); the grouped kernels of the prompt (prefill.cu, wm_moe_q8_*_dp) read the same blocks.
// Turing runs windows with the kernels of moe_q6k.cu (moe_gate_up_q8_reg_k, moe_down_q8_reg_k) instead; these are the plain ones.
// One kernel body serves one token (T = 1) and verify windows (T rows): each row's arithmetic, lane assignment and
// reduction order are the same, so window rows are bit-identical to serial tokens. Products and sums use the _rn
// intrinsics so the compiler cannot contract them differently between instantiations.
// No architecture-specific instructions: builds and runs on sm_61 and sm_75. (From branch rtx6000-t1, T101.)
#include "q8_layout.cuh"
#include <cuda_fp16.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float warp_sum_q8n(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float silu_q8n(float v) { return v / (1.f + __expf(-v)); }
// 4 int8 weights of a Q8_0 block (2-byte aligned: blocks are 34 bytes) times 4 f32 x, fixed order
__device__ __forceinline__ float dot4_q8(const uint8_t* __restrict__ q, const float4 a) {
    const uint32_t v = __ldg((const uint32_t*) q), q0 = v & 0xffff, q1 = v >> 16;
    float p = __fmul_rn((float) (int8_t) (q0 & 0xff), a.x);
    p = fmaf((float) (int8_t) (q0 >> 8), a.y, p);
    p = fmaf((float) (int8_t) (q1 & 0xff), a.z, p);
    return fmaf((float) (int8_t) (q1 >> 8), a.w, p);
}
__device__ __forceinline__ float q8_d(const uint8_t* __restrict__ d, int b) { return __half2float(__ushort_as_half(__ldg((const unsigned short*) d + b))); }

// Experts (one card's ff shard): gate / up [n_exp][ff][D / 32 blocks], down [n_exp][D][ff / 32 blocks], native Q8_0.
// grid (t * K, ff / 8), 256 threads: CTA x = (token row, slot) j; warp = expert row r. A warp step covers 4 blocks:
// lane l takes weights 4 (l % 8) .. + 3 of block 4 it + l / 8, i.e. x[128 it + 4 l .. + 3] (conflict-free float4).
template <int DIM>
__global__ void __launch_bounds__(256) moe_gu_q8_k(const uint8_t* __restrict__ ex, size_t blob, const int* __restrict__ ids,
                                                   const float* __restrict__ x, float* __restrict__ a, int ff, int k) {
    __shared__ __align__(16) float xs[DIM];
    const int j = blockIdx.x, t = j / k;
    const float* xr = x + (size_t) t * DIM;
    for (int i = threadIdx.x; i < DIM; i += 256) xs[i] = xr[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (r >= ff) return;
    constexpr int NB = DIM / 32;
    const uint8_t* e = ex + (size_t) ids[j] * blob;
    const uint8_t *g = e + (size_t) r * DIM, *u = g + (size_t) ff * DIM, *gd = e + blob / 34 * 32 + (size_t) r * (DIM / 16), *ud = gd + (size_t) ff * (DIM / 16);
    const int sub = lane & 7;
    float sg = 0.f, su = 0.f;
#pragma unroll 4
    for (int it = 0; it < NB / 4; ++it) {
        const int b = 4 * it + (lane >> 3);
        const float4 xv = *(const float4*) (xs + 128 * it + 4 * lane);
        sg = __fadd_rn(sg, __fmul_rn(q8_d(gd, q8_si(b, NB)), dot4_q8(g + 32 * b + 4 * sub, xv)));
        su = __fadd_rn(su, __fmul_rn(q8_d(ud, q8_si(b, NB)), dot4_q8(u + 32 * b + 4 * sub, xv)));
    }
    sg = warp_sum_q8n(sg);
    su = warp_sum_q8n(su);
    if (lane == 0) a[(size_t) j * ff + r] = silu_q8n(sg) * su;
}

// grid (t, dim / 8), 256 threads: CTA x = token row; warp = output row d. The (slot, block) pairs jb = 4 it + l / 8 of
// the row's K * NB blocks; lane l takes weights 4 (l % 8) .. + 3. a [t][K][ff] staged in shared memory.
template <int NB, int K>
__global__ void __launch_bounds__(256) moe_dn_q8_k(const uint8_t* __restrict__ ex, size_t blob, const int* __restrict__ ids, const float* __restrict__ w,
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
    const size_t row = (size_t) (2 * dim + d) * ff, rd = blob / 34 * 32 + row / 16;   // behind gate and up
    float acc = 0.f;
#pragma unroll 4
    for (int it = 0; it < K * NB / 4; ++it) {
        const int jb = 4 * it + (lane >> 3), jj = jb / NB, b = jb % NB;
        const uint8_t* e = ex + (size_t) __ldg(ids + jj) * blob;
        const float4 av = *(const float4*) (as + jj * ff + b * 32 + 4 * sub);
        acc = __fadd_rn(acc, __fmul_rn(__ldg(w + jj), __fmul_rn(q8_d(e + rd, q8_si(b, ff / 32)), dot4_q8(e + row + 32 * b + 4 * sub, av))));
    }
    acc = warp_sum_q8n(acc);
    if (lane == 0) y[d] = acc;
}
}  // namespace

int wm_moe_q8_reg_gate_up(const void* ex, size_t blob, const int* ids, const float* x, float* a, int ff, int dim, int t, const void* sd, const float* sa, float* o, void* s);
int wm_moe_q8_reg_down(const void* ex, size_t blob, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int t, const float* o, const float* lg, int rr, int ne, float* put, void* s);
extern "C" {
// a [t][k][ff]; ids [t][k] (row stride k); x [t][dim]
int wm_moe_gate_up_q8(const void* ex, size_t blob, const int* ids, const float* x, float* a, int ff, int dim, int k, int t, void* s) {
    if (dim != 2048 || t < 1 || t > 8 || k < 1 || k > 8) return 1;
    if (const int r = k == 8 ? wm_moe_q8_reg_gate_up(ex, blob, ids, x, a, ff, dim, t, nullptr, nullptr, nullptr, s) : 100; r != 100) return r;
    moe_gu_q8_k<2048><<<dim3(t * k, (ff + 7) / 8), 256, 0, (cudaStream_t) s>>>((const uint8_t*) ex, blob, ids, x, a, ff, k);
    return (int) cudaGetLastError();
}
// y [t][dim] = sum_j w[t][j] down_{ids[t][j]} a[t][j]
int wm_moe_down_q8(const void* ex, size_t blob, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int k, int t, void* s) {
    if (k != 8 || t < 1 || t > 8) return 1;
    if (const int r = wm_moe_q8_reg_down(ex, blob, ids, w, a, y, ff, dim, t, nullptr, nullptr, 0, 0, nullptr, s); r != 100) return r;
    const cudaStream_t st = (cudaStream_t) s;
    if (ff == 256)
        moe_dn_q8_k<8, 8><<<dim3(t, (dim + 7) / 8), 256, 0, st>>>((const uint8_t*) ex, blob, ids, w, a, y, dim);
    else if (ff == 512)
        moe_dn_q8_k<16, 8><<<dim3(t, (dim + 7) / 8), 256, 0, st>>>((const uint8_t*) ex, blob, ids, w, a, y, dim);
    else
        return 1;
    return (int) cudaGetLastError();
}
// AQ5: `wm_moe_gate_up_q8` with the shared expert's down rows (o = sd . sa) on the SMs it leaves free; 100: does not apply, nothing was launched
int wm_moe_gate_up_sh_q8(const void* ex, size_t blob, const int* ids, const float* x, float* a, int ff, int dim, int t, const void* sd, const float* sa, float* o, void* s) {
    return wm_moe_q8_reg_gate_up(ex, blob, ids, x, a, ff, dim, t, sd, sa, o, s);
}
// AQ5: `wm_moe_down_q8` plus the gated shared expert, also at `put` (wm_moe_down_add_q6k_pt); 100 as above
int wm_moe_down_add_q8(const void* ex, size_t blob, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int t, const float* o, const float* lg, int rr, int ne, float* put, void* s) {
    return wm_moe_q8_reg_down(ex, blob, ids, w, a, y, ff, dim, t, o, lg, rr, ne, put, s);
}
}
