// Routed experts in any mix of Q4_K / Q5_K / Q6_K, addressed slot by slot (branch p40, docs/p40/PLAN.md).
// moe_q6k.cu indexes one resident tensor by expert id. Here every routed slot brings its own address, so an expert can
// sit in a fixed slot, a cache slot or anywhere else the RAM tier copied it, and gate, up and down have their own type
// (the Q4 and Q5 files mix types between tensors). The addresses travel as launch arguments: no device copy, and no
// table that a later request could overwrite while this launch still reads it.
//   moe_gate_up_qk : a[j][r] = silu(gate_j[r] . x[j / k]) * (up_j[r] . x[j / k])   (warp per (slot, r))
//   moe_down_qk    : y[t][d] = sum_j w[t][j] * (down_{t k + j}[d] . a[t k + j])     (warp per (t, d))
//   qk_matvec      : y[t][r] = W[r] . x[t], Q4_K / Q5_K dense matrices and single experts (warp per (t, r))
// T token rows, k slots each, T k <= 64. With Q6_K everywhere and T = 1 the arithmetic is moe_q6k.cu's, bit for bit.
#include "qk.cuh"

namespace {
constexpr int MAX_SLOTS = 64;
struct Slots {
    const uint8_t* p[MAX_SLOTS];
};

template <class G, class U, int NB>
__global__ void __launch_bounds__(256) moe_gate_up_qk(const Slots gate, const Slots up, const float* __restrict__ x, float* __restrict__ a, int ff,
                                                      int k) {
    __shared__ __align__(16) float xs[NB * QK];
    const int j = blockIdx.x;
    const float* xr = x + (size_t) (j / k) * NB * QK;
    for (int i = threadIdx.x; i < NB * QK; i += 256) xs[i] = xr[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (r >= ff) return;
    const uint8_t* g = gate.p[j] + (size_t) r * NB * G::BB;
    const uint8_t* u = up.p[j] + (size_t) r * NB * U::BB;
    float sg = 0.f, su = 0.f;
#pragma unroll 2
    for (int b = 0; b < NB; ++b) {
        sg += G::dot(g + b * G::BB, xs + b * QK, lane);
        su += U::dot(u + b * U::BB, xs + b * QK, lane);
    }
    sg = warp_sum(sg);
    su = warp_sum(su);
    if (lane == 0) a[(size_t) j * ff + r] = silu(sg) * su;
}

template <class F, int NB, int K>
__global__ void __launch_bounds__(256) moe_down_qk(const Slots down, const float* __restrict__ w, const float* __restrict__ a, float* __restrict__ y,
                                                   int dim) {
    constexpr int ff = NB * QK;
    __shared__ __align__(16) float as[K * ff];
    const int t = blockIdx.x;
    const float* ar = a + (size_t) t * K * ff;
    for (int i = threadIdx.x; i < K * ff; i += 256) as[i] = ar[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, d = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (d >= dim) return;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const uint8_t* row = down.p[t * K + j] + (size_t) d * NB * F::BB;
        float s = 0.f;
#pragma unroll
        for (int b = 0; b < NB; ++b) s += F::dot(row + b * F::BB, as + j * ff + b * QK, lane);
        acc += __ldg(w + t * K + j) * s;   // lanes hold partial sums: the weighted sum distributes over the warp sum
    }
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t) t * dim + d] = acc;
}

template <class F>
__global__ void __launch_bounds__(256) qk_matvec_k(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int nb) {
    const int lane = threadIdx.x & 31, r = blockIdx.y * 8 + (threadIdx.x >> 5), t = blockIdx.x;
    if (r >= rows) return;
    const uint8_t* row = w + (size_t) r * nb * F::BB;
    const float* xr = x + (size_t) t * nb * QK;
    float s = 0.f;
    for (int b = 0; b < nb; ++b) s += F::dot(row + b * F::BB, xr + b * QK, lane);
    s = warp_sum(s);
    if (lane == 0) y[(size_t) t * rows + r] = s;
}

// n slot addresses, checked for F's alignment
template <class F>
bool slots(const void* const* p, int n, Slots& s) {
    for (int i = 0; i < MAX_SLOTS; ++i) {
        s.p[i] = i < n ? (const uint8_t*) p[i] : nullptr;
        if (i < n && (p[i] == nullptr || (uintptr_t) p[i] % F::ALIGN)) return false;
    }
    return true;
}

template <class G, class U>
int gate_up(const void* const* g, const void* const* u, const float* x, float* a, int ff, int k, int t, cudaStream_t s) {
    Slots gs, us;
    if (!slots<G>(g, t * k, gs) || !slots<U>(u, t * k, us)) return 1;
    moe_gate_up_qk<G, U, 8><<<dim3(t * k, (ff + 7) / 8), 256, 0, s>>>(gs, us, x, a, ff, k);
    return (int) cudaGetLastError();
}
template <class G>
int gate_up_u(int tu, const void* const* g, const void* const* u, const float* x, float* a, int ff, int k, int t, cudaStream_t s) {
    switch (tu) {
        case Q4K::ID: return gate_up<G, Q4K>(g, u, x, a, ff, k, t, s);
        case Q5K::ID: return gate_up<G, Q5K>(g, u, x, a, ff, k, t, s);
        case Q6K::ID: return gate_up<G, Q6K>(g, u, x, a, ff, k, t, s);
        default: return 1;
    }
}
template <class F>
int down(const void* const* d, const float* w, const float* a, float* y, int ff, int dim, int t, cudaStream_t s) {
    Slots ds;
    if (!slots<F>(d, t * 8, ds)) return 1;
    const dim3 grid(t, (dim + 7) / 8);
    if (ff == 512)
        moe_down_qk<F, 2, 8><<<grid, 256, 0, s>>>(ds, w, a, y, dim);
    else if (ff == 256)
        moe_down_qk<F, 1, 8><<<grid, 256, 0, s>>>(ds, w, a, y, dim);
    else
        return 1;
    return (int) cudaGetLastError();
}
}  // namespace

// 1 = cudaErrorInvalidValue: a shape, type or address this file has no kernel for.
extern "C" {
// gate / up: t * k host-side arrays of device addresses; x [t][dim]; a [t * k][ff]
int wm_moe_gate_up_qk(int tg, int tu, const void* const* gate, const void* const* up, const float* x, float* a, int ff, int dim, int k, int t, void* s) {
    if (dim != 2048 || k < 1 || t < 1 || t * k > MAX_SLOTS) return 1;
    switch (tg) {
        case Q4K::ID: return gate_up_u<Q4K>(tu, gate, up, x, a, ff, k, t, (cudaStream_t) s);
        case Q5K::ID: return gate_up_u<Q5K>(tu, gate, up, x, a, ff, k, t, (cudaStream_t) s);
        case Q6K::ID: return gate_up_u<Q6K>(tu, gate, up, x, a, ff, k, t, (cudaStream_t) s);
        default: return 1;
    }
}
// w [t][8] (device), a [t * 8][ff], y [t][dim]
int wm_moe_down_qk(int td, const void* const* dn, const float* w, const float* a, float* y, int ff, int dim, int k, int t, void* s) {
    if (k != 8 || t < 1 || t * k > MAX_SLOTS) return 1;
    switch (td) {
        case Q4K::ID: return down<Q4K>(dn, w, a, y, ff, dim, t, (cudaStream_t) s);
        case Q5K::ID: return down<Q5K>(dn, w, a, y, ff, dim, t, (cudaStream_t) s);
        case Q6K::ID: return down<Q6K>(dn, w, a, y, ff, dim, t, (cudaStream_t) s);
        default: return 1;
    }
}
// y [t][rows] = W [rows][k] x [t][k]; k a multiple of 256, w and x 16-byte aligned
int wm_qk_matvec(int ty, const void* w, const float* x, float* y, int rows, int k, int t, void* s) {
    if (k % QK || t < 1 || (uintptr_t) w % 16 || (uintptr_t) x % 16) return 1;
    const dim3 grid(t, (rows + 7) / 8);
    if (ty == Q4K::ID)
        qk_matvec_k<Q4K><<<grid, 256, 0, (cudaStream_t) s>>>((const uint8_t*) w, x, y, rows, k / QK);
    else if (ty == Q5K::ID)
        qk_matvec_k<Q5K><<<grid, 256, 0, (cudaStream_t) s>>>((const uint8_t*) w, x, y, rows, k / QK);
    else
        return 1;
    return (int) cudaGetLastError();
}
}
