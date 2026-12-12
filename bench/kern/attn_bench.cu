// RC2-G7: sparse-attention PV kernel (attn_sel_pv_l_k, decode / verify windows) on synthetic data: ablations and
// candidates, each checked bitwise against production. f16 V cache, NSEL-long lists (QSA-like random 4-groups + tail,
// or the drafter's contiguous ring window).
// build: nvcc -O3 -std=c++17 -arch=sm_61 -lineinfo -o target/rc2/attn_bench bench/kern/attn_bench.cu
// run:   attn_bench [P positions, default 8192]
#include "../../crates/wm-cuda/kernels/attn_decode.cu"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
// ablation: no V loads (a register value instead), same structure otherwise
template <int MODE>   // 1: no V load, 2: no softmax prologue (e = score)
__global__ void __launch_bounds__(256) pv_abl_k(const float* __restrict__ scs, const __half* __restrict__ vc, const int* __restrict__ sel,
                                                float* __restrict__ part, const int* __restrict__ posp, int NH, int NKV) {
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, t = threadIdx.x;
    const int n_ctx = posp[row] + 1, ns = n_sel(n_ctx), j0 = sp * SPLIT;
    if (j0 >= ns) return;
    const int j1 = min(ns, j0 + SPLIT), g = h / (NH / NKV);
    float* pp = part + (((size_t) row * NH + h) * NSPLIT + sp) * (2 + HD);
    __shared__ float e[SPLIT], sh[8];
    __shared__ int ps[SPLIT];
    const float* sc = scs + ((size_t) row * NH + h) * SEL_STRIDE;
    const int jj = j0 + t;
    float m = 0.f, z = 0.f;
    if (jj < j1) { e[t] = sc[jj]; ps[t] = sel[(size_t) row * NSEL + jj]; }
    if (MODE != 2) {
        m = block_max256(jj < j1 ? e[t] : -INFINITY, sh);
        if (jj < j1) e[t] = expf(e[t] - m);
        z = block_sum256(jj < j1 ? e[t] : 0.f, sh);
    } else __syncthreads();
    float acc = 0.f;
    const int n = j1 - j0;
    for (int i = 0; i < n; ++i) {
        const float v = MODE == 1 ? (float) (ps[i] & 7) : kvld(vc + ((size_t) ps[i] * NKV + g) * HD + t);
        acc += e[i] * v;
    }
    pp[2 + t] = acc;
    if (t == 0) { pp[0] = m; pp[1] = z; }
}

// candidate HG: NHG heads of one kv group per CTA; thread = d; one V load feeds NHG accumulators (per-head order kept)
template <int NHG>
__global__ void __launch_bounds__(256) pv_hg_k(const float* __restrict__ scs, const __half* __restrict__ vc, const int* __restrict__ sel,
                                               float* __restrict__ part, const int* __restrict__ posp, int NH, int NKV) {
    const int h0 = blockIdx.x * NHG, row = blockIdx.y, sp = blockIdx.z, t = threadIdx.x;
    const int n_ctx = posp[row] + 1, ns = n_sel(n_ctx), j0 = sp * SPLIT;
    if (j0 >= ns) return;
    const int j1 = min(ns, j0 + SPLIT), g = h0 / (NH / NKV);
    __shared__ float e[NHG][SPLIT], sh[8], mz[NHG][2];
    __shared__ int ps[SPLIT];
    const int jj = j0 + t;
    if (jj < j1) ps[t] = sel[(size_t) row * NSEL + jj];
#pragma unroll 1
    for (int k = 0; k < NHG; ++k) {
        const float* sc = scs + ((size_t) row * NH + h0 + k) * SEL_STRIDE;
        float m = -INFINITY;
        if (jj < j1) { e[k][t] = sc[jj]; m = e[k][t]; }
        m = block_max256(m, sh);
        float z = 0.f;
        if (jj < j1) { e[k][t] = expf(e[k][t] - m); z = e[k][t]; }
        z = block_sum256(z, sh);
        if (t == 0) { mz[k][0] = m; mz[k][1] = z; }
    }
    __syncthreads();
    float acc[NHG];
#pragma unroll
    for (int k = 0; k < NHG; ++k) acc[k] = 0.f;
    const int n = j1 - j0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = kvld(vc + ((size_t) ps[i + u] * NKV + g) * HD + t);
#pragma unroll
        for (int u = 0; u < 8; ++u)
#pragma unroll
            for (int k = 0; k < NHG; ++k) acc[k] += e[k][i + u] * v[u];
    }
    for (; i < n; ++i) {
        const float v = kvld(vc + ((size_t) ps[i] * NKV + g) * HD + t);
#pragma unroll
        for (int k = 0; k < NHG; ++k) acc[k] += e[k][i] * v;
    }
#pragma unroll
    for (int k = 0; k < NHG; ++k) {
        float* pp = part + (((size_t) row * NH + h0 + k) * NSPLIT + sp) * (2 + HD);
        pp[2 + t] = acc[k];
        if (t == 0) { pp[0] = mz[k][0]; pp[1] = mz[k][1]; }
    }
}

// candidate D2: 128 threads, thread = 2 adjacent dims (half2 loads); the 256-wide softmax reductions emulate the
// production warps (thread i holds elements i and i + 128 = warps w and w + 4) so m and z are bit-identical
__global__ void __launch_bounds__(128) pv_d2_k(const float* __restrict__ scs, const __half* __restrict__ vc, const int* __restrict__ sel,
                                               float* __restrict__ part, const int* __restrict__ posp, int NH, int NKV) {
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int n_ctx = posp[row] + 1, ns = n_sel(n_ctx), j0 = sp * SPLIT;
    if (j0 >= ns) return;
    const int j1 = min(ns, j0 + SPLIT), g = h / (NH / NKV);
    float* pp = part + (((size_t) row * NH + h) * NSPLIT + sp) * (2 + HD);
    __shared__ float e[SPLIT], sh[8];
    __shared__ int ps[SPLIT];
    const float* sc = scs + ((size_t) row * NH + h) * SEL_STRIDE;
    const int ja = j0 + t, jb = j0 + t + 128;
    float ma = -INFINITY, mb = -INFINITY;
    if (ja < j1) { e[t] = sc[ja]; ps[t] = sel[(size_t) row * NSEL + ja]; ma = e[t]; }
    if (jb < j1) { e[t + 128] = sc[jb]; ps[t + 128] = sel[(size_t) row * NSEL + jb]; mb = e[t + 128]; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, o)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, o)); }
    __syncthreads();
    if (lane == 0) { sh[w] = ma; sh[w + 4] = mb; }
    __syncthreads();
    float m = sh[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, sh[i]);
    float za = 0.f, zb = 0.f;
    if (ja < j1) { e[t] = expf(e[t] - m); za = e[t]; }
    if (jb < j1) { e[t + 128] = expf(e[t + 128] - m); zb = e[t + 128]; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { za += __shfl_xor_sync(0xffffffffu, za, o); zb += __shfl_xor_sync(0xffffffffu, zb, o); }
    __syncthreads();
    if (lane == 0) { sh[w] = za; sh[w + 4] = zb; }
    __syncthreads();
    float z = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) z += sh[i];
    float a0 = 0.f, a1 = 0.f;
    const int n = j1 - j0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float2 v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = __half22float2(__ldg((const __half2*) (vc + ((size_t) ps[i + u] * NKV + g) * HD) + t));
#pragma unroll
        for (int u = 0; u < 8; ++u) { a0 += e[i + u] * v[u].x; a1 += e[i + u] * v[u].y; }
    }
    for (; i < n; ++i) {
        const float2 v = __half22float2(__ldg((const __half2*) (vc + ((size_t) ps[i] * NKV + g) * HD) + t));
        a0 += e[i] * v.x;
        a1 += e[i] * v.y;
    }
    pp[2 + 2 * t] = a0;
    pp[2 + 2 * t + 1] = a1;
    if (t == 0) { pp[0] = m; pp[1] = z; }
}
}  // namespace

static int n_sel_h(int n_ctx) { return n_ctx <= NSEL ? n_ctx : 2048 + n_ctx % 4; }   // host copy of n_sel
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

int main(int argc, char** argv) {
    const int P = argc > 1 ? atoi(argv[1]) : 8192;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int nkv : {1, 2}) {
        const int nh = 8 * nkv;
        std::vector<__half> hv((size_t) P * nkv * HD);
        for (auto& x : hv) x = __float2half(nd(rng) * 0.5f);
        __half* dv; CK(cudaMalloc(&dv, hv.size() * 2)); CK(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
        for (int ring : {0, 1}) {
            for (int t : {1, 2, 4}) {
                std::vector<int> pos(t), sel((size_t) t * NSEL, -1);
                std::vector<float> scs((size_t) t * nh * SEL_STRIDE);
                for (int r = 0; r < t; ++r) {
                    pos[r] = P - t + r;   // adjacent rows at the end of the context
                    const int n_ctx = pos[r] + 1, ns = n_sel_h(n_ctx);
                    if (ring) {
                        for (int i = 0; i < ns; ++i) sel[(size_t) r * NSEL + i] = n_ctx - ns + i;
                    } else {   // 512 random 4-groups (sorted) + the open tail
                        std::vector<int> gs(n_ctx / 4);
                        for (size_t i = 0; i < gs.size(); ++i) gs[i] = (int) i;
                        std::shuffle(gs.begin(), gs.end() - 1, rng);
                        std::sort(gs.begin(), gs.begin() + 512);
                        int k = 0;
                        for (int gi = 0; gi < 512; ++gi) for (int u = 0; u < 4; ++u) sel[(size_t) r * NSEL + k++] = gs[gi] * 4 + u;
                        for (int p = n_ctx - n_ctx % 4; p < n_ctx && k < ns; ++p) sel[(size_t) r * NSEL + k++] = p;
                        while (k < ns) sel[(size_t) r * NSEL + k] = sel[(size_t) r * NSEL + k - 1], ++k;
                    }
                }
                for (auto& x : scs) x = nd(rng) * 3.f;
                int *dpos, *dsel; float *dscs, *dpart, *dref;
                const size_t np = (size_t) t * nh * NSPLIT * (2 + HD);
                CK(cudaMalloc(&dpos, t * 4)); CK(cudaMalloc(&dsel, sel.size() * 4)); CK(cudaMalloc(&dscs, scs.size() * 4));
                CK(cudaMalloc(&dpart, np * 4)); CK(cudaMalloc(&dref, np * 4));
                CK(cudaMemcpy(dpos, pos.data(), t * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dsel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dscs, scs.data(), scs.size() * 4, cudaMemcpyHostToDevice));
                cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
                auto timeit = [&](const char* name, auto launch, bool check) {
                    CK(cudaMemset(dpart, 0, np * 4));
                    launch(); CK(cudaDeviceSynchronize());
                    const int reps = 300;
                    cudaEventRecord(a);
                    for (int i = 0; i < reps; ++i) launch();
                    cudaEventRecord(b); CK(cudaEventSynchronize(b));
                    float ms; cudaEventElapsedTime(&ms, a, b);
                    const char* ok = "";
                    if (check) {
                        std::vector<float> x(np), y(np);
                        CK(cudaMemcpy(x.data(), dpart, np * 4, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(y.data(), dref, np * 4, cudaMemcpyDeviceToHost));
                        ok = memcmp(x.data(), y.data(), np * 4) == 0 ? " bitwise" : " DIFFERS";
                    }
                    printf("  %-14s %7.2f us%s\n", name, 1e3f * ms / reps, ok);
                };
                printf("nkv %d nh %d %s t %d P %d\n", nkv, nh, ring ? "ring" : "qsa", t, P);
                timeit("prod pv_l_k", [&] { attn_sel_pv_l_k<__half><<<dim3(nh, t, NSPLIT), 256>>>(dscs, dv, dsel, dpart, dpos, nh, nkv, 1); }, false);
                CK(cudaMemcpy(dref, dpart, np * 4, cudaMemcpyDeviceToDevice));
                timeit("prod pv_k", [&] { attn_sel_pv_k<__half><<<dim3(nh, t, NSPLIT), 256>>>(dscs, dv, dsel, dpart, dpos, nh, nkv, 1); }, true);
                timeit("abl no-V", [&] { pv_abl_k<1><<<dim3(nh, t, NSPLIT), 256>>>(dscs, dv, dsel, dpart, dpos, nh, nkv); }, false);
                timeit("abl no-soft", [&] { pv_abl_k<2><<<dim3(nh, t, NSPLIT), 256>>>(dscs, dv, dsel, dpart, dpos, nh, nkv); }, false);
                timeit("HG2", [&] { pv_hg_k<2><<<dim3(nh / 2, t, NSPLIT), 256>>>(dscs, dv, dsel, dpart, dpos, nh, nkv); }, true);
                timeit("HG4", [&] { pv_hg_k<4><<<dim3(nh / 4, t, NSPLIT), 256>>>(dscs, dv, dsel, dpart, dpos, nh, nkv); }, true);
                timeit("HG8", [&] { pv_hg_k<8><<<dim3(nh / 8, t, NSPLIT), 256>>>(dscs, dv, dsel, dpart, dpos, nh, nkv); }, true);
                timeit("D2", [&] { pv_d2_k<<<dim3(nh, t, NSPLIT), 128>>>(dscs, dv, dsel, dpart, dpos, nh, nkv); }, true);
                cudaFree(dpos); cudaFree(dsel); cudaFree(dscs); cudaFree(dpart); cudaFree(dref);
            }
        }
        cudaFree(dv);
    }
    return 0;
}
