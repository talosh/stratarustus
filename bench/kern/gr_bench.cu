// T032: GatedResidual of decode (T = 1..8) on synthetic data: weight loads issued up front, and the prepasses folded back into
// the weight kernels. 48 sets of matrices (cold in L2, as in decode) run as one captured graph; time per GatedResidual, bitwise check.
// build: nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/gr_bench bench/kern/gr_bench.cu
#include "../../crates/wm-cuda/kernels/hc_gated_residual.cu"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

#define CK(x) do { auto r_ = (x); if (r_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(r_)); exit(1); } } while (0)
namespace {
// the normalised, quantised slice g of every token into shared memory (gr_norm_k's expressions); writes rstd when `out`
template <int T>
__device__ __forceinline__ void norm_slice(const float* h, const float* nw, float eps, int g, int tid, int8_t (*xq)[D], float (*xd)[D / QK], float (*ssw)[8], float* rstd, bool out) {
    const int warp = tid >> 5, lane = tid & 31, off = g * D + tid * 8;
    const float4 nw0 = __ldg((const float4*) (nw + off)), nw1 = __ldg((const float4*) (nw + off + 4));
    float n[T][8];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4 a = __ldg((const float4*) (h + (size_t) t * H + off)), b = __ldg((const float4*) (h + (size_t) t * H + off + 4));
        n[t][0] = a.x; n[t][1] = a.y; n[t][2] = a.z; n[t][3] = a.w; n[t][4] = b.x; n[t][5] = b.y; n[t][6] = b.z; n[t][7] = b.w;
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) ss += n[t][j] * n[t][j];
        ss = warp_sum(ss);
        if (lane == 0) ssw[t][warp] = ss;
    }
    __syncthreads();
    const float w8[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float ss = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) ss += ssw[t][w];
        const float r = rsqrtf(ss / (float) D + eps);
        if (out && tid == 0) rstd[t * HC + g] = r;
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { n[t][j] *= r * w8[j]; amax = fmaxf(amax, fabsf(n[t][j])); }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        int q[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int b0 = __float2int_rn(n[t][4 * k] * id) & 0xff, b1 = __float2int_rn(n[t][4 * k + 1] * id) & 0xff;
            const int b2 = __float2int_rn(n[t][4 * k + 2] * id) & 0xff, b3 = __float2int_rn(n[t][4 * k + 3] * id) & 0xff;
            q[k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        *(int2*) &xq[t][tid * 8] = make_int2(q[0], q[1]);
        if ((tid & 3) == 0) xd[t][tid >> 2] = d;
    }
}
// gr_a with AH weight groups requested ahead (8 = all of the slice before anything else). PRE: rows from gr_norm_k
template <int T, bool PRE, int AH>
__global__ void __launch_bounds__(256) gr_a2(const float* __restrict__ h, const float* __restrict__ nw, const uint8_t* __restrict__ wd,
                                             const uint8_t* __restrict__ wi, float* __restrict__ pre_p, float* __restrict__ inj_p, float* __restrict__ rstd, float eps,
                                             const int8_t* __restrict__ xqg, const float* __restrict__ xdg) {
    constexpr int NB_G = D / QK;
    __shared__ __align__(16) int8_t xq[T][D];
    __shared__ float xd[T][NB_G];
    __shared__ float ssw[T][8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rg = blockIdx.x, g = blockIdx.y, sub = lane & 3;
    const bool is_inj = rg == R / 8;
    const int row = is_inj ? warp : rg * 8 + warp;
    const bool active = !is_inj || warp < HC;
    const uint8_t* wr = wi + (size_t) row * NB_H * BB + (size_t) g * NB_G * BB;
    const size_t pblk = (size_t) row * NB_H + (size_t) g * NB_G, pn = (size_t) R * NB_H;
    int w0[8], w1[8];
    float dw[8];
    auto req = [&](int i) {
        const int b = (lane >> 2) + 8 * i;
        if (!is_inj) load_w8p(wd, pblk + b, pn, sub, w0[i], w1[i], dw[i]);
        else load_w8(wr + (size_t) b * BB, sub, w0[i], w1[i], dw[i]);
    };
    if (active) {
#pragma unroll
        for (int i = 0; i < AH; ++i) req(i);
    }
    if constexpr (PRE) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            *(int2*) &xq[t][tid * 8] = __ldg((const int2*) (xqg + (size_t) t * H + g * D + tid * 8));
            if ((tid & 3) == 0) xd[t][tid >> 2] = __ldg(xdg + t * NB_H + g * NB_G + (tid >> 2));
        }
    } else norm_slice<T>(h, nw, eps, g, tid, xq, xd, ssw, rstd, rg == 0);
    __syncthreads();
    if (!active) return;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = (lane >> 2) + 8 * i;
        if (AH < 8 && i + AH < 8) req(i + AH);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int2 xv = *(const int2*) &xq[t][b * QK + 8 * sub];
            acc[t] += dw[i] * xd[t][b] * (float) __dp4a(w1[i], xv.y, __dp4a(w0[i], xv.x, 0));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) {
            if (is_inj) inj_p[(g * T + t) * HC + row] = v;
            else pre_p[(g * T + t) * R + row] = v;
        }
    }
}
// gr_b with every weight, gamma and residual load issued first. PRE: t from gr_mid_k; else the CTA computes it (CTA 0 writes inj)
template <int T, bool PRE>
__global__ void __launch_bounds__(256) gr_b2(const float* __restrict__ h, const float* __restrict__ nw, const float* __restrict__ rstd,
                                             const float* __restrict__ pre_p, const float* __restrict__ inj_p, float* __restrict__ inj, const uint8_t* __restrict__ wu,
                                             float* __restrict__ x, const int8_t* __restrict__ tqg, const float* __restrict__ tdg) {
    __shared__ __align__(16) int8_t tq[T][R];
    __shared__ float td[T][NB_R];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = blockIdx.x * 8 + warp, b = lane >> 2, sub = lane & 3;
    int w0[HC], w1[HC];
    float dw[HC], nwr[HC], hv[HC][T], rs[HC][T];
#pragma unroll
    for (int s = 0; s < HC; ++s) load_w8p(wu, (size_t) (s * D + col) * NB_R + b, (size_t) H * NB_R, sub, w0[s], w1[s], dw[s]);
    if (lane == 0)
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            nwr[s] = __ldg(nw + s * D + col);
#pragma unroll
            for (int t = 0; t < T; ++t) hv[s][t] = __ldg(h + (size_t) t * H + s * D + col), rs[s][t] = __ldg(rstd + t * HC + s);
        }
    if constexpr (PRE) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((tid & 3) == 0) *(int*) &tq[t][tid] = __ldg((const int*) (tqg + t * R + tid));
            if (lane == 0) td[t][warp] = __ldg(tdg + t * NB_R + warp);
        }
    } else {
        if (inj_p != nullptr && blockIdx.x == 0 && tid < T * HC) {
            const float v = inj_p[tid] + inj_p[T * HC + tid] + inj_p[2 * T * HC + tid] + inj_p[3 * T * HC + tid];
            inj[tid] = 2.f * sigmoidf_(v / (float) HC);
        }
        float p4[T][4];
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int s = 0; s < 4; ++s) p4[t][s] = __ldg(pre_p + t * R + tid + s * T * R);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float a = (p4[t][0] + p4[t][1] + p4[t][2] + p4[t][3]) / (float) HC, v = a * sigmoidf_(a);
            const float amax = warp_max(fabsf(v)), d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
            tq[t][tid] = (int8_t) __float2int_rn(v * id);
            if (lane == 0) td[t][warp] = d;
        }
    }
    __syncthreads();
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int2 xv = *(const int2*) &tq[t][b * QK + 8 * sub];
            const float gsum = warp_sum(dw[s] * td[t][b] * (float) __dp4a(w1[s], xv.y, __dp4a(w0[s], xv.x, 0)));
            if (lane == 0) acc[t] += sigmoidf_(gsum) * (hv[s][t] * rs[s][t] * nwr[s]);
        }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) x[(size_t) t * D + col] = acc[t] / (float) HC;
    }
}
// M values per lane summed over the warp at once: each step halves the values a lane carries (the lane's bit picks the half it
// keeps), so M sums cost M - 1 + (5 - log2 M) shuffles instead of 5 M. Every sum is warp_sum's tree (o = 16, 8, 4, 2, 1; only the
// order inside a single addition differs): bitwise. Lane l ends with value index = its top log2(M) bits.
template <int M>
__device__ __forceinline__ float pack_sum(float* v, int lane) {
    int o = 16;
#pragma unroll
    for (int m = M / 2; m > 0; m >>= 1, o >>= 1) {
        const bool hi = lane & o;
#pragma unroll
        for (int i = 0; i < m; ++i) {
            const float keep = hi ? v[i + m] : v[i], send = hi ? v[i] : v[i + m];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    float r = v[0];
#pragma unroll
    for (int q = 16 / M; q > 0; q >>= 1) r += __shfl_xor_sync(0xffffffffu, r, q);
    return r;
}
template <int T, bool PRE>
__global__ void __launch_bounds__(256) gr_b3(const float* __restrict__ h, const float* __restrict__ nw, const float* __restrict__ rstd,
                                             const float* __restrict__ pre_p, const float* __restrict__ inj_p, float* __restrict__ inj, const uint8_t* __restrict__ wu,
                                             float* __restrict__ x, const int8_t* __restrict__ tqg, const float* __restrict__ tdg) {
    constexpr int TT = T > 4 ? 8 : T > 2 ? 4 : T, M = 4 * TT, SO = 32 / M;   // SO: lanes between the values of s and s + 1
    __shared__ __align__(16) int8_t tq[T][R];
    __shared__ float td[T][NB_R];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = blockIdx.x * 8 + warp, b = lane >> 2, sub = lane & 3;
    int w0[HC], w1[HC];
    float dw[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) load_w8p(wu, (size_t) (s * D + col) * NB_R + b, (size_t) H * NB_R, sub, w0[s], w1[s], dw[s]);
    if constexpr (PRE) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            tq[t][tid] = tqg[t * R + tid];
            if (lane == 0) td[t][warp] = tdg[t * NB_R + warp];
        }
    } else {
        if (inj_p != nullptr && blockIdx.x == 0 && tid < T * HC) {
            const float v = inj_p[tid] + inj_p[T * HC + tid] + inj_p[2 * T * HC + tid] + inj_p[3 * T * HC + tid];
            inj[tid] = 2.f * sigmoidf_(v / (float) HC);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float* p = pre_p + t * R + tid;
            const float a = (__ldg(p) + __ldg(p + T * R) + __ldg(p + 2 * T * R) + __ldg(p + 3 * T * R)) / (float) HC, v = a * sigmoidf_(a);
            const float amax = warp_max(fabsf(v)), d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
            tq[t][tid] = (int8_t) __float2int_rn(v * id);
            if (lane == 0) td[t][warp] = d;
        }
    }
    __syncthreads();
    float v[M];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            if (t >= T) { v[t * HC + s] = 0.f; continue; }
            const int2 xv = *(const int2*) &tq[t][b * QK + 8 * sub];
            v[t * HC + s] = dw[s] * td[t][b] * (float) __dp4a(w1[s], xv.y, __dp4a(w0[s], xv.x, 0));
        }
    const float sg = sigmoidf_(pack_sum<M>(v, lane));
    float sv[HC];
    sv[0] = sg;
#pragma unroll
    for (int s = 1; s < HC; ++s) sv[s] = __shfl_xor_sync(0xffffffffu, sg, s * SO);
    const int t = lane / (4 * SO);
    if (lane % (4 * SO) || t >= T) return;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const int row = s * D + col;
        const float n = __ldg(h + (size_t) t * H + row) * __ldg(rstd + t * HC + s) * __ldg(nw + row);
        acc += sv[s] * n;
    }
    x[(size_t) t * D + col] = acc / (float) HC;
}
constexpr int N = 48;
struct Set { uint8_t *wd, *wu, *wi; float* nw; };
Set S[N];
float *h, *pre, *injp, *rstd, *inj[2], *x[2];
template <int T> void a_run(int v, Set& s, cudaStream_t q) {
    GrPre* g = gr_pre_scratch(); const dim3 gr(33, HC); const float eps = 1e-6f;
    switch (v) {
        case 0: wm_hc_gr_a(h, s.nw, s.wd, s.wi, pre, injp, rstd, T, eps, 1, q); break;
        case 1: gr_norm_k<T><<<HC, 256, 0, q>>>(h, s.nw, rstd, eps, g->xq, g->xd); gr_a2<T, true, 2><<<gr, 256, 0, q>>>(h, s.nw, s.wd, s.wi, pre, injp, rstd, eps, g->xq, g->xd); break;
        case 2: gr_norm_k<T><<<HC, 256, 0, q>>>(h, s.nw, rstd, eps, g->xq, g->xd); gr_a2<T, true, 8><<<gr, 256, 0, q>>>(h, s.nw, s.wd, s.wi, pre, injp, rstd, eps, g->xq, g->xd); break;
        case 5: gr_a2<T, false, 2><<<gr, 256, 0, q>>>(h, s.nw, s.wd, s.wi, pre, injp, rstd, eps, g->xq, g->xd); break;
        case 3: gr_a2<T, false, 4><<<gr, 256, 0, q>>>(h, s.nw, s.wd, s.wi, pre, injp, rstd, eps, g->xq, g->xd); break;
        case 4: gr_a2<T, false, 8><<<gr, 256, 0, q>>>(h, s.nw, s.wd, s.wi, pre, injp, rstd, eps, g->xq, g->xd); break;
    }
}
template <int T> void b_run(int v, Set& s, int o, cudaStream_t q) {
    GrPre* g = gr_pre_scratch();
    switch (v) {
        case 0: wm_hc_gr_b(h, s.nw, rstd, pre, injp, inj[o], s.wu, x[o], T, 1, q); break;
        case 1: gr_mid_k<T><<<1, 256, 0, q>>>(pre, injp, inj[o], g->tq, g->td); gr_b2<T, true><<<D / 8, 256, 0, q>>>(h, s.nw, rstd, pre, injp, inj[o], s.wu, x[o], g->tq, g->td); break;
        case 3: gr_mid_k<T><<<1, 256, 0, q>>>(pre, injp, inj[o], g->tq, g->td); gr_b3<T, true><<<D / 8, 256, 0, q>>>(h, s.nw, rstd, pre, injp, inj[o], s.wu, x[o], g->tq, g->td); break;
        case 4: gr_b3<T, false><<<D / 8, 256, 0, q>>>(h, s.nw, rstd, pre, injp, inj[o], s.wu, x[o], g->tq, g->td); break;
        case 2: gr_b2<T, false><<<D / 8, 256, 0, q>>>(h, s.nw, rstd, pre, injp, inj[o], s.wu, x[o], g->tq, g->td); break;
    }
}
template <int T> void bench() {
    cudaStream_t q; CK(cudaStreamCreate(&q));
    auto timed = [&](int a, int b) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(q, cudaStreamCaptureModeRelaxed));
        for (int i = 0; i < N; ++i) { if (a >= 0) a_run<T>(a, S[i], q); if (b >= 0) b_run<T>(b, S[i], 1, q); }
        CK(cudaStreamEndCapture(q, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); std::vector<float> ms;
        for (int r = 0; r < 60; ++r) { float m; cudaEventRecord(e0, q); cudaGraphLaunch(ge, q); cudaEventRecord(e1, q); CK(cudaEventSynchronize(e1)); cudaEventElapsedTime(&m, e0, e1); if (r >= 10) ms.push_back(m); }
        std::sort(ms.begin(), ms.end()); cudaGraphExecDestroy(ge); cudaGraphDestroy(g); return ms[ms.size() / 2] * 1e3f / N;
    };
    const char* an[] = {"now", "pre ah2", "pre ah8", "fused ah4", "fused ah8", "fused ah2"}; const char* bn[] = {"now", "pre", "fused", "pre pack", "fus pack"};
    std::vector<float> r0(T * D), r1(T * D), i0(T * 4), i1(T * 4);
    auto same = [&](int a, int b) {
        bool ok = true;
        for (int i = 0; i < 4; ++i) {
            a_run<T>(0, S[i], q); b_run<T>(0, S[i], 0, q); cudaMemsetAsync(x[1], 0, T * D * 4, q); cudaMemsetAsync(rstd, 0, T * 16, q); a_run<T>(a, S[i], q); b_run<T>(b, S[i], 1, q); CK(cudaStreamSynchronize(q));
            cudaMemcpy(r0.data(), x[0], T * D * 4, cudaMemcpyDeviceToHost); cudaMemcpy(r1.data(), x[1], T * D * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(i0.data(), inj[0], T * 16, cudaMemcpyDeviceToHost); cudaMemcpy(i1.data(), inj[1], T * 16, cudaMemcpyDeviceToHost);
            ok &= !memcmp(r0.data(), r1.data(), T * D * 4) && !memcmp(i0.data(), i1.data(), T * 16) && r0[5] != 0.f;
        }
        return ok;
    };
    printf("T %d, us per call:\n", T);
    for (int a = 0; a < 6; ++a) printf("   down %-10s %6.2f  %s\n", an[a], timed(a, -1), same(a, 0) ? "bitwise" : "DIFFERENT");
    for (int b = 0; b < 5; ++b) printf("   up   %-10s %6.2f  %s\n", bn[b], timed(-1, b), same(0, b) ? "bitwise" : "DIFFERENT");
    printf("   both: now %.2f", timed(0, 0));
    for (int a : {0, 3, 5}) for (int b : {0, 3, 4}) if (a || b) printf(", %s + %s %.2f", an[a], bn[b], timed(a, b));
    printf("\n");
}
}  // namespace
int main() {
    std::mt19937 r(1); 
    auto planes = [&](size_t n, bool native) { std::vector<uint8_t> v(n / 32 * 34); for (auto& b : v) b = (uint8_t) r();
        const size_t nb = n / 32; for (size_t i = 0; i < nb; ++i) { uint16_t d = 0x1800 + r() % 0x0800; memcpy(native ? &v[i * 34] : &v[n + i * 2], &d, 2); } return v; };
    auto up = [&](const std::vector<uint8_t>& v) { uint8_t* p; CK(cudaMalloc(&p, v.size())); CK(cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice)); return p; };
    for (auto& s : S) { s.wd = up(planes((size_t) R * H, false)); s.wu = up(planes((size_t) R * H, false)); s.wi = up(planes((size_t) HC * H, true));
        std::vector<float> g(H); for (auto& f : g) f = 0.5f + (r() % 1000) * 1e-3f; CK(cudaMalloc(&s.nw, H * 4)); CK(cudaMemcpy(s.nw, g.data(), H * 4, cudaMemcpyHostToDevice)); }
    std::vector<float> hh(8 * H); std::normal_distribution<float> nd; for (auto& f : hh) f = nd(r);
    CK(cudaMalloc(&h, hh.size() * 4)); CK(cudaMemcpy(h, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&pre, 4 * 8 * R * 4)); CK(cudaMalloc(&injp, 4 * 8 * 4 * 4)); CK(cudaMalloc(&rstd, 8 * 16));
    for (int i = 0; i < 2; ++i) { CK(cudaMalloc(&inj[i], 8 * 16)); CK(cudaMalloc(&x[i], 8 * D * 4)); }
    bench<1>(); bench<2>(); bench<3>(); bench<4>(); bench<6>(); bench<8>();
}
