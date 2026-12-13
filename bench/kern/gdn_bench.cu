// T038: the recurrent core of a verify window (T = 1..8 rows) in one pass against the row-by-row chain. 30 layers' states run as
// one captured graph (cold in L2, as in decode); time per layer; outputs, new state and replayed states compared bitwise.
// build: nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/gdn_bench bench/kern/gdn_bench.cu
#include "../../crates/wm-cuda/kernels/gdn_step.cu"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { auto r_ = (x); if (r_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(r_)); exit(1); } } while (0)
namespace {
// Per-layer log of the pending window: hist [3 + T][C]: the conv inputs (old state, then the rows); k [T][NK][128]; d [T][NV][128];
// dc [T][NV]; S0: the state before the window.
struct Log { float *hist, *k, *d, *dc, *S0; };
// conv over the window's rows, its new state in place, hist for the replay
template <int T>
__global__ void __launch_bounds__(256) gdn_wconv_k(const float* __restrict__ raw, int ld, const float* __restrict__ w, float* __restrict__ st, float* __restrict__ c,
                                                   float* __restrict__ hist, int C) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const float4 wv = __ldg((const float4*) (w + 4 * ch));
    float r[3 + T];
#pragma unroll
    for (int i = 0; i < 3; ++i) r[i] = st[i * C + ch];
#pragma unroll
    for (int i = 0; i < T; ++i) r[3 + i] = __ldg(raw + (size_t) i * ld + ch);
#pragma unroll
    for (int i = 0; i < T; ++i) {
        const float v = wv.x * r[i] + wv.y * r[i + 1] + wv.z * r[i + 2] + wv.w * r[i + 3];
        c[(size_t) i * C + ch] = v * sigm(v);
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) st[i * C + ch] = r[T + i];
    if (T > 1)
#pragma unroll
        for (int i = 0; i < 3 + T; ++i) hist[(size_t) i * C + ch] = r[i];
}
struct Tri { float4 k, q, n; };
// One CTA per V head; thread = v column, its state column in registers. PF: shared-memory operands fetched PF groups of four ahead.
template <int T, int PF>
__global__ void __launch_bounds__(128) gdn_win_k(const float* __restrict__ c, int ld, const float* __restrict__ z, const float* __restrict__ bv,
                                                 const float* __restrict__ av, const float* __restrict__ A, const float* __restrict__ dt_bias, const float* __restrict__ norm,
                                                 float* __restrict__ S, float* __restrict__ o, int ldo, float eps, int NK, int NV, Log lg) {
    __shared__ __align__(16) float q[T][DK], k[T][DK];
    __shared__ float dec[T], bet[T], sh[2][T][4];
    const int t = threadIdx.x, lane = t & 31, wp = t >> 5, j = blockIdx.x, kh = j % NK, C = DK * 2 * NK + DV * NV;
    float* Sj = S + (size_t) j * DK * DV + t;
    float s[DK], qv[T], kv[T], vv[T];
#pragma unroll
    for (int kk = 0; kk < DK; ++kk) s[kk] = Sj[kk * DV];
#pragma unroll
    for (int i = 0; i < T; ++i) {
        const float* cr = c + (size_t) i * C;
        qv[i] = __ldg(cr + kh * DK + t), kv[i] = __ldg(cr + NK * DK + kh * DK + t), vv[i] = __ldg(cr + 2 * NK * DK + j * DV + t);
    }
    if (t < T) {
        const float a = av[(size_t) t * ld + j] + dt_bias[j];
        const float g = A[j] * (a > 20.f ? a : log1pf(__expf(a)));
        const float dy = __expf(g);
        dec[t] = dy;
        bet[t] = sigm(bv[(size_t) t * ld + j]);
        if (T > 1) lg.dc[t * NV + j] = dy;
    }
    auto wsum = [&](float v) {
#pragma unroll
        for (int x = 16; x > 0; x >>= 1) v += __shfl_xor_sync(0xffffffffu, v, x);
        return v;
    };
#pragma unroll
    for (int i = 0; i < T; ++i) {
        const float a = wsum(qv[i] * qv[i]), b = wsum(kv[i] * kv[i]);
        if (lane == 0) sh[0][i][wp] = a, sh[1][i][wp] = b;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < T; ++i) {
        q[i][t] = qv[i] * rsqrtf(sh[0][i][0] + sh[0][i][1] + sh[0][i][2] + sh[0][i][3] + 1e-6f) * rsqrtf((float) DK);
        const float kn = kv[i] * rsqrtf(sh[1][i][0] + sh[1][i][1] + sh[1][i][2] + sh[1][i][3] + 1e-6f);
        k[i][t] = kn;
        if (T > 1 && j < NK) lg.k[((size_t) i * NK + kh) * DK + t] = kn;
    }
    __syncthreads();
    if (T > 1) {
        float* S0 = lg.S0 + (size_t) j * DK * DV + t;
#pragma unroll
        for (int kk = 0; kk < DK; ++kk) S0[kk * DV] = s[kk];
    }
    float skv = 0.f, out[T];
#pragma unroll
    for (int kk = 0; kk < DK; kk += 8) {
        const float4 n = *(const float4*) &k[0][kk], m = *(const float4*) &k[0][kk + 4];
        skv = fmaf(s[kk], n.x, skv); skv = fmaf(s[kk + 1], n.y, skv); skv = fmaf(s[kk + 2], n.z, skv); skv = fmaf(s[kk + 3], n.w, skv);
        skv = fmaf(s[kk + 4], m.x, skv); skv = fmaf(s[kk + 5], m.y, skv); skv = fmaf(s[kk + 6], m.z, skv); skv = fmaf(s[kk + 7], m.w, skv);
    }
#pragma unroll 1   // unrolled, 3 to 6 rows spill registers
    for (int i = 0; i < T; ++i) {
        const float decay = dec[i], delta = (vv[i] - decay * skv) * bet[i];
        if (T > 1) lg.d[((size_t) i * NV + j) * DV + t] = delta;
        float ov = 0.f;
        skv = 0.f;
        const int nx = i + 1 < T ? i + 1 : i;   // the last row's s . k is not used
        auto get = [&](int g) { Tri r; r.k = *(const float4*) &k[i][4 * g], r.q = *(const float4*) &q[i][4 * g], r.n = *(const float4*) &k[nx][4 * g]; return r; };
        Tri b[PF + 1];
#pragma unroll
        for (int g = 0; g < PF; ++g) b[g] = get(g);
#pragma unroll
        for (int g = 0; g < DK / 4; ++g) {
            if (g + PF < DK / 4) b[PF] = get(g + PF);
            const float kq[4] = {b[0].k.x, b[0].k.y, b[0].k.z, b[0].k.w}, qq[4] = {b[0].q.x, b[0].q.y, b[0].q.z, b[0].q.w}, nq[4] = {b[0].n.x, b[0].n.y, b[0].n.z, b[0].n.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float v = fmaf(s[4 * g + e], decay, kq[e] * delta);
                s[4 * g + e] = v;
                ov = fmaf(v, qq[e], ov);
                if (T > 1) skv = fmaf(v, nq[e], skv);
            }
#pragma unroll
            for (int p = 0; p < PF; ++p) b[p] = b[p + 1];
        }
        out[i] = ov;
    }
#pragma unroll
    for (int kk = 0; kk < DK; ++kk) Sj[kk * DV] = s[kk];
#pragma unroll
    for (int i = 0; i < T; ++i) { const float v = wsum(out[i] * out[i]); if (lane == 0) sh[0][i][wp] = v; }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < T; ++i) {
        const float ms = (sh[0][i][0] + sh[0][i][1] + sh[0][i][2] + sh[0][i][3]) / (float) DV;
        o[(size_t) i * ldo + j * DV + t] = out[i] * rsqrtf(ms + eps) * norm[t] * sigm(z[(size_t) i * ld + j * DV + t]);
    }
}
// the state after the first `keep` rows of the logged window
template <int KP>
__global__ void __launch_bounds__(128) gdn_replay_k(float* __restrict__ S, float* __restrict__ cst, int NK, int NV, Log lg) {
    __shared__ float k[KP][DK];
    const int j = blockIdx.x, kh = j % NK, t = threadIdx.x, C = DK * 2 * NK + DV * NV;
    const float* S0 = lg.S0 + (size_t) j * DK * DV + t;
    float s[DK], d[KP], dc[KP];
#pragma unroll
    for (int kk = 0; kk < DK; ++kk) s[kk] = __ldg(S0 + kk * DV);
#pragma unroll
    for (int i = 0; i < KP; ++i) d[i] = __ldg(lg.d + ((size_t) i * NV + j) * DV + t), dc[i] = __ldg(lg.dc + i * NV + j), k[i][t] = __ldg(lg.k + ((size_t) i * NK + kh) * DK + t);
    for (int ch = j * 128 + t; ch < C; ch += NV * 128)
#pragma unroll
        for (int i = 0; i < 3; ++i) cst[i * C + ch] = __ldg(lg.hist + (size_t) (KP + i) * C + ch);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < KP; ++i)
#pragma unroll
        for (int kk = 0; kk < DK; ++kk) s[kk] = fmaf(s[kk], dc[i], k[i][kk] * d[i]);
#pragma unroll
    for (int kk = 0; kk < DK; ++kk) S[(size_t) j * DK * DV + kk * DV + t] = s[kk];
}
constexpr int L = 30, NK = 8, NV = 16, CH = DK * 2 * NK + DV * NV, LD = CH + NV * DV + 2 * NV;
float *proj, *cw, *A, *dtb, *nrm, *cs, *st0[L], *S0v[L], *st[L], *S[L], *bst[L][8], *bS[L][8], *o;
Log lg[L];
template <int T> void run(int v, int l, cudaStream_t q) {
    const float *raw = proj, *z = proj + CH, *b = z + NV * DV, *a = b + NV;
    if (v == 0) {
        if (T == 1) { wm_gdn_step(raw, cw, st[l], cs, z, b, a, A, dtb, nrm, S[l], o, 1e-6f, NK, NV, q); return; }
        for (int i = 0; i < T; ++i) {
            const size_t r = (size_t) i * LD;
            wm_gdn_step_io(raw + r, cw, i ? bst[l][i - 1] : st[l], i + 1 == T ? st[l] : bst[l][i], cs, z + r, b + r, a + r, A, dtb, nrm, i ? bS[l][i - 1] : S[l], i + 1 == T ? S[l] : bS[l][i], o + i * NV * DV, 1e-6f, NK, NV, q);
        }
    } else {
        gdn_wconv_k<T><<<CH / 256, 256, 0, q>>>(raw, LD, cw, st[l], cs, lg[l].hist, CH);
#define W(PF) gdn_win_k<T, PF><<<NV, 128, 0, q>>>(cs, LD, z, b, a, A, dtb, nrm, S[l], o, NV * DV, 1e-6f, NK, NV, lg[l]); break;
        switch (v) { case 1: W(0) case 2: W(1) case 3: W(2) }
    }
}
void replay(int keep, int l, cudaStream_t q) {
#define RP(K) case K: gdn_replay_k<K><<<NV, 128, 0, q>>>(S[l], st[l], NK, NV, lg[l]); break;
    switch (keep) { RP(1) RP(2) RP(3) RP(4) RP(5) RP(6) RP(7) }
}
std::vector<float> get(const float* p, size_t n) { std::vector<float> v(n); CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); return v; }
void reset(int l) { CK(cudaMemcpy(st[l], st0[l], 3 * CH * 4, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(S[l], S0v[l], (size_t) NV * DK * DV * 4, cudaMemcpyDeviceToDevice)); }
bool eq(const std::vector<float>& a, const std::vector<float>& b) { return !memcmp(a.data(), b.data(), a.size() * 4); }
template <class F> float timed(F f, cudaStream_t q) {
    cudaGraph_t g; cudaGraphExec_t ge; CK(cudaStreamBeginCapture(q, cudaStreamCaptureModeRelaxed));
    for (int l = 0; l < L; ++l) f(l);
    CK(cudaStreamEndCapture(q, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); std::vector<float> ms;
    for (int r = 0; r < 60; ++r) { float m; cudaEventRecord(e0, q); cudaGraphLaunch(ge, q); cudaEventRecord(e1, q); CK(cudaEventSynchronize(e1)); cudaEventElapsedTime(&m, e0, e1); if (r >= 10) ms.push_back(m); }
    std::sort(ms.begin(), ms.end()); cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    return ms[ms.size() / 2] * 1e3f / L;
}
template <int T> void bench() {
    cudaStream_t q; CK(cudaStreamCreate(&q));
    const char* nm[] = {"row by row", "one pass", "ahead 1", "ahead 2"};
    printf("T %d, us per layer:", T);
    std::vector<float> o0, s0, c0, bs[8], bc[8];
    for (int v = 0; v < 4; ++v) {
        reset(3); run<T>(v, 3, q); CK(cudaStreamSynchronize(q));
        auto oo = get(o, T * NV * DV), ss = get(S[3], NV * DK * DV), cc = get(st[3], 3 * CH);
        bool ok = true; int rep = 0;
        if (v == 0) { o0 = oo, s0 = ss, c0 = cc; for (int i = 0; i + 1 < T; ++i) bs[i] = get(bS[3][i], NV * DK * DV), bc[i] = get(bst[3][i], 3 * CH); }
        else {
            ok = eq(o0, oo) && eq(s0, ss) && eq(c0, cc);
            for (int keep = 1; keep < T; ++keep) {
                replay(keep, 3, q); CK(cudaStreamSynchronize(q));
                rep += eq(get(S[3], NV * DK * DV), bs[keep - 1]) && eq(get(st[3], 3 * CH), bc[keep - 1]);
            }
        }
        float t = timed([&](int l) { run<T>(v, l, q); }, q);
        printf("  %s %.2f %s", nm[v], t, ok ? "bitwise" : "DIFFERENT"); if (v) printf(" (replay %d/%d)", rep, T - 1);
    }
    if (T > 1) printf("  replay of %d: %.2f", T - 1, timed([&](int l) { replay(T - 1, l, q); }, q));
    printf("\n");
}
}  // namespace
int main() {
    std::mt19937 r(1); std::normal_distribution<float> nd;
    auto mk = [&](size_t n, float sc, float off) { std::vector<float> v(n); for (auto& f : v) f = off + sc * nd(r); float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemcpy(p, v.data(), n * 4, cudaMemcpyHostToDevice)); return p; };
    proj = mk((size_t) 8 * LD, 1.f, 0.f); cw = mk(4 * CH, 0.5f, 0.f); A = mk(NV, 0.01f, -0.1f); dtb = mk(NV, 0.5f, -1.f); nrm = mk(DV, 0.1f, 1.f); cs = mk(8 * CH, 0, 0); o = mk(8 * NV * DV, 0, 0);
    for (int l = 0; l < L; ++l) {
        st0[l] = mk(3 * CH, 1.f, 0.f); S0v[l] = mk(NV * DK * DV, 0.1f, 0.f); st[l] = mk(3 * CH, 0, 0); S[l] = mk(NV * DK * DV, 0, 0); reset(l);
        for (int i = 0; i < 7; ++i) bst[l][i] = mk(3 * CH, 0, 0), bS[l][i] = mk(NV * DK * DV, 0, 0);
        lg[l] = {mk(11 * CH, 0, 0), mk(8 * NK * DK, 0, 0), mk(8 * NV * DV, 0, 0), mk(8 * NV, 0, 0), mk(NV * DK * DV, 0, 0)};
    }
    bench<1>(); bench<2>(); bench<3>(); bench<4>(); bench<6>(); bench<8>();
}
