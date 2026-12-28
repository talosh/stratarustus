// T104: the QSA selection of a decode window as production runs it (wm_qsa_keys + wm_qsa_select), against the reworked chain of WM_QSA_V3=1 with separate
// and with merged launches, all from the engine's own source. Every output is compared bit for bit, also where the dense window ends, with score ties, zero
// scores and scores outside the histogram. build and run: bench/kern/qsa_bench.sh [card]
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <cuda_runtime.h>
#include "../../crates/wm-cuda/kernels/qsa.cu"
#define CK(x) do { cudaError_t e_ = (cudaError_t) (x); if (e_ != cudaSuccess) { printf("%s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static double med(std::vector<float>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int main() {
    setenv("WM_QSA_V3", "0", 1);   // chain 0 is the older one; the others are called directly
    const int N = 10, NX = 13, CAP = 147456, GS = CAP / 4, RD = 128; const float BASE = 1e6f, EPS = 1e-6f;
    int sm; CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); printf("%s, %d SMs\n", pr.name, sm);
    CK(wm_qsa_set_comp16(1)); std::mt19937 r(7); std::normal_distribution<float> nd;
    struct L { uint16_t *wk, *wq; __half* comp; } S[NX];
    std::vector<uint16_t> k(128 * 2048), q(512 * 2048), c((size_t) GS * 128);
    auto bf = [&](float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t) (u >> 16); };
    auto up = [&](auto*& d, const auto& v) { CK(cudaMalloc(&d, v.size() * sizeof(v[0]))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice)); };
    for (int i = 0; i < NX; ++i) {
        for (auto& x : k) x = bf(nd(r) * 0.02f);
        for (auto& x : q) x = bf(nd(r) * 0.02f);
        // keys: noise plus a slow drift, every 97th group a copy of an earlier one (ties). Three more for the checks, not timed. 10: only every 90th group is not zero
        // (thousands of ties at 0), 11: tiny, 12: huge (the first and the last bin of the histogram)
        std::vector<float> dr(128); const float sc = i == 11 ? 1e-7f : i == 12 ? 2e3f : 1.f;
        for (int g = 0; g < GS; ++g) {
            if (g % 64 == 0) for (auto& d : dr) d = nd(r) * 0.7f;
            for (int d = 0; d < 128; ++d) { const __half h = __float2half_rn(i == 10 && g % 90 ? 0.f : (nd(r) + dr[d]) * sc); memcpy(&c[(size_t) g * 128 + d], &h, 2); }
            if (g % 97 == 96) memcpy(&c[(size_t) g * 128], &c[(size_t) (g - 60) * 128], 256);
        }
        up(S[i].wk, k), up(S[i].wq, q); uint16_t* cd; up(cd, c); S[i].comp = (__half*) cd;
    }
    std::vector<float> xh(8 * 2048), one(512, 1.f), rh(1024 * 128); for (auto& f : xh) f = nd(r); for (auto& f : rh) f = nd(r);
    float *x, *raw, *qb, *gs, *kn; int *sel, *pos; up(x, xh), up(raw, rh), up(kn, one); const size_t GB = (size_t) 8 * GS * 4;
    CK(cudaMalloc(&qb, 8 * 512 * 4)); CK(cudaMalloc(&gs, GB)); CK(cudaMalloc(&sel, 8 * NSEL * 4)); CK(cudaMalloc(&pos, 32)); cudaStream_t s; CK(cudaStreamCreate(&s));
    // 0: production (the switch is not set in this process); 1: reworked, separate launches; 2: merged launches
    auto chain = [&](int i, int t, int v) {
        float* comp = (float*) S[i].comp;
        if (v == 0) {
            CK(wm_qsa_keys(S[i].wk, 0, kn, x, 2048, raw, comp, pos, t, RD, BASE, EPS, s));
            CK(wm_qsa_select(S[i].wq, 0, kn, x, 2048, comp, qb, gs, GS, sel, pos, t, RD, BASE, EPS, sm, s));
        } else if (v == 1) {
            mv3(S[i].wk, x, 2048, raw, IHD, pos, t, 1, 0, 128, s); compress3_k<<<t, IHD, 0, s>>>(raw, S[i].comp, kn, pos, RD, BASE, EPS);
            mv3(S[i].wq, x, 2048, qb, IH * IHD, pos, t, 0, 1, 256, s); qprep3_k<<<dim3(IH, t), IHD, 0, s>>>(qb, kn, pos, RD, BASE, EPS); score_topk3(qb, comp, gs, GS, sel, pos, t, s);
        } else CK(qsa_window3(S[i].wk, S[i].wq, kn, kn, x, 2048, raw, comp, qb, gs, GS, sel, pos, t, RD, BASE, EPS, s));
    };
    auto run = [&](auto body) {
        cudaGraph_t g; cudaGraphExec_t ge; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed)); for (int i = 0; i < N; ++i) body(i); CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); std::vector<float> v;
        for (int k = 0; k < 41; ++k) { float m; cudaEventRecord(a, s); cudaGraphLaunch(ge, s); cudaEventRecord(b, s); CK(cudaEventSynchronize(b)); cudaEventElapsedTime(&m, a, b); if (k > 5) v.push_back(m * 1e3f / N); }
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaEventDestroy(a); cudaEventDestroy(b); return med(v); };
    auto get = [&](const void* p, size_t n) { std::vector<uint8_t> v(n); CK(cudaMemcpy(v.data(), p, n, cudaMemcpyDeviceToHost)); return v; };
    bool ok = true; int cases = 0;
    for (int ctx : {5, 2040, 2047, 3000, 16390, 35000, 60000, 110000, 146000}) for (int t = 1; t <= 8; ++t) {
        int ph[8]; for (int j = 0; j < 8; ++j) ph[j] = ctx + j; CK(cudaMemcpy(pos, ph, 32, cudaMemcpyHostToDevice));
        const int g0 = ctx / 4; const size_t cb = 3 * 256;   // groups g0 .. g0 + 2 can be completed by this window
        for (int i : {0, 1, 2, 10, 11, 12}) {
            std::vector<uint8_t> ref[5]; const auto c0 = get(S[i].comp + (size_t) g0 * 128, cb);
            for (int v = 0; v < 3; ++v) {
                CK(cudaMemcpy(raw, rh.data(), rh.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(S[i].comp + (size_t) g0 * 128, c0.data(), cb, cudaMemcpyHostToDevice));
                CK(cudaMemset(qb, 0, 8 * 512 * 4)); CK(cudaMemset(gs, 0, GB)); CK(cudaMemset(sel, 1, 8 * NSEL * 4)); chain(i, t, v); CK(cudaStreamSynchronize(s));
                std::vector<uint8_t> o[5] = {get(raw, rh.size() * 4), get(S[i].comp + (size_t) g0 * 128, cb), get(qb, 8 * 512 * 4), get(gs, GB), get(sel, 8 * NSEL * 4)};
                if (v == 0) { for (int z = 0; z < 5; ++z) ref[z] = o[z]; continue; }
                bool e = true; for (int z = 0; z < 5; ++z) e &= o[z] == ref[z];
                if (!e) printf("  DIFFERENT at ctx %d, %d rows, layer %d, chain %d: raw %d keys %d queries %d scores %d selection %d\n", ctx, t, i, v, o[0] == ref[0], o[1] == ref[1], o[2] == ref[2], o[3] == ref[3], o[4] == ref[4]);
                ok &= e, ++cases;
            }
        }
        if (ctx < 35000 || (ctx != 35000 && t < 7)) continue;
        const double a = run([&](int i) { chain(i, t, 0); }), b = run([&](int i) { chain(i, t, 1); }), d = run([&](int i) { chain(i, t, 2); });
        printf("context %6d, %d rows: selection chain %6.1f -> %5.1f separate, %5.1f merged us\n", ctx, t, a, b, d); fflush(stdout);
    }
    printf("%d comparisons of 5 outputs: %s\n", cases, ok ? "all identical" : "OUTPUTS DIFFER"); return !ok;
}
