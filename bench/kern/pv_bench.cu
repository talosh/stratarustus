// T106: attention over the selected positions in decode windows, through the engine's own entry point (wm_attn_sel_rows, preparation already done): scores,
// value sums and output with WM_ATTN_V3 off and on. Every output is compared bit for bit, also where the dense window ends and with short lists.
// build and run: bench/kern/qsa_bench.sh <card> pv_bench
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "../../crates/wm-cuda/kernels/attn_decode.cu"
#define CK(x) do { cudaError_t e_ = (cudaError_t) (x); if (e_ != cudaSuccess) { printf("%s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static double med(std::vector<float>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int main() {
    const int N = 10, R = 8; int sm; CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    printf("%s, %d SMs, f16 keys and values: %d %d\n", pr.name, sm, (int) kh(), (int) vh()); if (!kh() || !vh()) return 1;
    std::mt19937 r(5); std::normal_distribution<float> nd; bool ok = true; int cases = 0;
    auto get = [&](const void* p, size_t n) { std::vector<uint8_t> v(n); CK(cudaMemcpy(v.data(), p, n, cudaMemcpyDeviceToHost)); return v; };
    for (int dr = 0; dr < 2; ++dr) {   // the trunk's card (8 heads, 1 kv head, lists behind a long context), the drafter (16 heads, 2 kv heads, any length)
        const int NH = dr ? 16 : 8, NKV = dr ? 2 : 1, P = dr ? 2064 : 36000, SKIP = dr ? 0 : 1; __half *kc[N], *vc[N];
        std::vector<uint16_t> h((size_t) P * NKV * HD);
        for (int i = 0; i < N; ++i) for (int z = 0; z < 2; ++z) {
            for (auto& x : h) { const __half f = __float2half_rn(nd(r)); memcpy(&x, &f, 2); }
            auto& d = z ? vc[i] : kc[i]; CK(cudaMalloc(&d, h.size() * 2)); CK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        }
        float *q, *qg, *scs, *part, *o; int *sel, *pos; std::vector<float> qh(R * NH * HD), gh(R * NH * 2 * HD); for (auto& x : qh) x = nd(r) * 0.3f; for (auto& x : gh) x = nd(r);
        const size_t SB = (size_t) R * NH * SEL_STRIDE * 4, PB = (size_t) R * NH * NSPLIT * (2 + HD) * 4, OB = (size_t) R * NH * HD * 4;
        CK(cudaMalloc(&q, qh.size() * 4)); CK(cudaMemcpy(q, qh.data(), qh.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&qg, gh.size() * 4)); CK(cudaMemcpy(qg, gh.data(), gh.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&scs, SB)); CK(cudaMalloc(&part, PB)); CK(cudaMalloc(&o, OB)); CK(cudaMalloc(&sel, R * NSEL * 4)); CK(cudaMalloc(&pos, R * 4)); cudaStream_t s; CK(cudaStreamCreate(&s));
        auto lists = [&](int ctx) {   // up to 2051 positions: all of them; beyond: 512 random groups of 4 and the open tail (the drafter's ring holds the last ones)
            std::vector<int> sl(R * NSEL, -1), ph(R);
            for (int j = 0; j < R; ++j) { const int n = ctx + j + 1; ph[j] = n - 1;
                if (n <= NSEL || dr) { for (int i = 0; i < std::min(n, NSEL); ++i) sl[j * NSEL + i] = n <= NSEL ? i : i < 2048 + n % 4 ? (n - 2048 - n % 4 + i) % P : -1; continue; }
                std::vector<int> g(n / 4); for (int i = 0; i < n / 4; ++i) g[i] = i; std::mt19937 rr(9 + j); std::shuffle(g.begin(), g.end(), rr); g.resize(512); std::sort(g.begin(), g.end());
                for (int i = 0; i < NSEL; ++i) sl[j * NSEL + i] = i < 2048 ? g[i / 4] * 4 + i % 4 : i - 2048 < n % 4 ? n / 4 * 4 + i - 2048 : -1; }
            CK(cudaMemcpy(sel, sl.data(), sl.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(pos, ph.data(), R * 4, cudaMemcpyHostToDevice)); };
        auto attn = [&](int i, int t, int v) { g_v3 = v; CK(wm_attn_sel_rows(qg, nullptr, nullptr, nullptr, nullptr, q, (float*) kc[i], (float*) vc[i], sel, scs, part, o, pos, 0, 0.f, 0.f, NH, NKV, t, NH * 2 * HD, NH * HD, 0, SKIP, s, nullptr, nullptr, nullptr, 0)); };
        auto run = [&](int t, int v) {
            cudaGraph_t g; cudaGraphExec_t ge; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed)); for (int i = 0; i < N; ++i) attn(i, t, v); CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
            cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); std::vector<float> w;
            for (int k = 0; k < 41; ++k) { float m; cudaEventRecord(a, s); cudaGraphLaunch(ge, s); cudaEventRecord(b, s); CK(cudaEventSynchronize(b)); cudaEventElapsedTime(&m, a, b); if (k > 9) w.push_back(m * 1e3f / N); }
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaEventDestroy(a); cudaEventDestroy(b); return med(w); };
        for (int ctx : dr ? std::vector<int>{0, 31, 200, 255, 1000, 2046, 2050, 60000} : std::vector<int>{300, 2042, 2047, 2049, 3000, 35000}) {
            lists(ctx);
            for (int t = 1; t <= R; ++t) for (int i = 0; i < 3; ++i) {
                std::vector<uint8_t> ref[3];
                for (int v = 0; v < 2; ++v) {
                    CK(cudaMemset(scs, 0, SB)); CK(cudaMemset(part, 0, PB)); CK(cudaMemset(o, 0, OB)); attn(i, t, v); CK(cudaStreamSynchronize(s));
                    std::vector<uint8_t> x[3] = {get(scs, SB), get(part, PB), get(o, OB)}; if (!v) { for (int z = 0; z < 3; ++z) ref[z] = x[z]; continue; }
                    const bool e = x[0] == ref[0] && x[1] == ref[1] && x[2] == ref[2]; ok &= e, ++cases;
                    if (!e) printf("  DIFFERENT %s context %d, %d rows, layer %d: scores %d sums %d output %d\n", dr ? "drafter" : "trunk", ctx, t, i, x[0] == ref[0], x[1] == ref[1], x[2] == ref[2]);
                }
            }
        }
        for (int t : {1, 2, 3, 4, 6}) if (!dr || t < 3) printf("%s %d rows: scores + sums + combine %5.1f -> %4.1f us\n", dr ? "drafter" : "trunk  ", t, run(t, 0), run(t, 1)), fflush(stdout);
        for (int i = 0; i < N; ++i) cudaFree(kc[i]), cudaFree(vc[i]);
    }
    printf("%d comparisons of 3 outputs: %s\n", cases, ok ? "all identical" : "OUTPUTS DIFFER"); return !ok;
}
