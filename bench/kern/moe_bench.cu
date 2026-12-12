// Q6F-A1: routed-expert prefill GEMM bench on a real dumped call (WM_DUMP_MOE, crates/wm-engine/src/tp/prefill.rs).
// Includes the production kernels (crates/wm-cuda/kernels/prefill.cu) in this translation unit, replays the dumped
// call, checks the production outputs against the dump (bitwise), then times each stage and each candidate kernel.
//
// build: nvcc -O3 -std=c++17 -arch=sm_61 -lineinfo -o target/q6f/moe_bench bench/kern/moe_bench.cu
// run:   target/q6f/moe_bench <dump dir> [rows ...]   (rows: replay sizes; rows > dump repeat the dumped rows)
#include "../../crates/wm-cuda/kernels/prefill.cu"
#include "moe_cand.cuh"
#include "moe_r.cuh"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static std::vector<char> slurp(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { perror(p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    std::vector<char> v(ftell(f));
    fseek(f, 0, SEEK_SET);
    if (fread(v.data(), 1, v.size(), f) != v.size()) exit(1);
    fclose(f);
    return v;
}
template <typename T> static T* up(const std::vector<char>& h, size_t bytes = 0) {
    T* d;
    if (!bytes) bytes = h.size();
    CK(cudaMalloc(&d, bytes));
    CK(cudaMemcpy(d, h.data(), std::min(bytes, h.size()), cudaMemcpyHostToDevice));
    return d;
}
struct Timer {
    cudaEvent_t a, b;
    Timer() { cudaEventCreate(&a); cudaEventCreate(&b); }
    template <typename F> float ms(F f, int reps = 20) {
        f();
        CK(cudaDeviceSynchronize());
        std::vector<float> v;
        for (int i = 0; i < reps; ++i) {
            cudaEventRecord(a);
            f();
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float m;
            cudaEventElapsedTime(&m, a, b);
            v.push_back(m);
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }
};
static double maxrel(const std::vector<float>& a, const std::vector<float>& b, size_t* nbit) {
    double mx = 0, ref = 0;
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (memcmp(&a[i], &b[i], 4)) ++diff;
        mx = std::max(mx, (double) fabsf(a[i] - b[i]));
        ref = std::max(ref, (double) fabsf(b[i]));
    }
    *nbit = diff;
    return mx / (ref > 0 ? ref : 1);
}
template <typename T> static std::vector<T> down(const T* d, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: moe_bench <dump dir> [rows ...]\n"); return 2; }
    std::string dir = argv[1];
    int t0 = 0, ff = 0, dim = 0;
    {
        auto m = slurp(dir + "/meta.txt");
        m.push_back(0);
        sscanf(m.data(), "t %d\nff %d\ndim %d", &t0, &ff, &dim);
    }
    auto hx = slurp(dir + "/x.f32"), hids = slurp(dir + "/ids.i32"), hw = slurp(dir + "/wts.f32");
    auto hact = slurp(dir + "/act.f32"), hy = slurp(dir + "/y.f32");
    auto hg = slurp(dir + "/gate.q6s"), hu = slurp(dir + "/up.q6s"), hd = slurp(dir + "/down.q6s");
    uint8_t *g = up<uint8_t>(hg), *u = up<uint8_t>(hu), *dn = up<uint8_t>(hd);
    std::vector<int> rows_list;
    for (int i = 2; i < argc; ++i) rows_list.push_back(atoi(argv[i]));
    if (rows_list.empty()) rows_list = {t0};
    // routing histogram of the dump
    {
        std::vector<int> c(256);
        const int* id = (const int*) hids.data();
        for (int i = 0; i < t0 * 8; ++i) c[id[i]]++;
        std::sort(c.begin(), c.end());
        printf("dump: t %d ff %d dim %d; pairs per expert min %d p25 %d median %d p75 %d p95 %d max %d; empty %ld\n", t0, ff, dim, c[0], c[64],
               c[128], c[192], c[243], c[255], (long) std::count(c.begin(), c.end(), 0));
    }
    Timer tm;
    for (int t : rows_list) {
        // inputs for t rows: dumped rows repeated
        std::vector<char> x((size_t) t * dim * 4), ids((size_t) t * 32), w((size_t) t * 32);
        for (int r = 0; r < t; ++r) {
            memcpy(&x[(size_t) r * dim * 4], &hx[(size_t) (r % t0) * dim * 4], dim * 4);
            memcpy(&ids[(size_t) r * 32], &hids[(size_t) (r % t0) * 32], 32);
            memcpy(&w[(size_t) r * 32], &hw[(size_t) (r % t0) * 32], 32);
        }
        float* dx = up<float>(x);
        int* dids = up<int>(ids);
        float* dw = up<float>(w);
        int *offs, *perm;
        CK(cudaMalloc(&offs, 257 * 4));
        CK(cudaMalloc(&perm, (size_t) t * 8 * 4));
        float *act, *yp, *y;
        CK(cudaMalloc(&act, (size_t) t * 8 * ff * 4));
        CK(cudaMalloc(&yp, (size_t) t * 8 * dim * 4));
        CK(cudaMalloc(&y, (size_t) t * dim * 4));
        if (wm_moe_sort(dids, t, offs, perm, nullptr)) { fprintf(stderr, "sort\n"); return 1; }
        auto gu = [&] { wm_moe_gate_up_dp(g, u, offs, perm, dx, act, ff, dim, t, nullptr); };
        auto dd = [&] { wm_moe_down_dp(dn, offs, perm, act, yp, ff, dim, t, nullptr); };
        auto cb = [&] { wm_moe_combine(yp, dw, y, t, dim, 8, nullptr); };
        gu(); dd(); cb();
        CK(cudaDeviceSynchronize());
        if (t == t0) {
            size_t nb;
            auto a = down(act, (size_t) t * 8 * ff);
            std::vector<float> ra((float*) hact.data(), (float*) hact.data() + a.size());
            double e1 = maxrel(a, ra, &nb);
            printf("check act vs dump: %zu differing, max rel %.3g\n", nb, e1);
            auto yy = down(y, (size_t) t * dim);
            std::vector<float> ry((float*) hy.data(), (float*) hy.data() + yy.size());
            double e2 = maxrel(yy, ry, &nb);
            printf("check y   vs dump: %zu differing, max rel %.3g\n", nb, e2);
        }
        const float tg = tm.ms(gu), td = tm.ms(dd), tc = tm.ms(cb);
        const double macs = (double) t * 8 * ff * dim * 3;
        printf("t %5d  prod: gate_up %.3f ms  down %.3f ms  combine %.3f ms  total %.3f ms  (%.2f T dp4a-eq/s at 2 planes)\n", t, tg, td, tc,
               tg + td + tc, macs * 2 / 4 / ((tg + td) * 1e-3) / 1e12);
        if (getenv("MOE_R")) {  // Q6R research candidates (bench/kern/moe_r.cuh)
            moe_research(t, ff, dim, g, u, dn, offs, perm, dx, act, yp, tm);
        } else {
            cand_run(t, ff, dim, g, u, dn, offs, perm, dx, dw, act, yp, y, tm);
            cand_g8(t, ff, dim, g, u, dn, offs, perm, dx, act, yp, tm);
        }
        cudaFree(dx); cudaFree(dids); cudaFree(dw); cudaFree(offs); cudaFree(perm); cudaFree(act); cudaFree(yp); cudaFree(y);
    }
    return 0;
}
