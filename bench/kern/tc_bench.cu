// T006: INT8 tensor-core GEMMs vs the DP4A production kernels on synthetic operands, bitwise check and timing.
// build: nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/tc_bench bench/kern/tc_bench.cu
#include "../../crates/wm-cuda/kernels/prefill.cu"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
template <class F> double med(F f, int n = 21) {
    std::vector<double> v;
    for (int i = 0; i < n; ++i) {
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a); f(); cudaEventRecord(b); CK(cudaEventSynchronize(b));
        float ms; cudaEventElapsedTime(&ms, a, b); v.push_back(ms); cudaEventDestroy(a); cudaEventDestroy(b);
    }
    std::sort(v.begin(), v.end()); return v[n / 2];
}
int main() {
    std::mt19937 g(1);
    struct S { const char* n; int rows, k; bool sw; } sh[] = {{"proj 4608x2048", 4608, 2048, false}, {"qkv 8704x2048", 8704, 2048, false}, {"out 2048x4096", 2048, 4096, false},
        {"gr down 256x8192", 256, 8192, false}, {"gr up 8192x256", 8192, 256, false}, {"shared swiglu 1024x2048", 1024, 2048, true}, {"small 320x2048", 320, 2048, false}};
    const char* only = getenv("T"); for (int t : {100, 512, 1024, 2048}) for (auto& s : sh) { if (only && atoi(only) != t) continue;
        const int nb = s.k / 32; const size_t wb = (size_t) s.rows * s.k + (size_t) s.rows * nb * 2;
        auto mkw = [&]() { std::vector<uint8_t> w(wb); for (size_t i = 0; i < (size_t) s.rows * s.k; ++i) w[i] = (uint8_t) (int8_t) ((int) (g() % 255) - 127);
            auto* d = (uint16_t*) (w.data() + (size_t) s.rows * s.k); for (size_t i = 0; i < (size_t) s.rows * nb; ++i) d[i] = 0x1000 + g() % 0x0800; 
            uint8_t* p; CK(cudaMalloc(&p, wb)); CK(cudaMemcpy(p, w.data(), wb, cudaMemcpyHostToDevice)); return p; };
        uint8_t *w = mkw(), *u = mkw(); std::vector<int8_t> x((size_t) t * s.k); for (auto& v : x) v = (int) (g() % 255) - 127;
        std::vector<float> xd((size_t) t * nb); for (auto& v : xd) v = (g() % 1000 + 1) * 1e-5f;
        int8_t* dx; float *dd, *y0, *y1; const size_t ny = (size_t) t * s.rows;
        CK(cudaMalloc(&dx, x.size())); CK(cudaMalloc(&dd, xd.size() * 4)); CK(cudaMalloc(&y0, ny * 4)); CK(cudaMalloc(&y1, ny * 4));
        CK(cudaMemcpy(dx, x.data(), x.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dd, xd.data(), xd.size() * 4, cudaMemcpyHostToDevice));
        auto dp = [&] {
            if (s.sw) mmq_q8p_k<true, MB, 2><<<dim3((s.rows + MB - 1) / MB, (t + 63) / 64), 256>>>(w, u, dx, dd, y0, s.rows, s.k, t);
            else if (s.k == 8192 || s.k == 256) mmq_q8p_k<false><<<dim3((s.rows + MB - 1) / MB, (t + 63) / 64), 256>>>(w, nullptr, dx, dd, y0, s.rows, s.k, t);
            else mmq_r8_k<<<dim3((t + 63) / 64, (s.rows + 127) / 128), 256>>>(w, dx, dd, y0, s.rows, s.k, t); };
        auto tc = [&] {
            if (s.sw) mmq_tc_k<true><<<dim3((t + 63) / 64, (s.rows + 63) / 64), 256>>>(w, u, dx, dd, y1, s.rows, s.k, t);
            else mmq_tc_k<false><<<dim3((t + 63) / 64, (s.rows + 127) / 128), 256>>>(w, nullptr, dx, dd, y1, s.rows, s.k, t); };
        const double a = med(dp), b = med(tc); CK(cudaGetLastError());
        std::vector<float> h0(ny), h1(ny); CK(cudaMemcpy(h0.data(), y0, ny * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h1.data(), y1, ny * 4, cudaMemcpyDeviceToHost));
        size_t bad = 0; for (size_t i = 0; i < ny; ++i) bad += memcmp(&h0[i], &h1[i], 4) != 0;
        printf("T %4d %-24s dp4a %7.3f ms  tc %7.3f ms  x%.2f  %.2f TMAC/s  %s (%zu)\n", t, s.n, a, b, a / b, (double) s.rows * s.k * t * (s.sw ? 2 : 1) / b / 1e9, bad ? "DIFF" : "bitwise", bad);
        cudaFree(w); cudaFree(u); cudaFree(dx); cudaFree(dd); cudaFree(y0); cudaFree(y1);
    }
    // routed experts: 256 experts of split padded Q6_K (random codes / scales), a skewed routing, real entry points
    for (int t : {128, 512, 1024, 2048}) { if (only && atoi(only) != t) continue;
        const int ff = 256, dim = 2048, ne = 256;
        auto mk = [&](size_t blocks) { std::vector<uint8_t> w((blocks + 7) / 8 * GB8); for (auto& v : w) v = g();
            for (size_t b = 0; b < (blocks + 7) / 8; ++b) for (int i = 0; i < 8; ++i) ((uint16_t*) (w.data() + b * GB8 + 1664))[i] = 0x1000 + g() % 0x0800;
            uint8_t* p; CK(cudaMalloc(&p, w.size())); CK(cudaMemcpy(p, w.data(), w.size(), cudaMemcpyHostToDevice)); return p; };
        uint8_t *gt = mk((size_t) ne * ff * 8), *up = mk((size_t) ne * ff * 8), *dn = mk((size_t) ne * dim);
        std::vector<float> x((size_t) t * dim); std::normal_distribution<float> nd; for (auto& v : x) v = nd(g);
        std::vector<int> ids((size_t) t * 8);
        for (int r = 0; r < t; ++r) for (int s = 0; s < 8; ++s) { bool dup; do { const double u = (g() % 100000) / 1e5; ids[r * 8 + s] = (int) (u * u * 256) & 255; dup = false; for (int q = 0; q < s; ++q) dup |= ids[r * 8 + q] == ids[r * 8 + s]; } while (dup); }
        float *dx, *a, *y; int *di, *of, *pe; const size_t na = (size_t) t * 8 * ff, ny = (size_t) t * 8 * dim;
        CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&a, na * 4)); CK(cudaMalloc(&y, ny * 4)); CK(cudaMalloc(&di, ids.size() * 4)); CK(cudaMalloc(&of, 257 * 4)); CK(cudaMalloc(&pe, ids.size() * 4));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(di, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        if (t > 1024) { printf("(t > 1024 needs the sort limit raised)\n"); break; }
        wm_moe_sort(di, t, of, pe, 0);
        std::vector<float> A[2], Y[2]; double tg[2], td[2];
        for (int tc = 0; tc < 2; ++tc) {
            tc_force = tc;
            tg[tc] = med([&] { wm_moe_gate_up_dp(gt, up, of, pe, dx, a, ff, dim, t, 0); });
            td[tc] = med([&] { wm_moe_down_dp(dn, of, pe, a, y, ff, dim, t, 0); });
            CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            A[tc].resize(na); Y[tc].resize(ny); CK(cudaMemcpy(A[tc].data(), a, na * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(Y[tc].data(), y, ny * 4, cudaMemcpyDeviceToHost));
        }
        printf("experts T %4d gate_up %7.3f -> %7.3f ms x%.2f %s   down %7.3f -> %7.3f ms x%.2f %s\n", t, tg[0], tg[1], tg[0] / tg[1], memcmp(A[0].data(), A[1].data(), na * 4) ? "DIFF" : "bitwise",
               td[0], td[1], td[0] / td[1], memcmp(Y[0].data(), Y[1].data(), ny * 4) ? "DIFF" : "bitwise");
    }
}
