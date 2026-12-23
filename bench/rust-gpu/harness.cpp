// Times the same two kernels built by different compilers, all loaded as cubins and launched through cuLaunchKernel.
// harness <fgemm|mmq> <ref cubin>,<entry>,<dynamic shared bytes> <name>=<cubin>,<entry>,<bytes> ...   [env ROUNDS, MS]
// Every variant is timed between two runs of the reference; the ratio uses their mean. Output compared bit for bit.
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#define CK(x) do { CUresult r_ = (x); if (r_) { const char* e_; cuGetErrorString(r_, &e_); fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, e_); exit(1); } } while (0)
struct V { std::string name; CUfunction f; int shm; };
static V load(std::string s) {
    V v; size_t e = s.find('='); v.name = e == std::string::npos ? "C++ (nvcc)" : s.substr(0, e); if (e != std::string::npos) s = s.substr(e + 1);
    size_t a = s.find(','), b = s.rfind(','); CUmodule m; CK(cuModuleLoad(&m, s.substr(0, a).c_str()));
    CK(cuModuleGetFunction(&v.f, m, s.substr(a + 1, b - a - 1).c_str())); v.shm = atoi(s.substr(b + 1).c_str()); return v;
}
static CUdeviceptr up(const void* p, size_t n) { CUdeviceptr d; CK(cuMemAlloc(&d, n)); CK(cuMemcpyHtoD(d, p, n)); return d; }
int main(int c, char** a) {
    const bool fg = !strcmp(a[1], "fgemm"); const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 12; const double ms = getenv("MS") ? atof(getenv("MS")) : 15;
    CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuCtxCreate(&ctx, 0, dev)); char nm[99]; cuDeviceGetName(nm, 99, dev);
    std::vector<V> v; for (int i = 2; i < c; ++i) v.push_back(load(a[i]));
    std::mt19937 g(7); std::normal_distribution<float> nd; const int k = 2048;
    printf("%s, %s\n", nm, a[1]);
    const std::vector<std::pair<int, int>> shapes = fg ? std::vector<std::pair<int, int>>{{128, 256}, {256, 512}, {256, 2048}} : std::vector<std::pair<int, int>>{{256, 256}, {256, 2048}, {2048, 2048}};
    for (auto [rows, t] : shapes) {
        CUdeviceptr w, x, xd = 0, y; const int nb = k / 32;
        if (fg) {
            std::vector<float> W((size_t) rows * k), X((size_t) t * k); for (auto& z : W) z = nd(g) * .02f; for (auto& z : X) z = nd(g);
            w = up(W.data(), W.size() * 4), x = up(X.data(), X.size() * 4);
        } else {
            std::vector<int8_t> W((size_t) rows * k + (size_t) rows * nb * 2), X((size_t) t * k); std::vector<float> D((size_t) t * nb);
            for (size_t i = 0; i < (size_t) rows * k; ++i) W[i] = (int8_t) (g() % 255 - 127); for (auto& z : X) z = (int8_t) (g() % 255 - 127); for (auto& z : D) z = 1e-3f * (1 + (g() % 1000) / 1000.f);
            uint16_t* h = (uint16_t*) (W.data() + (size_t) rows * k); for (int i = 0; i < rows * nb; ++i) h[i] = 0x1000 + g() % 0x0800;  // normal half floats around 5e-4
            w = up(W.data(), W.size()), x = up(X.data(), X.size()), xd = up(D.data(), D.size() * 4);
        }
        const size_t yn = (size_t) rows * t * 4; CK(cuMemAlloc(&y, yn));
        auto launch = [&](const V& q) {
            CUdeviceptr u = w; int R = rows, K = k, T = t;
            void* pf[] = {&w, &x, &K, &y, &R, &R, &K, &T}; void* pm[] = {&w, &u, &x, &xd, &y, &R, &K, &T};
            if (fg) CK(cuLaunchKernel(q.f, (rows + 31) / 32, (t + 31) / 32, 1, 256, 1, 1, q.shm, 0, pf, 0));
            else CK(cuLaunchKernel(q.f, (t + 63) / 64, (rows + 127) / 128, 1, 256, 1, 1, q.shm, 0, pm, 0));
        };
        CUevent e0, e1; cuEventCreate(&e0, 0); cuEventCreate(&e1, 0);
        auto run = [&](const V& q, int n) { cuEventRecord(e0, 0); for (int i = 0; i < n; ++i) launch(q); cuEventRecord(e1, 0); CK(cuEventSynchronize(e1)); float f; cuEventElapsedTime(&f, e0, e1); return 1000. * f / n; };
        std::vector<uint32_t> ref(yn / 4), out(yn / 4); std::vector<size_t> diff(v.size());
        for (size_t i = 0; i < v.size(); ++i) { CK(cuMemsetD8(y, 0xAB, yn)); launch(v[i]); CK(cuCtxSynchronize()); CK(cuMemcpyDtoH(i ? out.data() : ref.data(), y, yn)); if (i) for (size_t j = 0; j < ref.size(); ++j) diff[i] += out[j] != ref[j]; }
        run(v[0], 200); const int n = std::max(1, (int) (1000 * ms / run(v[0], 20)));
        std::vector<std::vector<double>> r(v.size()); std::vector<double> bt;
        for (int k0 = 0; k0 < rounds; ++k0) { double p = run(v[0], n); bt.push_back(p); for (size_t j = 1; j < v.size(); ++j) { size_t i = 1 + (j - 1 + k0) % (v.size() - 1); double q = run(v[i], n), z = run(v[0], n); r[i].push_back(.5 * (p + z) / q); p = z; } }
        std::sort(bt.begin(), bt.end()); printf("rows %d x k %d, %d tokens: C++ %.1f us\n", rows, k, t, bt[bt.size() / 2]);
        for (size_t i = 1; i < v.size(); ++i) { double m = 0, s = 0; for (double q : r[i]) m += q / r[i].size(); for (double q : r[i]) s += (q - m) * (q - m); s = sqrt(s / (r[i].size() - 1) / r[i].size());
            printf("   %-28s x%.3f +- %.3f   %s\n", v[i].name.c_str(), m, s, diff[i] ? (std::to_string(diff[i]) + " of " + std::to_string(ref.size()) + " values DIFFER").c_str() : "bitwise equal"); }
        cuMemFree(w), cuMemFree(x), cuMemFree(y); if (xd) cuMemFree(xd);
    }
}
