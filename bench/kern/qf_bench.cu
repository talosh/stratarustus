// T012: quantise + matvec (two launches) vs the fused q8p_tq_k, T = 1..4, bitwise and cold-L2 timing (wall of a chain of
// 64 calls with L2 rotated by the weights of the other matrices, so launch gaps count as they do in a decode graph).
// build: nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/qf_bench bench/kern/qf_bench.cu
#include "../../crates/wm-cuda/kernels/q8_0_matvec_dp4a.cu"
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
int main() {
    std::mt19937 g(3); std::normal_distribution<float> nd; cudaStream_t st; CK(cudaStreamCreate(&st));
    for (auto [rows, k, sw] : {std::tuple<int,int,int>{6176, 2048, 0}, {4608, 2048, 0}, {1024, 4096, 0}, {2048, 256, 0}, {256, 2048, 1}, {2048, 2048, 0}}) for (int T = 1; T <= 4; ++T) {
        const int nb = k / 32, N = 12; const size_t wb = (size_t) rows * k + (size_t) rows * nb * 2;
        std::vector<uint8_t*> W(N), G(N);
        std::vector<uint8_t> hw(wb);
        for (int i = 0; i < N; ++i) for (auto* V : {&W, &G}) { for (size_t j = 0; j + 4 <= hw.size(); j += 4) *(uint32_t*) &hw[j] = g(); for (size_t j = 0; j < (size_t) rows * nb; ++j) ((uint16_t*) (hw.data() + (size_t) rows * k))[j] = 0x1000 + g() % 0x800;
            CK(cudaMalloc(&(*V)[i], wb)); CK(cudaMemcpy((*V)[i], hw.data(), wb, cudaMemcpyHostToDevice)); }
        std::vector<float> hx(T * k); for (auto& v : hx) v = nd(g); for (int i = 0; i < 32; ++i) hx[i] = 0.f;
        float *x, *y[2], *xd; int8_t* xq; CK(cudaMalloc(&x, T * k * 4)); CK(cudaMalloc(&xd, T * nb * 4)); CK(cudaMalloc(&xq, T * k)); for (auto& p : y) CK(cudaMalloc(&p, T * rows * 4));
        CK(cudaMemcpy(x, hx.data(), T * k * 4, cudaMemcpyHostToDevice));
        auto two = [&](int i) { wm_quantize_x_q8(x, xq, xd, T * k, st); if (sw) { if (T == 1) wm_q8_planes_swiglu(G[i], W[i], xq, xd, y[0], rows, k, st); else wm_q8_planes_swiglu_t(G[i], W[i], xq, xd, y[0], rows, k, T, st); } else if (T == 1) wm_q8_planes_matvec(W[i], xq, xd, y[0], rows, k, st); else wm_q8_planes_matvec_t(W[i], xq, xd, y[0], rows, k, T, st); };
        auto one = [&](int i) { const int r = wm_q8_planes_matvec_x(W[i], sw ? G[i] : nullptr, x, y[1], rows, k, T, st); if (r) { printf("rc %d\n", r); exit(1); } };
        auto graph = [&](auto f) { cudaGraph_t gr; cudaGraphExec_t ex; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed)); for (int i = 0; i < 60; ++i) f(i % N); CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); return ex; };
        auto ga = graph(two), gb = graph(one); double best[2] = {1e9, 1e9};
        for (int r = 0; r < 9; ++r) for (int v = 0; v < 2; ++v) { const auto t0 = std::chrono::steady_clock::now(); CK(cudaGraphLaunch(v ? gb : ga, st)); CK(cudaStreamSynchronize(st)); best[v] = std::min(best[v], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 60); }
        std::vector<float> h0(T * rows), h1(T * rows); CK(cudaMemcpy(h0.data(), y[0], T * rows * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h1.data(), y[1], T * rows * 4, cudaMemcpyDeviceToHost));
        printf("%s T%d %5dx%-5d two %6.2f us  fused %6.2f us  %+.2f  %s\n", sw ? "swiglu" : "matvec", T, rows, k, best[0], best[1], best[1] - best[0], memcmp(h0.data(), h1.data(), T * rows * 4) ? "DIFF" : "bitwise");
        for (auto p : W) cudaFree(p); for (auto p : G) cudaFree(p); cudaFree(x); cudaFree(xd); cudaFree(xq); cudaFree(y[0]); cudaFree(y[1]);
    }
}
