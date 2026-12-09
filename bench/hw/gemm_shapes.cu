// gemm_shapes.cu - Qwen4-35B-A3B dense prefill GEMM shapes on the P5000 (M0 follow-up, ROADMAP H5).
//
// Compares, per (K -> N) weight shape and token count T:
//   f16op : cublasGemmEx, FP16 A and B, FP32 C, FP32 compute (the call upstream uses on Pascal; prefill/gemm.cu)
//   f32   : cublasSgemm on FP32 copies (upstream's opt-in STRATA_DENSE_F32 route, which covers other shapes only)
// Prints JSON lines: shape, T, ms and TFLOPS for each route.
//
// build: nvcc -O3 -arch=sm_61 -std=c++17 -o gemm_shapes gemm_shapes.cu -lcublas
// run:   ./gemm_shapes [device]
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CK(x) do { auto e_ = (x); if ((int)e_ != 0) { fprintf(stderr, "%s:%d %s -> %d\n", __FILE__, __LINE__, #x, (int)e_); exit(1); } } while (0)

struct Shape { const char* name; int K, N; };
// gguf [K, N] = in K, out N (blk.0 linear-attention layer, blk.3 full-attention layer, output head)
static const Shape kShapes[] = {
    {"attn_qkv 2048->8192", 2048, 8192},     {"attn_gate 2048->4096", 2048, 4096},
    {"ssm_out 4096->2048", 4096, 2048},      {"attn_q 2048->8192", 2048, 8192},
    {"attn_k/v 2048->512", 2048, 512},       {"attn_output 4096->2048", 4096, 2048},
    {"hc_down 8192->256", 8192, 256},        {"hc_up 256->8192", 256, 8192},
    {"shexp gate/up 2048->512", 2048, 512},  {"shexp down 512->2048", 512, 2048},
    {"output 2048->248320", 2048, 248320},
};

int main(int argc, char** argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(cudaSetDevice(dev));
    cublasHandle_t h; CK(cublasCreate(&h));
    const int Ts[] = {256, 512, 1024, 2048, 4096, 8192};
    size_t maxK = 8192, maxN = 248320, maxT = 8192;
    // weights up to 2048 x 248320 (output head): 1.0 GB f16, 2.0 GB f32 - fits beside activations on 16 GB
    half *Wh, *Xh; float *Wf, *Xf, *Y;
    CK(cudaMalloc(&Wh, maxK * 8192 * 2 > 2048 * maxN * 2 ? maxK * 8192 * 2 : 2048 * maxN * 2));
    CK(cudaMalloc(&Wf, maxK * 8192 * 4 > 2048 * maxN * 4 ? maxK * 8192 * 4 : 2048 * maxN * 4));
    CK(cudaMalloc(&Xh, maxK * maxT * 2)); CK(cudaMalloc(&Xf, maxK * maxT * 4));
    CK(cudaMalloc(&Y, (size_t)maxN * 4096 * 4));
    CK(cudaMemset(Wh, 0, 2048 * maxN * 2)); CK(cudaMemset(Wf, 0, 2048 * maxN * 4));
    CK(cudaMemset(Xh, 0, maxK * maxT * 2)); CK(cudaMemset(Xf, 0, maxK * maxT * 4));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const float one = 1.f, zero = 0.f;
    for (const Shape& s : kShapes) {
        for (int T : Ts) {
            if ((size_t)s.N * T > (size_t)maxN * 4096) continue;   // output head: Y buffer bound (T <= 4096)
            // Y[N, T] = W[N, K] * X[K, T]  (column-major: op(A) = W^T stored as [K, N])
            auto f16op = [&] { CK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, s.N, T, s.K, &one, Wh, CUDA_R_16F, s.K, Xh, CUDA_R_16F, s.K,
                                               &zero, Y, CUDA_R_32F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)); };
            auto f32 = [&] { CK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, s.N, T, s.K, &one, Wf, s.K, Xf, s.K, &zero, Y, s.N)); };
            double res[2];
            int i = 0;
            for (auto* f : {(void*)&f16op, (void*)&f32}) {
                auto run = [&] { if (i == 0) f16op(); else f32(); };
                run(); CK(cudaDeviceSynchronize());
                std::vector<float> t;
                for (int r = 0; r < 7; r++) { CK(cudaEventRecord(a)); run(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
                    float ms; CK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms); }
                std::sort(t.begin(), t.end()); res[i++] = t[t.size() / 2];
                (void)f;
            }
            double fl = 2.0 * s.K * s.N * T;
            printf("{\"shape\":\"%s\",\"K\":%d,\"N\":%d,\"T\":%d,\"f16op_ms\":%.3f,\"f16op_tflops\":%.2f,\"f32_ms\":%.3f,\"f32_tflops\":%.2f}\n",
                   s.name, s.K, s.N, T, res[0], fl / res[0] / 1e9, res[1], fl / res[1] / 1e9);
            fflush(stdout);
        }
    }
    return 0;
}
