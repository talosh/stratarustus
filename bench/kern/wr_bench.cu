// T027: shared-memory bytes per MMA of the dense tensor-core GEMM. A warp owns 8 NA weight rows x 8 NJ tokens; the CTA tile is
// RT rows x 64 tokens. NA = 4 uses each x / dx read for four MMA groups (mmq_tc_k: two). Float operations per output and
// their order are unchanged (bitwise).
// build: nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/wr_bench bench/kern/wr_bench.cu
#define main tc_bench_main
#include "tc_bench.cu"
#undef main
int main() {
    std::mt19937 g(1);
    struct S { const char* n; int rows, k; } sh[] = {{"proj 4608x2048", 4608, 2048}, {"qkv 8704x2048", 8704, 2048}, {"out 2048x4096", 2048, 4096}, {"2304x2048", 2304, 2048}};
    for (int t : {16, 64, 100, 128, 192, 256, 384, 512, 768, 1024}) for (auto& s : sh) {
        const int nb = s.k / 32;
        const size_t wb = (size_t) s.rows * s.k + (size_t) s.rows * nb * 2, ny = (size_t) t * s.rows;
        std::vector<uint8_t> w(wb);
        for (size_t i = 0; i < (size_t) s.rows * s.k; ++i) w[i] = (uint8_t) (int8_t) ((int) (g() % 255) - 127);
        for (size_t i = 0; i < (size_t) s.rows * nb; ++i) ((uint16_t*) (w.data() + (size_t) s.rows * s.k))[i] = 0x1000 + g() % 0x0800;
        std::vector<int8_t> x((size_t) t * s.k); for (auto& v : x) v = (int) (g() % 255) - 127;
        std::vector<float> xd((size_t) t * nb); for (auto& v : xd) v = (g() % 1000 + 1) * 1e-5f;
        uint8_t* dw; int8_t* dx; float *dd, *y0, *y1;
        CK(cudaMalloc(&dw, wb)); CK(cudaMalloc(&dx, x.size())); CK(cudaMalloc(&dd, xd.size() * 4)); CK(cudaMalloc(&y0, ny * 4)); CK(cudaMalloc(&y1, ny * 4));
        CK(cudaMemcpy(dw, w.data(), wb, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, x.data(), x.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dd, xd.data(), xd.size() * 4, cudaMemcpyHostToDevice));
        const dim3 gr((t + 63) / 64, (s.rows + 127) / 128);
        auto base = [&] { mmq_tc_k<false><<<gr, 256>>>(dw, nullptr, dx, dd, y0, s.rows, s.k, t); };
        std::vector<float> h0(ny), h1(ny);
        auto run = [&](const char* n, auto f, bool probe) {
            // the clock moves: base, variant, base in one go; the ratio uses the mean of the two bases
            const double a = med(base, 11), b = med(f, 11), c = med(base, 11);
            CK(cudaGetLastError());
            CK(cudaMemcpy(h0.data(), y0, ny * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h1.data(), y1, ny * 4, cudaMemcpyDeviceToHost));
            printf("T %4d %-17s %-22s base %7.3f / %7.3f  this %7.3f ms  x%.3f  %s\n", t, s.n, n, a, c, b, (a + c) / 2 / b, probe ? "probe" : memcmp(h0.data(), h1.data(), ny * 4) ? "DIFF" : "bitwise");
        };
#define R(NA, NJ, RT, CT) run(#NA "," #NJ "," #RT " x" #CT, [&] { mmq_wr_k<NA, NJ, RT, CT><<<dim3((t + 63) / 64, (s.rows + RT - 1) / RT), (wr_th<NA, NJ, RT>)>>>(dw, dx, dd, y1, s.rows, s.k, t); }, false)
        R(4, 8, 256, 1); R(4, 8, 128, 2);
        cudaFree(dw); cudaFree(dx); cudaFree(dd); cudaFree(y0); cudaFree(y1);
    }
}
