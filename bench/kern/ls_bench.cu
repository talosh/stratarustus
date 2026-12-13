// T026: shared-memory reads of the dense tensor-core GEMM (mmq_tc_k). Both 32-byte K halves of a tile side by side, so that a
// thread reads them with one 128-bit load instead of two of 64 bits: V & 1 = scales dx, V & 2 = activations. The float
// operations and their order are unchanged (bitwise). Probes (wrong results, cost only): P = 1 dx are constants (all multiplies kept), P = 2 dx read
// but integer accumulation instead of i2f / multiply / add.
// build: nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/ls_bench bench/kern/ls_bench.cu
#define main tc_bench_main
#include "tc_bench.cu"
#undef main
template <int V, int P>
__global__ void __launch_bounds__(256, 2) mmq_ls_k(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                  float* __restrict__ y, int rows, int k, int t) {
#if WM_TC_BODY
    constexpr bool DW = V & 1, XW = V & 2;
    __shared__ __align__(16) int xs[2][64][8];     // XW: [token][q][b] int2 in the same bytes
    __shared__ __align__(16) float xds[2][64];     // DW: [token pair][b][2] in the same bytes
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, q = lane & 3;
    const int t0 = blockIdx.x * 64, r0 = blockIdx.y * 128, nb = k / 32;
    const int row[2] = {r0 + 16 * wid + g, r0 + 16 * wid + g + 8};
    const bool ok[2] = {row[0] < rows, row[1] < rows};
    float acc[2][TNT][2];
    int iac[2][TNT][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int j = 0; j < TNT; ++j) acc[a][j][0] = acc[a][j][1] = 0.f, iac[a][j][0] = iac[a][j][1] = 0;
    int2 pw[2][2];
    float pwd[2][2];
    int4 px;
    float pxd = 0.f;
    const int lr = tid >> 2, lc = tid & 3;
    auto fetch = [&](int kk) {
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                pw[a][b] = ok[a] ? __ldg((const int2*) (w + (size_t) row[a] * k + kk + 32 * b) + q) : make_int2(0, 0);
                pwd[a][b] = ok[a] ? __half2float(((const __half*) (w + (size_t) rows * k))[(size_t) row[a] * nb + kk / 32 + b]) : 0.f;
            }
        px = t0 + lr < t ? __ldg((const int4*) (xq + (size_t) (t0 + lr) * k + kk) + lc) : make_int4(0, 0, 0, 0);
        if (tid < 128) pxd = t0 + (tid >> 1) < t ? xd[(size_t) (t0 + (tid >> 1)) * nb + kk / 32 + (tid & 1)] : 0.f;
    };
    int2* const xw = (int2*) xs;
    float* const dw = (float*) xds;
    fetch(0);
    for (int k0 = 0; k0 < k; k0 += 64) {
        if (XW) {
            const int b = lc >> 1, h = 2 * (lc & 1);
            xw[8 * lr + 2 * h + b] = make_int2(px.x, px.y);
            xw[8 * lr + 2 * (h + 1) + b] = make_int2(px.z, px.w);
        } else *(int4*) &xs[lc >> 1][lr][4 * (lc & 1)] = px;
        if (tid < 128) {
            const int tok = tid >> 1, b = tid & 1;
            if (DW) dw[4 * (tok >> 1) + 2 * b + (tok & 1)] = pxd;
            else xds[b][tok] = pxd;
        }
        int2 cw[2][2];
        float cwd[2][2];
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) cw[a][b] = pw[a][b], cwd[a][b] = pwd[a][b];
        __syncthreads();
        if (k0 + 64 < k) fetch(k0 + 64);
        auto step = [&](int b, int j, int2 xv, float2 dx) {
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                int c[2] = {0, 0};
                mma8(c, (uint32_t) cw[a][b].x, (uint32_t) xv.x);
                mma8(c, (uint32_t) cw[a][b].y, (uint32_t) xv.y);
                if (P == 2) {
                    iac[a][j][0] += c[0] ^ __float_as_int(dx.x);
                    iac[a][j][1] += c[1] ^ __float_as_int(dx.y);
                } else {
                    acc[a][j][0] += cwd[a][b] * dx.x * i2f(c[0]);
                    acc[a][j][1] += cwd[a][b] * dx.y * i2f(c[1]);
                }
            }
        };
        if (V) {
            // token tile outside, K halves inside: every accumulator still sees b = 0 before b = 1
#pragma unroll
            for (int j = 0; j < TNT; ++j) {
                int4 x2;
                float4 d2;
                if (XW) x2 = *(const int4*) &xw[8 * (8 * j + g) + 2 * q];
                else {
                    const int2 u0 = *(const int2*) &xs[0][8 * j + g][2 * q], u1 = *(const int2*) &xs[1][8 * j + g][2 * q];
                    x2 = make_int4(u0.x, u0.y, u1.x, u1.y);
                }
                if (DW) d2 = *(const float4*) &dw[4 * (4 * j + q)];
                else {
                    const float2 u0 = *(const float2*) &xds[0][8 * j + 2 * q], u1 = *(const float2*) &xds[1][8 * j + 2 * q];
                    d2 = make_float4(u0.x, u0.y, u1.x, u1.y);
                }
                step(0, j, make_int2(x2.x, x2.y), make_float2(d2.x, d2.y));
                step(1, j, make_int2(x2.z, x2.w), make_float2(d2.z, d2.w));
            }
        } else {
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int j = 0; j < TNT; ++j)
                    step(b, j, *(const int2*) &xs[b][8 * j + g][2 * q], P == 1 ? make_float2(1e-3f * (1 + 2 * j + 16 * b), 1e-3f * (2 + 2 * j + 16 * b)) : *(const float2*) &xds[b][8 * j + 2 * q]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < TNT; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int tt = t0 + 8 * j + 2 * q + i;
            if (tt >= t) continue;
#pragma unroll
            for (int a = 0; a < 2; ++a)
                if (ok[a]) y[(size_t) tt * rows + row[a]] = P == 2 ? (float) iac[a][j][i] : acc[a][j][i];
        }
#endif
}
int main() {
    std::mt19937 g(1);
    struct S { const char* n; int rows, k; } sh[] = {{"proj 4608x2048", 4608, 2048}, {"qkv 8704x2048", 8704, 2048}, {"out 2048x4096", 2048, 4096}, {"gr down 256x8192", 256, 8192}, {"gr up 8192x256", 8192, 256}};
    for (int t : {1000, 1024}) for (auto& s : sh) {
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
#define R(V, P, n) run(n, [&] { mmq_ls_k<V, P><<<gr, 256>>>(dw, dx, dd, y1, s.rows, s.k, t); }, P != 0)
        R(0, 0, "copy of base"); R(1, 0, "dx 128-bit"); R(2, 0, "x 128-bit"); R(3, 0, "both 128-bit"); R(0, 1, "P1 no dx reads"); R(0, 2, "P2 integer sums");
        cudaFree(dw); cudaFree(dx); cudaFree(dd); cudaFree(y0); cudaFree(y1);
    }
}
