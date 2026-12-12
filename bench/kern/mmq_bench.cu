// Q6F-B1: dense prefill GEMM (mmq_q8p_k) study. Times the production kernel on random Q8 operands at the prefill
// shapes, and ablated / candidate copies (mmq_cand below) to find what bounds it. Candidates that keep the per-output
// float sequence are checked bitwise against production.
// build: nvcc -O3 -std=c++17 -arch=sm_61 -Xcompiler -mno-avx -o target/q6f/mmq_bench bench/kern/mmq_bench.cu
// usage: mmq_bench [t=1024]
#include "../../crates/wm-cuda/kernels/prefill.cu"
#include "mmq_r.cuh"
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <functional>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

// ABL bits: 1 no scale epilogue (acc += int bits), 2 no inner shared loads (operands from the first k-step),
// 4 no global fetch after the first tile, 8 hardware I2F, 16 no DP4A (int adds instead)
template <bool SWIGLU, int ABL, int MBT = 64, int MINB = 1>
__global__ void __launch_bounds__(256, MINB) mmq_cand(const uint8_t* __restrict__ w, const uint8_t* __restrict__ u, const int8_t* __restrict__ xq,
                                                   const float* __restrict__ xd, float* __restrict__ y, int rows, int k, int t) {
    constexpr int SP = KS / 4 + 4;
    constexpr int RI = MBT / 16;
    __shared__ __align__(16) int ws[MBT][SP];
    __shared__ __align__(16) int us[SWIGLU ? MBT : 1][SP];
    __shared__ __align__(16) int xs[NBT][SP];
    __shared__ float wds[MBT][2], uds[SWIGLU ? MBT : 1][2], xds[NBT][2];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = ((ABL & 32) ? blockIdx.y : blockIdx.x) * MBT, t0 = ((ABL & 32) ? blockIdx.x : blockIdx.y) * NBT;  // 32: token tiles fastest
    const int nb = k / 32;
    const __half* wd = (const __half*) (w + (size_t) rows * k);
    const __half* ud = SWIGLU ? (const __half*) (u + (size_t) rows * k) : nullptr;
    float acc[RI][4] = {}, accu[SWIGLU ? RI : 1][4] = {};
    const int lr = tid >> 2, lc = tid & 3;
    int4 pv[MBT / 64], pu[MBT / 64], px;
    float pwd[MBT / 64], pud[MBT / 64], pxd = 0.f;
    auto fetch = [&](int kk) {
        px = make_int4(0, 0, 0, 0);
#pragma unroll
        for (int h = 0; h < MBT / 64; ++h) {
            const int rr = lr + 64 * h;
            pv[h] = pu[h] = make_int4(0, 0, 0, 0);
            if (r0 + rr < rows) {
                pv[h] = __ldg((const int4*) (w + (size_t) (r0 + rr) * k + kk) + lc);
                if constexpr (SWIGLU) pu[h] = __ldg((const int4*) (u + (size_t) (r0 + rr) * k + kk) + lc);
            }
        }
        if (t0 + lr < t) px = __ldg((const int4*) (xq + (size_t) (t0 + lr) * k + kk) + lc);
        if (tid < 128) {
#pragma unroll
            for (int h = 0; h < MBT / 64; ++h) {
                const int r = (tid >> 1) + 64 * h, b = tid & 1, blk = kk / 32 + b;
                pwd[h] = r0 + r < rows ? __half2float(wd[(size_t) (r0 + r) * nb + blk]) : 0.f;
                if constexpr (SWIGLU) pud[h] = r0 + r < rows ? __half2float(ud[(size_t) (r0 + r) * nb + blk]) : 0.f;
            }
        } else {
            const int ii = tid - 128, r = ii >> 1, b = ii & 1;
            pxd = t0 + r < t ? xd[(size_t) (t0 + r) * nb + kk / 32 + b] : 0.f;
        }
    };
    fetch(0);
    int4 hold_x[4], hold_w[RI];
    for (int k0 = 0; k0 < k; k0 += KS) {
        if (!(ABL & 4) || k0 == 0) {
#pragma unroll
            for (int h = 0; h < MBT / 64; ++h) {
                *(int4*) &ws[lr + 64 * h][4 * lc] = pv[h];
                if constexpr (SWIGLU) *(int4*) &us[lr + 64 * h][4 * lc] = pu[h];
            }
            *(int4*) &xs[lr][4 * lc] = px;
            if (tid < 128) {
#pragma unroll
                for (int h = 0; h < MBT / 64; ++h) {
                    wds[(tid >> 1) + 64 * h][tid & 1] = pwd[h];
                    if constexpr (SWIGLU) uds[(tid >> 1) + 64 * h][tid & 1] = pud[h];
                }
            } else {
                xds[(tid - 128) >> 1][tid & 1] = pxd;
            }
        }
        __syncthreads();
        if (!(ABL & 4) && k0 + KS < k) fetch(k0 + KS);
        if ((ABL & 2) && k0 == 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) hold_x[j] = *(const int4*) &xs[tx + 16 * j][0];
#pragma unroll
            for (int i = 0; i < RI; ++i) hold_w[i] = *(const int4*) &ws[ty + 16 * i][0];
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int sw[RI][4] = {}, su[SWIGLU ? RI : 1][4] = {};
#pragma unroll
            for (int q = 0; q < 8; q += 4) {
                int4 xv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) xv[j] = (ABL & 2) ? hold_x[j] : *(const int4*) &xs[tx + 16 * j][8 * b + q];
#pragma unroll
                for (int i = 0; i < RI; ++i) {
                    const int4 wv = (ABL & 2) ? hold_w[i] : *(const int4*) &ws[ty + 16 * i][8 * b + q];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if constexpr (ABL & 16)
                            sw[i][j] += (wv.w ^ xv[j].w) + (wv.z ^ xv[j].z) + (wv.y ^ xv[j].y) + (wv.x ^ xv[j].x);
                        else
                            sw[i][j] = __dp4a(wv.w, xv[j].w, __dp4a(wv.z, xv[j].z, __dp4a(wv.y, xv[j].y, __dp4a(wv.x, xv[j].x, sw[i][j]))));
                    }
                    if constexpr (SWIGLU) {
                        const int4 uv = (ABL & 2) ? hold_w[i] : *(const int4*) &us[ty + 16 * i][8 * b + q];
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            su[i][j] = __dp4a(uv.w, xv[j].w, __dp4a(uv.z, xv[j].z, __dp4a(uv.y, xv[j].y, __dp4a(uv.x, xv[j].x, su[i][j]))));
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < RI; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if constexpr (ABL & 1) {
                        acc[i][j] += __int_as_float(sw[i][j]);
                        if constexpr (SWIGLU) accu[i][j] += __int_as_float(su[i][j]);
                    } else {
                        const float dx = xds[tx + 16 * j][b];
                        const float fs = (ABL & 8) ? (float) sw[i][j] : i2f(sw[i][j]);
                        acc[i][j] += wds[ty + 16 * i][b] * dx * fs;
                        if constexpr (SWIGLU) accu[i][j] += uds[ty + 16 * i][b] * dx * ((ABL & 8) ? (float) su[i][j] : i2f(su[i][j]));
                    }
                }
        }
        if (!(ABL & 4)) __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RI; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = r0 + ty + 16 * i, tt = t0 + tx + 16 * j;
            if (r < rows && tt < t) {
                if constexpr (SWIGLU) y[(size_t) tt * rows + r] = silu(acc[i][j]) * accu[i][j];
                else y[(size_t) tt * rows + r] = acc[i][j];
            }
        }
}


// Q6F-B2 candidate: KSB Q8 blocks per stage; DB: double-buffered shared tiles (one barrier per stage). Same per-output
// float sequence as production (blocks in ascending order, same expression), so bitwise.
template <int KSB, bool DB, int MINB = 2>
__global__ void __launch_bounds__(256, MINB) mmq_v2(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq,
                                                 const float* __restrict__ xd, float* __restrict__ y, int rows, int k, int t) {
    constexpr int KW = KSB * 8;           // int words per row per stage
    constexpr int SP = KW + 4;            // padded row (16-byte aligned)
    constexpr int NS = DB ? 2 : 1;
    constexpr int NV = KSB / 2;           // int4 per thread per operand per stage
    __shared__ __align__(16) int ws[NS][64][SP];
    __shared__ __align__(16) int xs[NS][64][SP];
    __shared__ float wds[NS][64][KSB], xds[NS][64][KSB];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    const int nb = k / 32;
    const __half* wd = (const __half*) (w + (size_t) rows * k);
    float acc[4][4] = {};
    const int lr = tid >> 2, lc = tid & 3;
    int4 pv[NV], px[NV];
    float pwd[KSB / 4 > 0 ? KSB / 4 : 1], pxd[KSB / 4 > 0 ? KSB / 4 : 1];
    // scales: 64 rows x KSB blocks of w and of x = 128 * KSB values; thread i < 128 * KSB / 2 ... spread over 256
    auto fetch = [&](int kk) {
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            pv[v] = r0 + lr < rows ? __ldg((const int4*) (w + (size_t) (r0 + lr) * k + kk) + lc + 4 * v) : make_int4(0, 0, 0, 0);
            px[v] = t0 + lr < t ? __ldg((const int4*) (xq + (size_t) (t0 + lr) * k + kk) + lc + 4 * v) : make_int4(0, 0, 0, 0);
        }
        if constexpr (KSB >= 4) {
#pragma unroll
            for (int h = 0; h < KSB / 4; ++h) {
                const int idx = tid + 256 * h, r = idx / KSB, b = idx % KSB;
                pwd[h] = r0 + r < rows ? __half2float(wd[(size_t) (r0 + r) * nb + kk / 32 + b]) : 0.f;
                pxd[h] = t0 + r < t ? xd[(size_t) (t0 + r) * nb + kk / 32 + b] : 0.f;
            }
        } else {
            const int idx = tid & 127, r = idx / KSB, b = idx % KSB;
            if (tid < 128) pwd[0] = r0 + r < rows ? __half2float(wd[(size_t) (r0 + r) * nb + kk / 32 + b]) : 0.f;
            else pxd[0] = t0 + r < t ? xd[(size_t) (t0 + r) * nb + kk / 32 + b] : 0.f;
        }
    };
    auto store = [&](int st) {
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            *(int4*) &ws[st][lr][4 * (lc + 4 * v)] = pv[v];
            *(int4*) &xs[st][lr][4 * (lc + 4 * v)] = px[v];
        }
        if constexpr (KSB >= 4) {
#pragma unroll
            for (int h = 0; h < KSB / 4; ++h) {
                const int idx = tid + 256 * h, r = idx / KSB, b = idx % KSB;
                wds[st][r][b] = pwd[h];
                xds[st][r][b] = pxd[h];
            }
        } else {
            const int idx = tid & 127, r = idx / KSB, b = idx % KSB;
            if (tid < 128) wds[st][r][b] = pwd[0];
            else xds[st][r][b] = pxd[0];
        }
    };
    auto compute = [&](int st) {
#pragma unroll
        for (int b = 0; b < KSB; ++b) {
            int sw[4][4] = {};
#pragma unroll
            for (int q = 0; q < 8; q += 4) {
                int4 xv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) xv[j] = *(const int4*) &xs[st][tx + 16 * j][8 * b + q];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int4 wv = *(const int4*) &ws[st][ty + 16 * i][8 * b + q];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        sw[i][j] = __dp4a(wv.w, xv[j].w, __dp4a(wv.z, xv[j].z, __dp4a(wv.y, xv[j].y, __dp4a(wv.x, xv[j].x, sw[i][j]))));
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += wds[st][ty + 16 * i][b] * xds[st][tx + 16 * j][b] * i2f(sw[i][j]);
        }
    };
    constexpr int KST = KSB * 32;
    fetch(0);
    store(0);
    __syncthreads();
    int st = 0;
    for (int k0 = 0; k0 < k; k0 += KST) {
        const bool more = k0 + KST < k;
        if (more) fetch(k0 + KST);
        if constexpr (DB) {
            compute(st);
            if (more) store(st ^ 1);
            __syncthreads();
            st ^= 1;
        } else {
            compute(0);
            __syncthreads();
            if (more) store(0);
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = r0 + ty + 16 * i, tt = t0 + tx + 16 * j;
            if (r < rows && tt < t) y[(size_t) tt * rows + r] = acc[i][j];
        }
}


// Q6F-B3 candidate: x2 activations (two int8 planes, E107 fixed: plane-2 scale = plane-1 scale / 256) in the dense
// GEMM: per block dot = 256 dot(w, q1) + dot(w, q2) in integers, acc += dw * (d1 / 256) * float(dot). Quality mode
// (category 3), not bitwise to int8.
template <int MINB>
__global__ void __launch_bounds__(256, MINB) mmq_x2(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2,
                                                 const float* __restrict__ xd2, float* __restrict__ y, int rows, int k, int t) {
    constexpr int SP = KS / 4 + 4;
    __shared__ __align__(16) int ws[64][SP];
    __shared__ __align__(16) int xs1[64][SP];
    __shared__ __align__(16) int xs2[64][SP];
    __shared__ float wds[64][2], xds[64][2];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    const int nb = k / 32;
    const __half* wd = (const __half*) (w + (size_t) rows * k);
    float acc[4][4] = {};
    const int lr = tid >> 2, lc = tid & 3;
    int4 pv, px1, px2;
    float pwd = 0.f, pxd = 0.f;
    auto fetch = [&](int kk) {
        pv = r0 + lr < rows ? __ldg((const int4*) (w + (size_t) (r0 + lr) * k + kk) + lc) : make_int4(0, 0, 0, 0);
        px1 = px2 = make_int4(0, 0, 0, 0);
        if (t0 + lr < t) {
            px1 = __ldg((const int4*) (xq1 + (size_t) (t0 + lr) * k + kk) + lc);
            px2 = __ldg((const int4*) (xq2 + (size_t) (t0 + lr) * k + kk) + lc);
        }
        if (tid < 128) {
            const int r = tid >> 1, b = tid & 1;
            pwd = r0 + r < rows ? __half2float(wd[(size_t) (r0 + r) * nb + kk / 32 + b]) : 0.f;
        } else {
            const int r = (tid - 128) >> 1, b = tid & 1;
            pxd = t0 + r < t ? xd2[(size_t) (t0 + r) * nb + kk / 32 + b] : 0.f;
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < k; k0 += KS) {
        *(int4*) &ws[lr][4 * lc] = pv;
        *(int4*) &xs1[lr][4 * lc] = px1;
        *(int4*) &xs2[lr][4 * lc] = px2;
        if (tid < 128) wds[tid >> 1][tid & 1] = pwd;
        else xds[(tid - 128) >> 1][tid & 1] = pxd;
        __syncthreads();
        if (k0 + KS < k) fetch(k0 + KS);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int s1[4][4] = {}, s2[4][4] = {};
#pragma unroll
            for (int q = 0; q < 8; q += 4) {
                int4 xa[4], xb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xa[j] = *(const int4*) &xs1[tx + 16 * j][8 * b + q];
                    xb[j] = *(const int4*) &xs2[tx + 16 * j][8 * b + q];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int4 wv = *(const int4*) &ws[ty + 16 * i][8 * b + q];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        s1[i][j] = __dp4a(wv.w, xa[j].w, __dp4a(wv.z, xa[j].z, __dp4a(wv.y, xa[j].y, __dp4a(wv.x, xa[j].x, s1[i][j]))));
                        s2[i][j] = __dp4a(wv.w, xb[j].w, __dp4a(wv.z, xb[j].z, __dp4a(wv.y, xb[j].y, __dp4a(wv.x, xb[j].x, s2[i][j]))));
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += wds[ty + 16 * i][b] * xds[tx + 16 * j][b] * (float) (s1[i][j] * 256 + s2[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = r0 + ty + 16 * i, tt = t0 + tx + 16 * j;
            if (r < rows && tt < t) y[(size_t) tt * rows + r] = acc[i][j];
        }
}

struct Ops {
    int rows, k, t;
    uint8_t *w, *u;
    int8_t* xq;
    float *xd, *y;
};

static float time_ms(cudaEvent_t a, cudaEvent_t b, int reps, const std::function<void()>& f) {
    f();
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) f();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms / reps;
}

template <bool SW, int ABL, int MBT = 64, int MINB = (SW ? 2 : 1)>
static void cand(const Ops& o) {
    if (ABL & 32)
        mmq_cand<SW, ABL, MBT, MINB><<<dim3((o.t + NBT - 1) / NBT, (o.rows + MBT - 1) / MBT), 256>>>(o.w, o.u, o.xq, o.xd, o.y, o.rows, o.k, o.t);
    else
        mmq_cand<SW, ABL, MBT, MINB><<<dim3((o.rows + MBT - 1) / MBT, (o.t + NBT - 1) / NBT), 256>>>(o.w, o.u, o.xq, o.xd, o.y, o.rows, o.k, o.t);
}

int main(int argc, char** argv) {
    const int t = argc > 1 ? atoi(argv[1]) : 1024;
    // per-card dense shapes of the prefill (rows, k): GDN in-proj, out-proj, attention, shared expert
    const int shapes[][2] = {{4096, 2048}, {2048, 2048}, {1024, 2048}, {2048, 1024}, {512, 2048}, {2048, 4096}};
    std::mt19937 rng(7);
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    float* yr;
    CK(cudaMalloc(&yr, (size_t) t * 8192 * 4));
    for (auto& s : shapes) {
        Ops o{s[0], s[1], t};
        const int nb = o.k / 32;
        std::vector<uint8_t> hw((size_t) o.rows * o.k + (size_t) o.rows * nb * 2);
        for (size_t i = 0; i < (size_t) o.rows * o.k; ++i) hw[i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        __half* hd = (__half*) (hw.data() + (size_t) o.rows * o.k);
        for (int i = 0; i < o.rows * nb; ++i) hd[i] = __float2half(1e-3f * (1 + rng() % 100));
        std::vector<int8_t> hx((size_t) t * o.k);
        for (auto& v : hx) v = (int8_t) ((int) (rng() % 255) - 127);
        std::vector<float> hxd((size_t) t * nb);
        for (auto& v : hxd) v = 1e-2f * (1 + rng() % 100);
        CK(cudaMalloc(&o.w, hw.size()));
        CK(cudaMalloc(&o.u, hw.size()));
        CK(cudaMalloc(&o.xq, hx.size()));
        CK(cudaMalloc(&o.xd, hxd.size() * 4));
        CK(cudaMalloc(&o.y, (size_t) t * o.rows * 4));
        CK(cudaMemcpy(o.w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(o.u, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(o.xq, hx.data(), hx.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(o.xd, hxd.data(), hxd.size() * 4, cudaMemcpyHostToDevice));
        const double gop = 2.0 * o.rows * o.k * t / 1e9;
        auto prod = [&] { wm_mmq_q8p(o.w, o.xq, o.xd, o.y, o.rows, o.k, o.t, 0); };
        auto prod_sw = [&] { wm_mmq_q8p_swiglu(o.w, o.u, o.xq, o.xd, o.y, o.rows, o.k, o.t, 0); };
        const int reps = 20;
        float mp = time_ms(a, b, reps, prod);
        CK(cudaMemcpy(yr, o.y, (size_t) t * o.rows * 4, cudaMemcpyDeviceToDevice));
        auto same = [&](const char* n) {
            std::vector<float> p((size_t) t * o.rows), q((size_t) t * o.rows);
            CK(cudaMemcpy(p.data(), yr, p.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(q.data(), o.y, q.size() * 4, cudaMemcpyDeviceToHost));
            return memcmp(p.data(), q.data(), p.size() * 4) == 0 ? "bitwise" : "DIFF";
        };
        printf("rows %5d k %5d t %5d: production %.3f ms = %.2f TOPS\n", o.rows, o.k, t, mp, gop / mp);
#define RUN(name, SW, ABL, ...)                                                        \
        {                                                                              \
            float m = time_ms(a, b, reps, [&] { cand<SW, ABL, ##__VA_ARGS__>(o); });   \
            printf("   %-28s %.3f ms (%.2f x)  %s\n", name, m, m / mp, SW ? "" : same(name)); \
        }
        RUN("copy (ABL 0)", false, 0)
#define V2(name, KSB, DB, MINB)                                                                                   \
        if (o.k % (KSB * 32) == 0) {                                                                              \
            float m = time_ms(a, b, reps, [&] { mmq_v2<KSB, DB, MINB><<<dim3((o.rows + 63) / 64, (o.t + 63) / 64), 256>>>(o.w, o.xq, o.xd, o.y, o.rows, o.k, o.t); }); \
            printf("   %-28s %.3f ms (%.2f x)  %s\n", name, m, m / mp, same(name));                          \
        }
        V2("v2 KSB2 single", 2, false, 2)
        V2("v2 KSB2 DB", 2, true, 2)
        V2("v2 KSB4 single", 4, false, 2)
        V2("v2 KSB4 DB", 4, true, 2)
        V2("v2 KSB4 DB 1CTA", 4, true, 1)
        V2("v2 KSB2 DB 3CTA", 2, true, 3)
        {
            // x2: plane 2 = the same random bytes (timing only), scales d1 / 256
            float m1 = time_ms(a, b, reps, [&] { mmq_x2<1><<<dim3((o.rows + 63) / 64, (o.t + 63) / 64), 256>>>(o.w, o.xq, o.xq, o.xd, o.y, o.rows, o.k, o.t); });
            float m2 = time_ms(a, b, reps, [&] { mmq_x2<2><<<dim3((o.rows + 63) / 64, (o.t + 63) / 64), 256>>>(o.w, o.xq, o.xq, o.xd, o.y, o.rows, o.k, o.t); });
            printf("   %-28s %.3f ms (%.2f x)\n   %-28s %.3f ms (%.2f x)\n", "x2 planes, 1 CTA/SM min", m1, m1 / mp, "x2 planes, 2 CTA/SM", m2, m2 / mp);
        }
        RUN("no scale epilogue (1)", false, 1)
        RUN("no inner LDS (2)", false, 2)
        RUN("no global fetch (4)", false, 4)
        RUN("hardware I2F (8)", false, 8)
        RUN("no DP4A (16)", false, 16)
        RUN("no LDS + no fetch (6)", false, 6)
        RUN("no LDS/fetch/scale (7)", false, 7)
        RUN("copy, 2 CTA/SM", false, 0, 64, 2)
        RUN("HW I2F, 2 CTA/SM", false, 8, 64, 2)
        RUN("Q6R-5 swap grid (tok fastest)", false, 32)
        RUN("Q6R-5 swap grid, 2 CTA/SM", false, 32, 64, 2)
        {
            float m3 = time_ms(a, b, reps, [&] { mmq_r8<2, false, true><<<dim3((o.t + NBT - 1) / NBT, (o.rows + 127) / 128), 256>>>(o.w, nullptr, o.xq, o.xd, o.y, o.rows, o.k, o.t); });
            printf("   %-28s %.3f ms (%.2f x)  %s\n", "Q6R-5 R8 + swap grid", m3, m3 / mp, same("r8s"));
        }
        {
            float m2 = time_ms(a, b, reps, [&] { mmq_r8<2><<<dim3((o.rows + 127) / 128, (o.t + NBT - 1) / NBT), 256>>>(o.w, nullptr, o.xq, o.xd, o.y, o.rows, o.k, o.t); });
            printf("   %-28s %.3f ms (%.2f x)  %s\n", "Q6R-5 R8 x-held, 2 CTA/SM", m2, m2 / mp, same("r8"));
            float m1 = time_ms(a, b, reps, [&] { mmq_r8<1><<<dim3((o.rows + 127) / 128, (o.t + NBT - 1) / NBT), 256>>>(o.w, nullptr, o.xq, o.xd, o.y, o.rows, o.k, o.t); });
            printf("   %-28s %.3f ms (%.2f x)  %s\n", "Q6R-5 R8 x-held, 1 CTA/SM", m1, m1 / mp, same("r8"));
        }
        if (o.k == 2048 && o.rows <= 1024) {
            float ms = time_ms(a, b, reps, prod_sw);
            printf("   swiglu production %.3f ms = %.2f TOPS\n", ms, 2 * gop / ms);
            {
                std::vector<float> ref((size_t) t * o.rows), got((size_t) t * o.rows);
                CK(cudaMemcpy(ref.data(), o.y, ref.size() * 4, cudaMemcpyDeviceToHost));
                float m2 = time_ms(a, b, reps, [&] { mmq_r8<2, true><<<dim3((o.rows + 63) / 64, (o.t + NBT - 1) / NBT), 256>>>(o.w, o.u, o.xq, o.xd, o.y, o.rows, o.k, o.t); });
                CK(cudaMemcpy(got.data(), o.y, got.size() * 4, cudaMemcpyDeviceToHost));
                printf("   %-28s %.3f ms (%.2f x sw)  %s\n", "Q6R-5 R8 swiglu, 2 CTA/SM", m2, m2 / ms,
                       memcmp(ref.data(), got.data(), ref.size() * 4) == 0 ? "bitwise" : "DIFF");
                float m3 = time_ms(a, b, reps, [&] { mmq_r8<2, true, true><<<dim3((o.t + NBT - 1) / NBT, (o.rows + 63) / 64), 256>>>(o.w, o.u, o.xq, o.xd, o.y, o.rows, o.k, o.t); });
                CK(cudaMemcpy(got.data(), o.y, got.size() * 4, cudaMemcpyDeviceToHost));
                printf("   %-28s %.3f ms (%.2f x sw)  %s\n", "Q6R-5 R8 swiglu + swap grid", m3, m3 / ms,
                       memcmp(ref.data(), got.data(), ref.size() * 4) == 0 ? "bitwise" : "DIFF");
            }
            RUN("swiglu HW I2F", true, 8)
        }
        CK(cudaFree(o.w)); CK(cudaFree(o.u)); CK(cudaFree(o.xq)); CK(cudaFree(o.xd)); CK(cudaFree(o.y));
    }
    return 0;
}
