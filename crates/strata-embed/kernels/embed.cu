// strata-embed kernels: BERT encoder forward over packed variable-length sequences.
// Rows of all sequences are concatenated ([T, H] row-major); seq_start / seq_len describe them.
// Built for sm_61 (P5000: DP4A, no tensor cores); also runs on sm_75.
//
// Activations feeding a GEMM are kept as int8 planes per 32-block (the engine's x2, E091 / E107):
//   s1 = amax / 127, q1 = rn(v / s1), r = v - q1 s1, q2 = clamp(rn(r * 256 / s1), +-127)
//   v ~= s1 (q1 + q2 / 256);  dot(v, w) = s1 / 256 * (256 dot(q1, w) + dot(q2, w))  (one int32 chain)
// planes = 1 drops q2 (plain int8, opt-in); the f32 GEMM is the exact path (opt-in reference).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BM 64
#define BN 64
#define BK 32

__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Quantise one 32-block held one value per lane. Writes q1[lane], q2[lane] (if planes == 2) and the scale.
__device__ __forceinline__ void quant_lane(float v, int8_t* q1, int8_t* q2, float* d, int planes, int lane) {
    const float s1 = warp_max(fabsf(v)) * (1.f / 127.f);
    const float i1 = s1 != 0.f ? 1.f / s1 : 0.f;
    const int u = __float2int_rn(v * i1);
    q1[lane] = (int8_t)u;
    if (planes == 2) {
        const float r = v - (float)u * s1;
        q2[lane] = (int8_t)max(-127, min(127, __float2int_rn(r * i1 * 256.f)));
    }
    if (lane == 0) *d = s1;
}

// Quantise 32 values held by one thread (attention: one head row of D = 32 per block).
__device__ __forceinline__ void quant_thread(const float* v, int8_t* q1, int8_t* q2, float* d, int planes) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) a = fmaxf(a, fabsf(v[i]));
    const float s1 = a * (1.f / 127.f), i1 = s1 != 0.f ? 1.f / s1 : 0.f;
    int w1[8], w2[8];
#pragma unroll
    for (int g = 0; g < 8; g++) {
        uint32_t p1 = 0, p2 = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float x = v[4 * g + j];
            const int u = __float2int_rn(x * i1);
            const int u2 = max(-127, min(127, __float2int_rn((x - (float)u * s1) * i1 * 256.f)));
            p1 |= (uint32_t)(uint8_t)(int8_t)u << (8 * j);
            p2 |= (uint32_t)(uint8_t)(int8_t)u2 << (8 * j);
        }
        w1[g] = (int)p1;
        w2[g] = (int)p2;
    }
    int4* o1 = reinterpret_cast<int4*>(q1);
    o1[0] = make_int4(w1[0], w1[1], w1[2], w1[3]);
    o1[1] = make_int4(w1[4], w1[5], w1[6], w1[7]);
    if (planes == 2) {
        int4* o2 = reinterpret_cast<int4*>(q2);
        o2[0] = make_int4(w2[0], w2[1], w2[2], w2[3]);
        o2[1] = make_int4(w2[4], w2[5], w2[6], w2[7]);
    }
    *d = s1;
}

// ---------------------------------------------------------------------------------------------
// DP4A GEMM over planes: Y[T,N] = X[T,K] . W[N,K]^T + bias (optional GELU), W Q8_0 (int8 qs + f16 scale
// per 32). 256 threads, 64x64 tile, 4x4 outputs per thread, next K block prefetched into registers.
// OUT = 0: f32 Y. OUT = 1: x2 planes of Y (N % 32 == 0), quantised from a shared-memory copy of the tile.
template <int P, int OUT, int WQ>
__global__ void __launch_bounds__(256) gemm_x2_k(const int8_t* __restrict__ X1, const int8_t* __restrict__ X2,
                                                 const float* __restrict__ Xd, const int8_t* __restrict__ Wq,
                                                 const __half* __restrict__ Wd, const float* __restrict__ bias,
                                                 float* __restrict__ Y, int8_t* __restrict__ Y1,
                                                 int8_t* __restrict__ Y2, float* __restrict__ Yd, int T, int N, int K,
                                                 int act) {
    __shared__ int Xs1[8][BM + 1];
    __shared__ int Xs2[P == 2 ? 8 : 1][BM + 1];
    __shared__ int Ws[8][BN + 1];
    __shared__ float Xds[BM], Wds[BN];
    __shared__ float Ot[OUT ? BM : 1][OUT ? BN + 1 : 1];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int ty = tid >> 4, tx = tid & 15;
    const int nb = K / 32;
    // loader: 64 rows x 8 words per side, 2 per thread
    const int lrow0 = tid >> 3, lw = tid & 7, lrow1 = lrow0 + 32;
    const bool xm0 = m0 + lrow0 < T, xm1 = m0 + lrow1 < T, wn0 = n0 + lrow0 < N, wn1 = n0 + lrow1 < N;
    const int* x1p0 = reinterpret_cast<const int*>(X1 + (size_t)(m0 + lrow0) * K) + lw;
    const int* x1p1 = reinterpret_cast<const int*>(X1 + (size_t)(m0 + lrow1) * K) + lw;
    const int* x2p0 = reinterpret_cast<const int*>(X2 + (size_t)(m0 + lrow0) * K) + lw;
    const int* x2p1 = reinterpret_cast<const int*>(X2 + (size_t)(m0 + lrow1) * K) + lw;
    // WQ 1: a row is K / 2 bytes; word w of block kb (values 4w..4w+3) is the u16 at kb * 8 + w
    const size_t rowb = WQ ? (size_t)K / 2 : (size_t)K;
    const int* wp0 = reinterpret_cast<const int*>(Wq + (size_t)(n0 + lrow0) * rowb) + lw;
    const int* wp1 = reinterpret_cast<const int*>(Wq + (size_t)(n0 + lrow1) * rowb) + lw;
    const uint16_t* hp0 = reinterpret_cast<const uint16_t*>(Wq + (size_t)(n0 + lrow0) * rowb) + lw;
    const uint16_t* hp1 = reinterpret_cast<const uint16_t*>(Wq + (size_t)(n0 + lrow1) * rowb) + lw;
    auto nib = [](uint32_t v) -> int {
        const uint32_t p = (v & 0xFu) | ((v >> 4) & 0xFu) << 8 | ((v >> 8) & 0xFu) << 16 | ((v >> 12) & 0xFu) << 24;
        return (int)__vsub4(p, 0x08080808u);
    };
    int ra0, ra1, rb0, rb1, rw0, rw1;
    float rxd = 0.f, rwd = 0.f;
    auto fetch = [&](int kb) {
        const int o = kb * 8;
        ra0 = xm0 ? __ldg(x1p0 + o) : 0;
        ra1 = xm1 ? __ldg(x1p1 + o) : 0;
        if (P == 2) {
            rb0 = xm0 ? __ldg(x2p0 + o) : 0;
            rb1 = xm1 ? __ldg(x2p1 + o) : 0;
        }
        if (WQ) {
            rw0 = wn0 ? nib(__ldg(hp0 + o)) : 0;
            rw1 = wn1 ? nib(__ldg(hp1 + o)) : 0;
        } else {
            rw0 = wn0 ? __ldg(wp0 + o) : 0;
            rw1 = wn1 ? __ldg(wp1 + o) : 0;
        }
        if (tid < BM) rxd = m0 + tid < T ? Xd[(size_t)(m0 + tid) * nb + kb] : 0.f;
        else if (tid < BM + BN) rwd = n0 + tid - BM < N ? __half2float(Wd[(size_t)(n0 + tid - BM) * nb + kb]) : 0.f;
    };
    float acc[4][4] = {};
    fetch(0);
    for (int kb = 0; kb < nb; kb++) {
        Xs1[lw][lrow0] = ra0;
        Xs1[lw][lrow1] = ra1;
        if (P == 2) {
            Xs2[lw][lrow0] = rb0;
            Xs2[lw][lrow1] = rb1;
        }
        Ws[lw][lrow0] = rw0;
        Ws[lw][lrow1] = rw1;
        if (tid < BM) Xds[tid] = P == 2 ? rxd * (1.f / 256.f) : rxd;
        else if (tid < BM + BN) Wds[tid - BM] = rwd;
        __syncthreads();
        if (kb + 1 < nb) fetch(kb + 1);
        int s[4][4] = {};
#pragma unroll
        for (int w = 0; w < 8; w++) {
            int a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; i++) a[i] = Xs1[w][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < 4; j++) b[j] = Ws[w][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) s[i][j] = __dp4a(a[i], b[j], s[i][j]);
        }
        if (P == 2) {
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) s[i][j] <<= 8;
#pragma unroll
            for (int w = 0; w < 8; w++) {
                int a[4], b[4];
#pragma unroll
                for (int i = 0; i < 4; i++) a[i] = Xs2[w][ty + 16 * i];
#pragma unroll
                for (int j = 0; j < 4; j++) b[j] = Ws[w][tx + 16 * j];
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                    for (int j = 0; j < 4; j++) s[i][j] = __dp4a(a[i], b[j], s[i][j]);
            }
        }
        float xd[4], wd[4];
#pragma unroll
        for (int i = 0; i < 4; i++) xd[i] = Xds[ty + 16 * i];
#pragma unroll
        for (int j = 0; j < 4; j++) wd[j] = Wds[tx + 16 * j];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) acc[i][j] = fmaf(xd[i] * wd[j], (float)s[i][j], acc[i][j]);
        __syncthreads();
    }
    if (OUT == 0) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int m = m0 + ty + 16 * i;
            if (m >= T) continue;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int n = n0 + tx + 16 * j;
                if (n >= N) continue;
                float v = acc[i][j] + bias[n];
                if (act == 1) v = gelu_erf(v);
                Y[(size_t)m * N + n] = v;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int n = n0 + tx + 16 * j;
                float v = acc[i][j] + (n < N ? bias[n] : 0.f);
                if (act == 1) v = gelu_erf(v);
                Ot[ty + 16 * i][tx + 16 * j] = v;
            }
        __syncthreads();
        // 64 rows x 2 blocks of 32 = 128 blocks over 8 warps
        const int warp = tid >> 5, lane = tid & 31, nbo = N / 32;
        for (int blk = warp; blk < 2 * BM; blk += 8) {
            const int r = blk >> 1, c = (blk & 1) * 32, m = m0 + r, n = n0 + c;
            if (m >= T || n >= N) continue;  // uniform per warp
            const size_t o = (size_t)m * N + n;
            quant_lane(Ot[r][c + lane], Y1 + o, Y2 + o, Yd + (size_t)m * nbo + n / 32, P, lane);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Exact reference path: f32 activations, Q8_0 / F16 weights dequantised in the tile loader, f32 FMA.
template <int WT>
__global__ void __launch_bounds__(256) gemm_f32_k(const float* __restrict__ X, const int8_t* __restrict__ Wq,
                                                  const __half* __restrict__ Wd, const __half* __restrict__ Wh,
                                                  const float* __restrict__ bias, float* __restrict__ Y, int T, int N,
                                                  int K, int act) {
    __shared__ float Xs[BK][BM + 4];
    __shared__ float Ws[BK][BN + 4];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int lr = tid >> 2, lk = (tid & 3) * 8;
    const int ty = tid >> 4, tx = tid & 15;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int m = m0 + lr, n = n0 + lr;
#pragma unroll
        for (int j = 0; j < 8; j++) Xs[lk + j][lr] = m < T ? X[(size_t)m * K + k0 + lk + j] : 0.f;
        if (n < N) {
            if (WT == 0) {
                const float d = __half2float(Wd[(size_t)n * (K / 32) + k0 / 32]);
#pragma unroll
                for (int j = 0; j < 8; j++) Ws[lk + j][lr] = d * (float)Wq[(size_t)n * K + k0 + lk + j];
            } else {
#pragma unroll
                for (int j = 0; j < 8; j++) Ws[lk + j][lr] = __half2float(Wh[(size_t)n * K + k0 + lk + j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++) Ws[lk + j][lr] = 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; i++) a[i] = Xs[k][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < 4; j++) b[j] = Ws[k][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int m = m0 + ty + 16 * i;
        if (m >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int n = n0 + tx + 16 * j;
            if (n >= N) continue;
            float v = acc[i][j] + bias[n];
            if (act == 1) v = gelu_erf(v);
            Y[(size_t)m * N + n] = v;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// x[t] = LayerNorm(x[t] + y[t]) (y may be null), one warp per row; also writes the planes of the result
// when q1 != null (lane l holds column l + 32 i, so block i is one value per lane).
template <int PER>
__global__ void ln_k(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ g,
                     const float* __restrict__ b, int T, float eps, int8_t* __restrict__ q1, int8_t* __restrict__ q2,
                     float* __restrict__ qd, int planes) {
    constexpr int H = PER * 32;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= T) return;
    float* xr = x + (size_t)row * H;
    const float* yr = y ? y + (size_t)row * H : nullptr;
    float v[PER];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int c = lane + 32 * i;
        v[i] = xr[c] + (yr ? yr[c] : 0.f);
        s += v[i];
    }
    const float mean = warp_sum(s) * (1.f / H);
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const float d = v[i] - mean;
        q += d * d;
    }
    const float rstd = rsqrtf(warp_sum(q) * (1.f / H) + eps);
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int c = lane + 32 * i;
        v[i] = (v[i] - mean) * rstd * g[c] + b[c];
        xr[c] = v[i];
    }
    if (q1) {
        const size_t o = (size_t)row * H;
#pragma unroll
        for (int i = 0; i < PER; i++)
            quant_lane(v[i], q1 + o + 32 * i, q2 + o + 32 * i, qd + (size_t)row * PER + i, planes, lane);
    }
}

// ---------------------------------------------------------------------------------------------
// Bidirectional attention, one thread per query row, online softmax over 64-key tiles in shared memory.
// qkv rows: [Q(H) | K(H) | V(H)]; head h uses columns h*D..h*D+D. Output: f32 [T, H] (out != null) or
// planes of it (each D = 32 head row is one block; D = 64 is two).
template <int D>
__global__ void __launch_bounds__(64) attn_k(const float* __restrict__ qkv, float* __restrict__ out,
                                             int8_t* __restrict__ q1, int8_t* __restrict__ q2, float* __restrict__ qd,
                                             int planes, const int* __restrict__ seq_start,
                                             const int* __restrict__ seq_len, int H, float scale) {
    __shared__ float Ks[64][D + 1];
    __shared__ float Vs[64][D + 1];
    const int s = blockIdx.z, h = blockIdx.y;
    const int base = seq_start[s], len = seq_len[s];
    if (blockIdx.x * 64 >= len) return;
    const int i = blockIdx.x * 64 + threadIdx.x;
    const int ld = 3 * H;
    const bool live = i < len;
    float qv[D], acc[D];
#pragma unroll
    for (int d = 0; d < D; d++) {
        qv[d] = live ? qkv[(size_t)(base + i) * ld + h * D + d] * scale : 0.f;
        acc[d] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    for (int j0 = 0; j0 < len; j0 += 64) {
        const int nk = min(64, len - j0);
        __syncthreads();
        for (int e = threadIdx.x; e < 64 * D; e += 64) {
            const int r = e / D, d = e % D;
            const bool ok = r < nk;
            const size_t row = (size_t)(base + j0 + r) * ld;
            Ks[r][d] = ok ? qkv[row + H + h * D + d] : 0.f;
            Vs[r][d] = ok ? qkv[row + 2 * H + h * D + d] : 0.f;
        }
        __syncthreads();
        for (int j = 0; j < nk; j++) {
            float sc = 0.f;
#pragma unroll
            for (int d = 0; d < D; d++) sc = fmaf(qv[d], Ks[j][d], sc);
            if (sc > m) {
                const float c = __expf(m - sc);
                l *= c;
#pragma unroll
                for (int d = 0; d < D; d++) acc[d] *= c;
                m = sc;
            }
            const float p = __expf(sc - m);
            l += p;
#pragma unroll
            for (int d = 0; d < D; d++) acc[d] = fmaf(p, Vs[j][d], acc[d]);
        }
    }
    if (!live) return;
    const float inv = 1.f / l;
#pragma unroll
    for (int d = 0; d < D; d++) acc[d] *= inv;
    const size_t r = (size_t)(base + i);
    if (out) {
#pragma unroll
        for (int d = 0; d < D; d++) out[r * H + h * D + d] = acc[d];
    } else {
#pragma unroll
        for (int b = 0; b < D / 32; b++) {
            const size_t o = r * H + h * D + 32 * b;
            quant_thread(acc + 32 * b, q1 + o, q2 + o, qd + r * (H / 32) + (h * D) / 32 + b, planes);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Pool each sequence (mode 0: first row / CLS, 1: mean), optionally L2-normalise; out [nseq, H].
__global__ void pool_k(const float* __restrict__ x, const int* __restrict__ seq_start, const int* __restrict__ seq_len,
                       int H, int mode, int normalize, float* __restrict__ out) {
    const int s = blockIdx.x;
    const int base = seq_start[s], len = seq_len[s];
    __shared__ float red[32];
    float v[4];
    const int per = (H + blockDim.x - 1) / blockDim.x;
    float ss = 0.f;
    for (int k = 0; k < per && k < 4; k++) {
        const int c = threadIdx.x + k * blockDim.x;
        float a = 0.f;
        if (c < H) {
            if (mode == 0) a = x[(size_t)base * H + c];
            else {
                for (int r = 0; r < len; r++) a += x[(size_t)(base + r) * H + c];
                a /= len;
            }
        }
        v[k] = a;
        ss += a * a;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x + 31) / 32 ? red[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float sc = normalize ? 1.f / fmaxf(sqrtf(red[0]), 1e-12f) : 1.f;
    for (int k = 0; k < per && k < 4; k++) {
        const int c = threadIdx.x + k * blockDim.x;
        if (c < H) out[(size_t)s * H + c] = v[k] * sc;
    }
}

// ---------------------------------------------------------------------------------------------
template <int WQ>
static void gemm_x2_launch(dim3 g, const int8_t* X1, const int8_t* X2, const float* Xd, const int8_t* w, const __half* d,
                           const float* bias, float* Y, int8_t* Y1, int8_t* Y2, float* Yd, int T, int N, int K,
                           int planes, int act, cudaStream_t st) {
    if (planes == 2) {
        if (Y) gemm_x2_k<2, 0, WQ><<<g, 256, 0, st>>>(X1, X2, Xd, w, d, bias, Y, 0, 0, 0, T, N, K, act);
        else gemm_x2_k<2, 1, WQ><<<g, 256, 0, st>>>(X1, X2, Xd, w, d, bias, 0, Y1, Y2, Yd, T, N, K, act);
    } else {
        if (Y) gemm_x2_k<1, 0, WQ><<<g, 256, 0, st>>>(X1, X2, Xd, w, d, bias, Y, 0, 0, 0, T, N, K, act);
        else gemm_x2_k<1, 1, WQ><<<g, 256, 0, st>>>(X1, X2, Xd, w, d, bias, 0, Y1, Y2, Yd, T, N, K, act);
    }
}

extern "C" {

// x2 / int8 GEMM. planes 1 or 2. Y != null: f32 out; else planes out (Y1, Y2, Yd).
// wfmt 0: Q8_0 weights; 1: 4-bit weights (opt-in)
int emb_gemm_x2(const int8_t* X1, const int8_t* X2, const float* Xd, const void* Wq, const void* Wd, const float* bias,
                float* Y, int8_t* Y1, int8_t* Y2, float* Yd, int T, int N, int K, int planes, int act, int wfmt,
                cudaStream_t st) {
    if (K % 32 || (!Y && N % 32)) return -1;
    dim3 g((N + BN - 1) / BN, (T + BM - 1) / BM);
    const int8_t* w = (const int8_t*)Wq;
    const __half* d = (const __half*)Wd;
    if (wfmt == 1) gemm_x2_launch<1>(g, X1, X2, Xd, w, d, bias, Y, Y1, Y2, Yd, T, N, K, planes, act, st);
    else gemm_x2_launch<0>(g, X1, X2, Xd, w, d, bias, Y, Y1, Y2, Yd, T, N, K, planes, act, st);
    return (int)cudaGetLastError();
}

int emb_gemm_f32(const float* X, const void* Wq, const void* Wd, const void* Wh, const float* bias, float* Y, int T,
                 int N, int K, int wtype, int act, cudaStream_t st) {
    if (K % BK) return -1;
    dim3 g((N + BN - 1) / BN, (T + BM - 1) / BM);
    if (wtype == 0)
        gemm_f32_k<0><<<g, 256, 0, st>>>(X, (const int8_t*)Wq, (const __half*)Wd, nullptr, bias, Y, T, N, K, act);
    else
        gemm_f32_k<1><<<g, 256, 0, st>>>(X, nullptr, nullptr, (const __half*)Wh, bias, Y, T, N, K, act);
    return (int)cudaGetLastError();
}

int emb_ln(float* x, const float* y, const float* g, const float* b, int T, int H, float eps, int8_t* q1, int8_t* q2,
           float* qd, int planes, cudaStream_t st) {
    const dim3 gr((T * 32 + 255) / 256);
    switch (H) {
        case 384: ln_k<12><<<gr, 256, 0, st>>>(x, y, g, b, T, eps, q1, q2, qd, planes); break;
        case 512: ln_k<16><<<gr, 256, 0, st>>>(x, y, g, b, T, eps, q1, q2, qd, planes); break;
        case 768: ln_k<24><<<gr, 256, 0, st>>>(x, y, g, b, T, eps, q1, q2, qd, planes); break;
        case 1024: ln_k<32><<<gr, 256, 0, st>>>(x, y, g, b, T, eps, q1, q2, qd, planes); break;
        default: return -1;
    }
    return (int)cudaGetLastError();
}

int emb_attention(const float* qkv, float* out, int8_t* q1, int8_t* q2, float* qd, int planes, const int* seq_start,
                  const int* seq_len, int nseq, int max_len, int heads, int D, int H, cudaStream_t st) {
    dim3 g((max_len + 63) / 64, heads, nseq);
    const float scale = rsqrtf((float)D);
    if (D == 32) attn_k<32><<<g, 64, 0, st>>>(qkv, out, q1, q2, qd, planes, seq_start, seq_len, H, scale);
    else if (D == 64) attn_k<64><<<g, 64, 0, st>>>(qkv, out, q1, q2, qd, planes, seq_start, seq_len, H, scale);
    else return -1;
    return (int)cudaGetLastError();
}

int emb_pool(const float* x, const int* seq_start, const int* seq_len, int nseq, int H, int mode, int normalize,
             float* out, cudaStream_t st) {
    int threads = ((H + 3) / 4 + 31) / 32 * 32;
    if (threads > 1024) return -1;
    pool_k<<<nseq, threads, 0, st>>>(x, seq_start, seq_len, H, mode, normalize, out);
    return (int)cudaGetLastError();
}
}
