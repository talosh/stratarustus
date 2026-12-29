// NemoChonk's vision tower (Pixtral) on one card, from the model's mmproj GGUF: patch convolution, RMSNorm, 30 layers of 16-head attention with 2-D rotary positions and a SiLU-gated feed-forward, then norm,
// 2x2 patch merger and the two-layer projector to the text model's width. Method ported from upstream Niko1221/Strata engine/src/nemochonk/nc_mmproj.hpp (commit 915679620f48, MIT), where the steps
// run partly on the CPU; here everything is computed on the card, in f32 (BF16 weights are widened, exactly, before each product).
// The matrices (3.4 GB of BF16) are kept in page-locked RAM and each is copied to the card as its product comes (the card is shared, e.g. with a voice and ears: 0.8 GB instead of 3.9 held); `resident`
// keeps them on the card instead. The norms' vectors are always there.
// Matrices lie as in the file, row-major [out][in]; activations row-major [tokens][width], which for cuBLAS is a column-major width x tokens matrix, so a head's part of q, k, v needs no copy.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_SIMD
#define STBI_NO_STDIO
#include "../third_party/stb_image.h"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int H = 2048, F = 6144, HEADS = 16, HD = H / HEADS, LAYERS = 30, OUT = 3072, PATCH = 14 * 14 * 3, MERGE = H * 4;
thread_local std::string err;

__global__ void widen_k(const uint16_t* __restrict__ in, float* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = __bfloat162float(__ushort_as_bfloat16(in[i]));
}
// y[r] = x[r] / rms(x[r]) * w
__global__ void norm_k(const float* x, float* y, const float* __restrict__ w, float eps) {
    const float* xr = x + (size_t) blockIdx.x * H;
    float s = 0;
    for (int i = threadIdx.x; i < H; i += blockDim.x) s += xr[i] * xr[i];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    __shared__ float part[8];
    if (!(threadIdx.x & 31)) part[threadIdx.x >> 5] = s;
    __syncthreads();
    s = 0;
    for (int i = 0; i < blockDim.x / 32; ++i) s += part[i];
    const float inv = rsqrtf(s / H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) y[(size_t) blockIdx.x * H + i] = xr[i] * inv * w[i];
}
// rotary positions: pairs (2 i, 2 i + 1) of a head; the first half of them turn by the patch's row, the second by its column
__global__ void rope_k(float* t, int n, int gw, float base) {
    constexpr int PAIRS = HD / 2, Q = PAIRS / 2;
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < n * HEADS * PAIRS; id += gridDim.x * blockDim.x) {
        const int pair = id % PAIRS, tok = id / (PAIRS * HEADS);
        const bool col = pair >= Q;
        const float inv = powf(base, -(4.f * (pair % Q) + (col ? 2.f : 0.f)) / HD), a = (col ? tok % gw : tok / gw) * inv;
        float s, c;
        sincosf(a, &s, &c);
        float* v = t + (size_t) id * 2;
        const float x0 = v[0], x1 = v[1];
        v[0] = x0 * c - x1 * s, v[1] = x0 * s + x1 * c;
    }
}
// each column of S (n entries): softmax of scale * s
__global__ void softmax_k(float* S, int n, float scale) {
    float* col = S + (size_t) blockIdx.x * n;
    __shared__ float part[8];
    float m = -3e38f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, col[i]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    if (!(threadIdx.x & 31)) part[threadIdx.x >> 5] = m;
    __syncthreads();
    for (int i = 0; i < blockDim.x / 32; ++i) m = fmaxf(m, part[i]);
    __syncthreads();
    float s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = expf((col[i] - m) * scale);
        col[i] = e, s += e;
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    if (!(threadIdx.x & 31)) part[threadIdx.x >> 5] = s;
    __syncthreads();
    s = 0;
    for (int i = 0; i < blockDim.x / 32; ++i) s += part[i];
    for (int i = threadIdx.x; i < n; i += blockDim.x) col[i] /= s;
}
__global__ void add_k(float* x, const float* __restrict__ y, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] += y[i];
}
__global__ void silu_mul_k(float* g, const float* __restrict__ u, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) g[i] = g[i] / (1.f + expf(-g[i])) * u[i];
}
__global__ void gelu_k(float* x, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = .5f * x[i] * (1.f + erff(x[i] * .70710678118654752f));
}
// out[merged][c * 4 + dy * 2 + dx] = x[patch (2 my + dy, 2 mx + dx)][c]
__global__ void merge_k(const float* __restrict__ x, float* __restrict__ out, int gw) {
    const int mw = gw / 2, m = blockIdx.x, my = m / mw, mx = m % mw;
    for (int c = threadIdx.x; c < H; c += blockDim.x)
        for (int d = 0; d < 4; ++d) out[(size_t) m * MERGE + c * 4 + d] = x[(size_t) ((my * 2 + d / 2) * gw + mx * 2 + d % 2) * H + c];
}

struct Mat { void* p = nullptr; int out = 0, in = 0; bool bf16 = false, host = false; };
struct Tower {
    cublasHandle_t bl = nullptr;
    std::vector<Mat> mats;
    float base = 1e4f, eps = 1e-5f;
    int max_n = 0;
    bool resident = false;
    void* copy = nullptr;   // where a matrix from RAM goes
    float *wide = nullptr, *x = nullptr, *h = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *s = nullptr, *ff = nullptr, *gate = nullptr, *pix = nullptr, *mg = nullptr, *p1 = nullptr, *p2 = nullptr;
} T;
// matrix indices: 0 patch, 1 pre_ln, 2 input_norm, 3 merger, 4 mm.1, 5 mm.2, then per layer q k v out ln1 ln2 gate up down
constexpr int FIXED = 6, PER = 9, COUNT = FIXED + LAYERS * PER;

#define CK(e) do { const cudaError_t r_ = (e); if (r_ != cudaSuccess) { err = std::string(#e ": ") + cudaGetErrorString(r_); return 1; } } while (0)
#define BL(e) do { const cublasStatus_t r_ = (e); if (r_ != CUBLAS_STATUS_SUCCESS) { err = std::string(#e ": cuBLAS status ") + std::to_string((int) r_); return 1; } } while (0)

// y[n][out] = x[n][in] W^T
int linear(int which, const float* x, float* y, int n) {
    const Mat& m = T.mats[which];
    const void* on_card = m.p;
    if (m.host) {
        // in the default stream, as the products: the buffer is written when the one before is done with it
        CK(cudaMemcpyAsync(T.copy, m.p, (size_t) m.out * m.in * (m.bf16 ? 2 : 4), cudaMemcpyHostToDevice));
        on_card = T.copy;
    }
    const float* w = (const float*) on_card;
    if (m.bf16) {
        widen_k<<<512, 256>>>((const uint16_t*) on_card, T.wide, m.out * m.in);
        w = T.wide;
    }
    const float one = 1, zero = 0;
    BL(cublasSgemm(T.bl, CUBLAS_OP_T, CUBLAS_OP_N, m.out, n, m.in, &one, w, m.in, x, m.in, &zero, y, m.out));
    return 0;
}
const float* vec(int which) { return (const float*) T.mats[which].p; }
}  // namespace

extern "C" {
const char* nv_error() { return err.c_str(); }
uint8_t* nv_decode(const uint8_t* data, int len, int* w, int* h) {   // RGBA
    int c;
    uint8_t* p = stbi_load_from_memory(data, len, w, h, &c, 4);
    if (!p) err = stbi_failure_reason() ? stbi_failure_reason() : "not a picture";
    return p;
}
void nv_decoded_free(uint8_t* p) { stbi_image_free(p); }

int nv_init(int max_patches, float base, float eps, int resident) {
    T.resident = resident != 0;
    T.base = base, T.eps = eps, T.max_n = max_patches, T.mats.assign(COUNT, {});
    BL(cublasCreate(&T.bl));
    const size_t n = max_patches, m = n / 4;
    CK(cudaMalloc(&T.wide, sizeof(float) * (size_t) F * H));   // the largest matrices: feed-forward and merger (2048 x 8192 is larger)
    cudaFree(T.wide);
    CK(cudaMalloc(&T.wide, sizeof(float) * (size_t) H * MERGE));
    for (float** p : {&T.x, &T.h, &T.q, &T.k, &T.v, &T.o}) CK(cudaMalloc(p, sizeof(float) * n * H));
    CK(cudaMalloc(&T.ff, sizeof(float) * n * F));
    CK(cudaMalloc(&T.gate, sizeof(float) * n * F));
    CK(cudaMalloc(&T.s, sizeof(float) * n * n));
    CK(cudaMalloc(&T.pix, sizeof(float) * n * PATCH));
    CK(cudaMalloc(&T.mg, sizeof(float) * m * MERGE));
    CK(cudaMalloc(&T.p1, sizeof(float) * m * OUT));
    CK(cudaMalloc(&T.p2, sizeof(float) * m * OUT));
    if (!T.resident) CK(cudaMalloc(&T.copy, sizeof(float) * (size_t) H * MERGE));   // the largest matrix, in either precision
    return 0;
}
// a matrix or norm of the file: `out` rows of `in`, BF16 or F32
int nv_weight(int which, const void* data, int out, int in, int bf16) {
    if (which < 0 || which >= COUNT) { err = "no such matrix"; return 1; }
    Mat& m = T.mats[which];
    const size_t bytes = (size_t) out * in * (bf16 ? 2 : 4);
    // vectors (the norms) are small and read by our own kernels: always on the card
    m.host = !T.resident && out > 1 && in > 1;
    if (m.host) {
        if (bytes > sizeof(float) * (size_t) H * MERGE) { err = "a matrix larger than the copy buffer"; return 1; }
        CK(cudaHostAlloc(&m.p, bytes, cudaHostAllocDefault));
        memcpy(m.p, data, bytes);
    } else {
        CK(cudaMalloc(&m.p, bytes));
        CK(cudaMemcpy(m.p, data, bytes, cudaMemcpyHostToDevice));
    }
    m.out = out, m.in = in, m.bf16 = bf16;
    return 0;
}
// pixels [gh * gw][3 * 14 * 14] (normalised, channel, row, column) -> out [gh/2 * gw/2][3072]
int nv_encode(const float* pixels, int gh, int gw, float* out) {
    const int n = gh * gw, m = n / 4;
    if (n > T.max_n || gh % 2 || gw % 2) { err = "picture too large for the reader's memory"; return 1; }
    CK(cudaMemcpy(T.pix, pixels, sizeof(float) * (size_t) n * PATCH, cudaMemcpyHostToDevice));
    if (linear(0, T.pix, T.x, n)) return 1;
    norm_k<<<n, 256>>>(T.x, T.x, vec(1), T.eps);
    const float one = 1, zero = 0, scale = rsqrtf((float) HD);
    for (int l = 0; l < LAYERS; ++l) {
        const int b = FIXED + l * PER;
        norm_k<<<n, 256>>>(T.x, T.h, vec(b + 4), T.eps);
        if (linear(b + 0, T.h, T.q, n) || linear(b + 1, T.h, T.k, n) || linear(b + 2, T.h, T.v, n)) return 1;
        rope_k<<<1024, 256>>>(T.q, n, gw, T.base);
        rope_k<<<1024, 256>>>(T.k, n, gw, T.base);
        for (int head = 0; head < HEADS; ++head) {
            const size_t at = (size_t) head * HD;
            BL(cublasSgemm(T.bl, CUBLAS_OP_T, CUBLAS_OP_N, n, n, HD, &one, T.k + at, H, T.q + at, H, &zero, T.s, n));
            softmax_k<<<n, 256>>>(T.s, n, scale);
            BL(cublasSgemm(T.bl, CUBLAS_OP_N, CUBLAS_OP_N, HD, n, n, &one, T.v + at, H, T.s, n, &zero, T.o + at, H));
        }
        if (linear(b + 3, T.o, T.h, n)) return 1;
        add_k<<<512, 256>>>(T.x, T.h, n * H);
        norm_k<<<n, 256>>>(T.x, T.h, vec(b + 5), T.eps);
        if (linear(b + 6, T.h, T.gate, n) || linear(b + 7, T.h, T.ff, n)) return 1;
        silu_mul_k<<<512, 256>>>(T.gate, T.ff, n * F);
        if (linear(b + 8, T.gate, T.h, n)) return 1;
        add_k<<<512, 256>>>(T.x, T.h, n * H);
    }
    norm_k<<<n, 256>>>(T.x, T.x, vec(2), T.eps);
    merge_k<<<m, 256>>>(T.x, T.mg, gw);
    if (linear(3, T.mg, T.h, m) || linear(4, T.h, T.p1, m)) return 1;
    gelu_k<<<512, 256>>>(T.p1, m * OUT);
    if (linear(5, T.p1, T.p2, m)) return 1;
    CK(cudaGetLastError());
    CK(cudaMemcpy(out, T.p2, sizeof(float) * (size_t) m * OUT, cudaMemcpyDeviceToHost));
    return 0;
}
}
