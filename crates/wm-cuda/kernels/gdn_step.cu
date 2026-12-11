// GDN decode step for one token (M3 v0), between the input projections and ssm_out (docs/QWEN4_MATH.md):
//   gdn_conv : c = silu(conv4(state[0..3], raw)), state <- shift(state, raw)               (8192 channels)
//   gdn_rule : per V head j (one CTA, thread = v column): q, k of K head j % 16 l2-normalised (q / sqrt(128)),
//              S <- exp(g) S;  delta = (v - S^T k) * sigmoid(b);  S <- S + k delta^T;  o = S^T q;
//              o <- o * rsqrt(mean(o^2) + eps) * norm * sigmoid(z)
// State S is [32 heads][128 k][128 v] f32 in global memory; conv state [3][8192].
#include <cstdint>

namespace {
constexpr int DK = 128, DV = 128;   // head counts are runtime (a card of the H2 split holds 8 K / 16 V heads)

__device__ __forceinline__ float sigm(float v) { return 1.f / (1.f + __expf(-v)); }

__global__ void gdn_conv_k(const float* __restrict__ raw, const float* __restrict__ w, float* __restrict__ st, float* __restrict__ c, int C) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    const float4 wv = *(const float4*) (w + 4 * ch);
    const float s0 = st[ch], s1 = st[C + ch], s2 = st[2 * C + ch], r = raw[ch];
    const float v = wv.x * s0 + wv.y * s1 + wv.z * s2 + wv.w * r;
    c[ch] = v * sigm(v);
    st[ch] = s1;
    st[C + ch] = s2;
    st[2 * C + ch] = r;
}

__device__ float block_sum128(float v, float* sh) {   // 128 threads
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    return sh[0] + sh[1] + sh[2] + sh[3];
}

__global__ void __launch_bounds__(128) gdn_rule_k(const float* __restrict__ c, const float* __restrict__ z, const float* __restrict__ bv,
                                                  const float* __restrict__ av, const float* __restrict__ A, const float* __restrict__ dt_bias,
                                                  const float* __restrict__ norm, float* __restrict__ S, float* __restrict__ o, float eps, int NK) {
    __shared__ float q[DK], k[DK], sh[4];
    const int j = blockIdx.x, kh = j % NK, t = threadIdx.x;
    const float qv = c[kh * DK + t], kv = c[NK * DK + kh * DK + t];
    const float qn = block_sum128(qv * qv, sh), kn = block_sum128(kv * kv, sh);
    q[t] = qv * rsqrtf(qn + 1e-6f) * rsqrtf((float) DK);
    k[t] = kv * rsqrtf(kn + 1e-6f);
    __syncthreads();
    const float vv = c[2 * NK * DK + j * DV + t];
    const float beta = sigm(bv[j]);
    const float a = av[j] + dt_bias[j];
    const float g = A[j] * (a > 20.f ? a : log1pf(__expf(a)));
    const float decay = __expf(g);
    float* Sj = S + (size_t) j * DK * DV;
    float skv = 0.f;
    for (int kk = 0; kk < DK; ++kk) skv += Sj[kk * DV + t] * k[kk];
    const float delta = (vv - decay * skv) * beta;
    float out = 0.f;
    for (int kk = 0; kk < DK; ++kk) {
        const float s = decay * Sj[kk * DV + t] + k[kk] * delta;
        Sj[kk * DV + t] = s;
        out += s * q[kk];
    }
    const float ms = block_sum128(out * out, sh) / (float) DV;
    o[j * DV + t] = out * rsqrtf(ms + eps) * norm[t] * sigm(z[j * DV + t]);
}
// E057: copies of the two kernels reading (st_in, S_in) and writing (st, S): verify-window rows chain through state
// banks. Pointers never alias, so __restrict__ holds; the arithmetic is the in-place kernels' (bit-identical).
__global__ void gdn_conv_io_k(const float* __restrict__ raw, const float* __restrict__ w, const float* __restrict__ st_in, float* __restrict__ st,
                              float* __restrict__ c, int C) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    const float4 wv = *(const float4*) (w + 4 * ch);
    const float s0 = st_in[ch], s1 = st_in[C + ch], s2 = st_in[2 * C + ch], r = raw[ch];
    const float v = wv.x * s0 + wv.y * s1 + wv.z * s2 + wv.w * r;
    c[ch] = v * sigm(v);
    st[ch] = s1;
    st[C + ch] = s2;
    st[2 * C + ch] = r;
}

__global__ void __launch_bounds__(128) gdn_rule_io_k(const float* __restrict__ c, const float* __restrict__ z, const float* __restrict__ bv,
                                                  const float* __restrict__ av, const float* __restrict__ A, const float* __restrict__ dt_bias,
                                                  const float* __restrict__ norm, const float* __restrict__ S_in, float* __restrict__ S, float* __restrict__ o, float eps, int NK) {
    __shared__ float q[DK], k[DK], sh[4];
    const int j = blockIdx.x, kh = j % NK, t = threadIdx.x;
    const float qv = c[kh * DK + t], kv = c[NK * DK + kh * DK + t];
    const float qn = block_sum128(qv * qv, sh), kn = block_sum128(kv * kv, sh);
    q[t] = qv * rsqrtf(qn + 1e-6f) * rsqrtf((float) DK);
    k[t] = kv * rsqrtf(kn + 1e-6f);
    __syncthreads();
    const float vv = c[2 * NK * DK + j * DV + t];
    const float beta = sigm(bv[j]);
    const float a = av[j] + dt_bias[j];
    const float g = A[j] * (a > 20.f ? a : log1pf(__expf(a)));
    const float decay = __expf(g);
    float* Sj = S + (size_t) j * DK * DV;
    const float* Si = S_in + (size_t) j * DK * DV;
    float skv = 0.f;
    for (int kk = 0; kk < DK; ++kk) skv += Si[kk * DV + t] * k[kk];
    const float delta = (vv - decay * skv) * beta;
    float out = 0.f;
    for (int kk = 0; kk < DK; ++kk) {
        const float s = decay * Si[kk * DV + t] + k[kk] * delta;
        Sj[kk * DV + t] = s;
        out += s * q[kk];
    }
    const float ms = block_sum128(out * out, sh) / (float) DV;
    o[j * DV + t] = out * rsqrtf(ms + eps) * norm[t] * sigm(z[j * DV + t]);
}
}  // namespace

// nk K heads, nv V heads (V head j uses K head j % nk); C = 128 (2 nk + nv) channels.
// raw [C] = W_qkv x (q | k | v); conv_w [C][4]; conv_state [3][C] (updated); c [C] scratch; z [nv*128]; b, a [nv];
// A = ssm_a (-exp(A_log)) [nv]; dt_bias [nv]; norm [128]; S [nv][128][128] (updated); o [nv*128].
extern "C" int wm_gdn_step(const float* raw, const float* conv_w, float* conv_state, float* c, const float* z, const float* b,
                           const float* a, const float* A, const float* dt_bias, const float* norm, float* S, float* o, float eps,
                           int nk, int nv, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    const int C = DK * 2 * nk + DV * nv;
    if (nv % nk || C % 256) return 1;
    gdn_conv_k<<<C / 256, 256, 0, s>>>(raw, conv_w, conv_state, c, C);
    gdn_rule_k<<<nv, 128, 0, s>>>(c, z, b, a, A, dt_bias, norm, S, o, eps, nk);
    return (int) cudaGetLastError();
}

// E057: one step from (conv_in, S_in) to (conv_out, S_out), which must not alias the inputs.
extern "C" int wm_gdn_step_io(const float* raw, const float* conv_w, const float* conv_in, float* conv_out, float* c, const float* z,
                              const float* b, const float* a, const float* A, const float* dt_bias, const float* norm, const float* S_in,
                              float* S_out, float* o, float eps, int nk, int nv, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    const int C = DK * 2 * nk + DV * nv;
    if (nv % nk || C % 256 || conv_in == conv_out || S_in == S_out) return 1;
    gdn_conv_io_k<<<C / 256, 256, 0, s>>>(raw, conv_w, conv_in, conv_out, c, C);
    gdn_rule_io_k<<<nv, 128, 0, s>>>(c, z, b, a, A, dt_bias, norm, S_in, S_out, o, eps, nk);
    return (int) cudaGetLastError();
}

// ---- E094: GDN over t consecutive prompt rows in four launches (prefill). Same expressions in the same order as
// gdn_conv_k / gdn_rule_k per row (bitwise equal): conv per channel down the rows; q / k normalisation per (row, K head);
// the recurrence per (V head, 32 v columns) with the S column in registers; the output norm per (row, V head).
// Rows: raw / z / b / a at row stride ld (the packed projection), o at stride ldo.
namespace {
__global__ void __launch_bounds__(256) gdn_conv_seq_k(const float* __restrict__ raw, int ld, const float* __restrict__ w, float* __restrict__ st,
                                                      float* __restrict__ c, int C, int t) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    const float4 wv = *(const float4*) (w + 4 * ch);
    float s0 = st[ch], s1 = st[C + ch], s2 = st[2 * C + ch];
    for (int i = 0; i < t; ++i) {
        const float r = raw[(size_t) i * ld + ch];
        const float v = wv.x * s0 + wv.y * s1 + wv.z * s2 + wv.w * r;
        c[(size_t) i * C + ch] = v * sigm(v);
        s0 = s1;
        s1 = s2;
        s2 = r;
    }
    st[ch] = s0;
    st[C + ch] = s1;
    st[2 * C + ch] = s2;
}
__global__ void __launch_bounds__(128) gdn_qk_seq_k(const float* __restrict__ c, int C, float* __restrict__ qk, int NK) {
    __shared__ float sh[4];
    const int i = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const float* ci = c + (size_t) i * C;
    const float qv = ci[kh * DK + t], kv = ci[NK * DK + kh * DK + t];
    const float qn = block_sum128(qv * qv, sh), kn = block_sum128(kv * kv, sh);
    float* o = qk + ((size_t) i * NK + kh) * 2 * DK;
    o[t] = qv * rsqrtf(qn + 1e-6f) * rsqrtf((float) DK);
    o[DK + t] = kv * rsqrtf(kn + 1e-6f);
}
__global__ void __launch_bounds__(32) gdn_rec_seq_k(const float* __restrict__ c, int C, const float* __restrict__ qk, const float* __restrict__ bv,
                                                    const float* __restrict__ av, int ld, const float* __restrict__ A, const float* __restrict__ dt_bias,
                                                    float* __restrict__ S, float* __restrict__ oraw, int NK, int NV, int t) {
    __shared__ __align__(16) float q[DK], k[DK];
    const int j = blockIdx.x, kh = j % NK, lane = threadIdx.x, col = blockIdx.y * 32 + lane;
    float* Sj = S + (size_t) j * DK * DV;
    float s[DK];
#pragma unroll
    for (int kk = 0; kk < DK; ++kk) s[kk] = Sj[kk * DV + col];
    const float Aj = A[j], dtb = dt_bias[j];
    for (int i = 0; i < t; ++i) {
        const float* qki = qk + ((size_t) i * NK + kh) * 2 * DK;
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            q[lane + 32 * u] = qki[lane + 32 * u];
            k[lane + 32 * u] = qki[DK + lane + 32 * u];
        }
        __syncwarp();
        const float vv = c[(size_t) i * C + 2 * NK * DK + j * DV + col];
        const float beta = sigm(bv[(size_t) i * ld + j]);
        const float a = av[(size_t) i * ld + j] + dtb;
        const float g = Aj * (a > 20.f ? a : log1pf(__expf(a)));
        const float decay = __expf(g);
        float skv = 0.f;
#pragma unroll
        for (int kk = 0; kk < DK; ++kk) skv += s[kk] * k[kk];
        const float delta = (vv - decay * skv) * beta;
        float out = 0.f;
#pragma unroll
        for (int kk = 0; kk < DK; ++kk) {
            s[kk] = decay * s[kk] + k[kk] * delta;
            out += s[kk] * q[kk];
        }
        oraw[(size_t) i * NV * DV + j * DV + col] = out;
    }
#pragma unroll
    for (int kk = 0; kk < DK; ++kk) Sj[kk * DV + col] = s[kk];
}
__global__ void __launch_bounds__(128) gdn_out_seq_k(const float* __restrict__ oraw, const float* __restrict__ z, int ld, const float* __restrict__ norm,
                                                     float* __restrict__ o, int ldo, float eps, int NV) {
    __shared__ float sh[4];
    const int i = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    const float out = oraw[(size_t) i * NV * DV + j * DV + t];
    const float ms = block_sum128(out * out, sh) / (float) DV;
    o[(size_t) i * ldo + j * DV + t] = out * rsqrtf(ms + eps) * norm[t] * sigm(z[(size_t) i * ld + j * DV + t]);
}
struct SeqScratch {
    float *c = nullptr, *qk = nullptr, *oraw = nullptr;
    size_t cap = 0;
};
static SeqScratch g_seq[8];
}  // namespace

extern "C" int wm_gdn_seq(const float* raw, const float* z, const float* b, const float* a, int ld, const float* conv_w, float* conv_state,
                          const float* A, const float* dt_bias, const float* norm, float* S, float* o, int ldo, float eps, int nk, int nv, int t,
                          void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    const int C = DK * 2 * nk + DV * nv;
    if (nv % nk || C % 256 || t < 1) return 1;
    int dev = 0;
    cudaGetDevice(&dev);
    SeqScratch& sc = g_seq[dev];
    const size_t need = (size_t) t * C;
    if (need > sc.cap) {
        cudaFree(sc.c); cudaFree(sc.qk); cudaFree(sc.oraw);
        if (cudaMalloc(&sc.c, need * 4) || cudaMalloc(&sc.qk, (size_t) t * nk * 2 * DK * 4) || cudaMalloc(&sc.oraw, (size_t) t * nv * DV * 4)) return 2;
        sc.cap = need;
    }
    gdn_conv_seq_k<<<C / 256, 256, 0, s>>>(raw, ld, conv_w, conv_state, sc.c, C, t);
    gdn_qk_seq_k<<<dim3(t, nk), 128, 0, s>>>(sc.c, C, sc.qk, nk);
    gdn_rec_seq_k<<<dim3(nv, DV / 32), 32, 0, s>>>(sc.c, C, sc.qk, b, a, ld, A, dt_bias, S, sc.oraw, nk, nv, t);
    gdn_out_seq_k<<<dim3(t, nv), 128, 0, s>>>(sc.oraw, z, ld, norm, o, ldo, eps, nv);
    return (int) cudaGetLastError();
}
extern "C" void wm_gdn_seq_release() {
    int dev = 0;
    cudaGetDevice(&dev);
    SeqScratch& sc = g_seq[dev];
    cudaFree(sc.c); cudaFree(sc.qk); cudaFree(sc.oraw);
    sc = SeqScratch{};
}
