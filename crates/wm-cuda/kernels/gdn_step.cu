// GDN decode step for one token (M3 v0), between the input projections and ssm_out (docs/QWEN4_MATH.md):
//   gdn_conv : c = silu(conv4(state[0..3], raw)), state <- shift(state, raw)               (8192 channels)
//   gdn_rule : per V head j (one CTA, thread = v column): q, k of K head j % 16 l2-normalised (q / sqrt(128)),
//              S <- exp(g) S;  delta = (v - S^T k) * sigmoid(b);  S <- S + k delta^T;  o = S^T q;
//              o <- o * rsqrt(mean(o^2) + eps) * norm * sigmoid(z)
// State S is [32 heads][128 k][128 v] f32 in global memory; conv state [3][8192].
#include <cstdint>

namespace {
constexpr int C = 8192, NK = 16, NV = 32, DK = 128, DV = 128;

__device__ __forceinline__ float sigm(float v) { return 1.f / (1.f + __expf(-v)); }

__global__ void gdn_conv_k(const float* __restrict__ raw, const float* __restrict__ w, float* __restrict__ st, float* __restrict__ c) {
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
                                                  const float* __restrict__ norm, float* __restrict__ S, float* __restrict__ o, float eps) {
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
}  // namespace

// raw [8192] = W_qkv x; conv_w [8192][4]; conv_state [3][8192] (updated); c [8192] scratch; z [4096]; b, a [32];
// A = ssm_a (-exp(A_log)) [32]; dt_bias [32]; norm [128]; S [32][128][128] (updated); o [4096].
extern "C" int wm_gdn_step(const float* raw, const float* conv_w, float* conv_state, float* c, const float* z, const float* b,
                           const float* a, const float* A, const float* dt_bias, const float* norm, float* S, float* o, float eps,
                           void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    gdn_conv_k<<<C / 256, 256, 0, s>>>(raw, conv_w, conv_state, c);
    gdn_rule_k<<<NV, 128, 0, s>>>(c, z, b, a, A, dt_bias, norm, S, o, eps);
    return (int) cudaGetLastError();
}
