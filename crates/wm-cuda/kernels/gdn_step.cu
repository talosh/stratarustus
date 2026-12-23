// GDN decode step for one token (M3 v0), between the input projections and ssm_out (docs/QWEN4_MATH.md):
//   gdn_conv : c = silu(conv4(state[0..3], raw)), state <- shift(state, raw)               (8192 channels)
//   gdn_rule : per V head j (one CTA, thread = v column): q, k of K head j % 16 l2-normalised (q / sqrt(128)),
//              S <- exp(g) S;  delta = (v - S^T k) * sigmoid(b);  S <- S + k delta^T;  o = S^T q;
//              o <- o * rsqrt(mean(o^2) + eps) * norm * sigmoid(z)
// State S is [32 heads][128 k][128 v] f32 in global memory; conv state [3][8192].
#include <cstdint>
#include "cc.cuh"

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
// T098: WM_GDN_KEEP forces gdn_rec_keep_k off (0) or on; unset: on from sm_75 (never measured on a P5000)
static bool gdn_keep() {
    static const bool on = [] { const char* e = getenv("WM_GDN_KEEP"); return e ? e[0] != '0' : wm_cc() >= 75; }();
    return on;
}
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
// T017: the conv is a 4-tap filter, not a recurrence: R rows per block instead of one block walking all t rows. Same
// expression on the same four inputs: bitwise. gdn_conv_state_k then leaves the new state.
template <int R>
__global__ void __launch_bounds__(256) gdn_conv_rows_k(const float* __restrict__ raw, int ld, const float* __restrict__ w, const float* __restrict__ st,
                                                       float* __restrict__ c, int C, int t) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x, i0 = blockIdx.y * R;
    if (ch >= C) return;
    const float4 wv = *(const float4*) (w + 4 * ch);
    float r[R + 3];   // rows i0 - 3 .. i0 + R - 1; rows before 0 are the state
#pragma unroll
    for (int u = 0; u < R + 3; ++u) {
        const int i = i0 - 3 + u;
        r[u] = i < 0 ? st[(size_t) (i + 3) * C + ch] : i < t ? raw[(size_t) i * ld + ch] : 0.f;
    }
#pragma unroll
    for (int u = 0; u < R; ++u) {
        if (i0 + u >= t) break;
        const float v = wv.x * r[u] + wv.y * r[u + 1] + wv.z * r[u + 2] + wv.w * r[u + 3];
        c[(size_t) (i0 + u) * C + ch] = v * sigm(v);
    }
}
// the state after t >= 3 rows: the last three
__global__ void __launch_bounds__(256) gdn_conv_state_k(const float* __restrict__ raw, int ld, float* __restrict__ st, int C, int t) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
#pragma unroll
    for (int u = 0; u < 3; ++u) st[(size_t) u * C + ch] = raw[(size_t) (t - 3 + u) * ld + ch];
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
// T015 (`WM_GDN_REC=0` reverts; default on, all architectures): gdn_rec_seq_k is one warp per 32 columns (64 warps on the whole
// card) carrying two 128-long dependent sums, so one warp's issue rate bounds it. Here 4 warps share a column set: warp w
// owns kk in [32 w, 32 w + 32) in registers. All update their part at once, then extend the two running sums (this row's
// output, the NEXT row's s . k) one after the other, so every term is added in gdn_rec_seq_k's order: bitwise equal.
// Row i + 2 is requested while row i computes; decay / beta are computed 128 rows at a time.
// (Four independent partial sums were faster still, but failed the KL gate: docs/rtx6000/EXPERIMENTS.md, T015.)
__global__ void __launch_bounds__(128) gdn_rec_pipe_k(const float* __restrict__ c, int C, const float* __restrict__ qk, const float* __restrict__ bv,
                                                      const float* __restrict__ av, int ld, const float* __restrict__ A, const float* __restrict__ dt_bias,
                                                      float* __restrict__ S, float* __restrict__ oraw, int NK, int NV, int t) {
    constexpr int P = 4, KP = DK / P;
    __shared__ __align__(16) float q[3][DK], k[3][DK];  // rows i, i + 1 in use, i + 2 arriving
    __shared__ float dec[2][128], bet[2][128], cs[32], co[32];  // the two running sums, handed from warp to warp
    const int j = blockIdx.x, kh = j % NK, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, col = blockIdx.y * 32 + lane, k0 = w * KP;
    float* Sj = S + (size_t) j * DK * DV + (size_t) k0 * DV + col;
    float s[KP];
#pragma unroll
    for (int kk = 0; kk < KP; ++kk) s[kk] = Sj[kk * DV];
    const float Aj = A[j], dtb = dt_bias[j];
    const float* qkb = qk + (size_t) kh * 2 * DK + tid;
    const size_t qs = (size_t) NK * 2 * DK;
    const float* cv = c + 2 * NK * DK + j * DV + col;
    float qn, kn;
    auto req = [&](int i) {
        const float* p = qkb + (size_t) min(i, t - 1) * qs;
        qn = __ldg(p), kn = __ldg(p + DK);
    };
    auto scal = [&](int i) {
        const int r = i + tid;
        if (r < t) {
            const float a = av[(size_t) r * ld + j] + dtb;
            const float g = Aj * (a > 20.f ? a : log1pf(__expf(a)));
            dec[(i >> 7) & 1][tid] = __expf(g);
            bet[(i >> 7) & 1][tid] = sigm(bv[(size_t) r * ld + j]);
        }
    };
    req(0);
    q[0][tid] = qn, k[0][tid] = kn;
    req(1);
    q[1][tid] = qn, k[1][tid] = kn;
    req(2);
    scal(0);
    float vn = __ldg(cv);
    __syncthreads();
#pragma unroll
    for (int p = 0; p < P; ++p) {
        if (w == p) {
            float a = p ? cs[lane] : 0.f;
#pragma unroll
            for (int kk = 0; kk < KP; kk += 4) {
                const float4 n4 = *(const float4*) &k[0][k0 + kk];
                a = fmaf(s[kk], n4.x, a);
                a = fmaf(s[kk + 1], n4.y, a);
                a = fmaf(s[kk + 2], n4.z, a);
                a = fmaf(s[kk + 3], n4.w, a);
            }
            cs[lane] = a;
        }
        __syncthreads();
    }
    int cur = 0, nxt = 1, arr = 2;
    for (int i = 0; i < t; ++i) {
        const float vv = vn, beta = bet[(i >> 7) & 1][i & 127], decay = dec[(i >> 7) & 1][i & 127];
        vn = __ldg(cv + (size_t) min(i + 1, t - 1) * C);
        const float qa = qn, ka = kn;  // row i + 2, requested one row ago
        req(i + 3);
        const float delta = (vv - decay * cs[lane]) * beta;
        if (i > 0 && w == 0) oraw[(size_t) (i - 1) * NV * DV + j * DV + col] = co[lane];  // the last row's output
#pragma unroll
        for (int kk = 0; kk < KP; kk += 4) {
            const float4 k4 = *(const float4*) &k[cur][k0 + kk];
            s[kk] = fmaf(s[kk], decay, k4.x * delta);
            s[kk + 1] = fmaf(s[kk + 1], decay, k4.y * delta);
            s[kk + 2] = fmaf(s[kk + 2], decay, k4.z * delta);
            s[kk + 3] = fmaf(s[kk + 3], decay, k4.w * delta);
        }
        float4 q4[KP / 4], n4[KP / 4];
#pragma unroll
        for (int u = 0; u < KP / 4; ++u) q4[u] = *(const float4*) &q[cur][k0 + 4 * u], n4[u] = *(const float4*) &k[nxt][k0 + 4 * u];
        __syncthreads();  // every warp has read cs / co of the last row
#pragma unroll
        for (int p = 0; p < P; ++p) {
            if (w == p) {
                float out = p ? co[lane] : 0.f, skv = p ? cs[lane] : 0.f;
#pragma unroll
                for (int u = 0; u < KP / 4; ++u) {
                    const float qv[4] = {q4[u].x, q4[u].y, q4[u].z, q4[u].w}, nv[4] = {n4[u].x, n4[u].y, n4[u].z, n4[u].w};
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        out = fmaf(s[4 * u + v], qv[v], out);
                        skv = fmaf(s[4 * u + v], nv[v], skv);
                    }
                }
                co[lane] = out, cs[lane] = skv;
            }
            if (p + 1 < P) __syncthreads();
        }
        q[arr][tid] = qa, k[arr][tid] = ka;
        if (((i + 1) & 127) == 0) scal(i + 1);
        __syncthreads();
        const int x = cur;
        cur = nxt, nxt = arr, arr = x;
    }
    if (w == 0) oraw[(size_t) (t - 1) * NV * DV + j * DV + col] = co[lane];
#pragma unroll
    for (int kk = 0; kk < KP; ++kk) Sj[kk * DV] = s[kk];
}
// T098: gdn_rec_pipe_k with 2 warps of 64 kk. Handing the running sums on costs the same whatever a warp's share, so two parts
// beat four (and eight lose); the k values that extended s . k(i + 1) stay in registers for the next row's update, a third fewer
// shared-memory reads. Every term in the same order: bitwise equal. x1.19 at 256-2048 rows on 72 SMs.
__global__ void __launch_bounds__(64) gdn_rec_keep_k(const float* __restrict__ c, int C, const float* __restrict__ qk, const float* __restrict__ bv,
                                                     const float* __restrict__ av, int ld, const float* __restrict__ A, const float* __restrict__ dt_bias,
                                                     float* __restrict__ S, float* __restrict__ oraw, int NK, int NV, int t) {
    constexpr int P = 2, KP = DK / P, TH = 32 * P, NF = DK / TH;
    __shared__ __align__(16) float q[3][DK], k[3][DK];  // rows i, i + 1 in use, i + 2 arriving
    __shared__ float dec[2][128], bet[2][128], cs[32], co[32];
    const int j = blockIdx.x, kh = j % NK, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, col = blockIdx.y * 32 + lane, k0 = w * KP;
    float* Sj = S + (size_t) j * DK * DV + (size_t) k0 * DV + col;
    float s[KP];
#pragma unroll
    for (int kk = 0; kk < KP; ++kk) s[kk] = Sj[kk * DV];
    const float Aj = A[j], dtb = dt_bias[j];
    const float* qkb = qk + (size_t) kh * 2 * DK;
    const size_t qs = (size_t) NK * 2 * DK;
    const float* cv = c + 2 * NK * DK + j * DV + col;
    float qn[NF], kn[NF];
    auto req = [&](int i) {
        const float* p = qkb + (size_t) min(i, t - 1) * qs;
#pragma unroll
        for (int u = 0; u < NF; ++u) {
            const int d = tid + TH * u;
            qn[u] = __ldg(p + d), kn[u] = __ldg(p + DK + d);
        }
    };
    auto put = [&](int slot, const float* a, const float* b) {
#pragma unroll
        for (int u = 0; u < NF; ++u) {
            const int d = tid + TH * u;
            q[slot][d] = a[u], k[slot][d] = b[u];
        }
    };
    auto scal = [&](int i) {
#pragma unroll
        for (int u = 0; u < NF; ++u) {
            const int d = tid + TH * u, r = i + d;
            if (r < t) {
                const float a = av[(size_t) r * ld + j] + dtb;
                const float g = Aj * (a > 20.f ? a : log1pf(__expf(a)));
                dec[(i >> 7) & 1][d] = __expf(g);
                bet[(i >> 7) & 1][d] = sigm(bv[(size_t) r * ld + j]);
            }
        }
    };
    req(0);
    put(0, qn, kn);
    req(1);
    put(1, qn, kn);
    req(2);
    scal(0);
    float vn = __ldg(cv);
    __syncthreads();
    float4 q4[KP / 4], n4[KP / 4];
#pragma unroll
    for (int u = 0; u < KP / 4; ++u) n4[u] = *(const float4*) &k[0][k0 + 4 * u];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        if (w == p) {
            float a = p ? cs[lane] : 0.f;
#pragma unroll
            for (int kk = 0; kk < KP; kk += 4) {
                a = fmaf(s[kk], n4[kk / 4].x, a);
                a = fmaf(s[kk + 1], n4[kk / 4].y, a);
                a = fmaf(s[kk + 2], n4[kk / 4].z, a);
                a = fmaf(s[kk + 3], n4[kk / 4].w, a);
            }
            cs[lane] = a;
        }
        __syncthreads();
    }
    int cur = 0, nxt = 1, arr = 2;
    for (int i = 0; i < t; ++i) {
        const float vv = vn, beta = bet[(i >> 7) & 1][i & 127], decay = dec[(i >> 7) & 1][i & 127];
        vn = __ldg(cv + (size_t) min(i + 1, t - 1) * C);
        float qa[NF], ka[NF];
#pragma unroll
        for (int u = 0; u < NF; ++u) qa[u] = qn[u], ka[u] = kn[u];
        req(i + 3);
        const float delta = (vv - decay * cs[lane]) * beta;
#pragma unroll
        for (int kk = 0; kk < KP; kk += 4) {
            const float4 k4 = n4[kk / 4];
            s[kk] = fmaf(s[kk], decay, k4.x * delta);
            s[kk + 1] = fmaf(s[kk + 1], decay, k4.y * delta);
            s[kk + 2] = fmaf(s[kk + 2], decay, k4.z * delta);
            s[kk + 3] = fmaf(s[kk + 3], decay, k4.w * delta);
        }
#pragma unroll
        for (int u = 0; u < KP / 4; ++u) q4[u] = *(const float4*) &q[cur][k0 + 4 * u], n4[u] = *(const float4*) &k[nxt][k0 + 4 * u];
        __syncthreads();  // both warps have read cs of the last row
#pragma unroll
        for (int p = 0; p < P; ++p) {
            if (w == p) {
                float out = p ? co[lane] : 0.f, skv = p ? cs[lane] : 0.f;
#pragma unroll
                for (int u = 0; u < KP / 4; ++u) {
                    const float qv[4] = {q4[u].x, q4[u].y, q4[u].z, q4[u].w}, nv[4] = {n4[u].x, n4[u].y, n4[u].z, n4[u].w};
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        out = fmaf(s[4 * u + v], qv[v], out);
                        skv = fmaf(s[4 * u + v], nv[v], skv);
                    }
                }
                cs[lane] = skv;
                if (p == P - 1) oraw[(size_t) i * NV * DV + j * DV + col] = out;
                else co[lane] = out;
            }
            if (p + 1 < P) __syncthreads();
        }
        put(arr, qa, ka);
        if (((i + 1) & 127) == 0) scal(i + 1);
        __syncthreads();
        const int x = cur;
        cur = nxt, nxt = arr, arr = x;
    }
#pragma unroll
    for (int kk = 0; kk < KP; ++kk) Sj[kk * DV] = s[kk];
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
    static const bool conv_rows = wm_on("WM_GDN_CONV");  // T017
    if (conv_rows && t >= 16) {
        gdn_conv_rows_k<8><<<dim3(C / 256, (t + 7) / 8), 256, 0, s>>>(raw, ld, conv_w, conv_state, sc.c, C, t);
        gdn_conv_state_k<<<C / 256, 256, 0, s>>>(raw, ld, conv_state, C, t);
    } else {
        gdn_conv_seq_k<<<C / 256, 256, 0, s>>>(raw, ld, conv_w, conv_state, sc.c, C, t);
    }
    gdn_qk_seq_k<<<dim3(t, nk), 128, 0, s>>>(sc.c, C, sc.qk, nk);
    // T015: WM_GDN_REC = 0 one warp per column set, 1 four (bitwise the same; default 1 on all architectures, S2P-2: +1.9% at
    // 32K on sm_61)
    static const int rec = [] { const char* e = getenv("WM_GDN_REC"); return e ? atoi(e) : 1; }();
    const int mode = t < 16 ? 0 : rec;
    const dim3 g(nv, DV / 32);
    if (mode == 1 && gdn_keep()) gdn_rec_keep_k<<<g, 64, 0, s>>>(sc.c, C, sc.qk, b, a, ld, A, dt_bias, S, sc.oraw, nk, nv, t);
    else if (mode == 1) gdn_rec_pipe_k<<<g, 128, 0, s>>>(sc.c, C, sc.qk, b, a, ld, A, dt_bias, S, sc.oraw, nk, nv, t);
    else gdn_rec_seq_k<<<g, 32, 0, s>>>(sc.c, C, sc.qk, b, a, ld, A, dt_bias, S, sc.oraw, nk, nv, t);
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

namespace {
// ---- T038: the recurrent core of a verify window of T = 1..8 rows in two launches (conv, recurrence) instead of 2 T. Every
// thread holds its v column of the state (128 values) in registers and applies the rows in gdn_rule_k's order: bitwise. The new
// state goes to the live buffers; the old one and each row's k, delta and decay go to the log, from which gdn_replay_k rebuilds
// the state after a partly accepted window (the same operations on the same values: bitwise too).
// Per-layer log of the pending window: hist [3 + T][C]: the conv inputs (old state, then the rows); k [T][NK][128]; d [T][NV][128];
// dc [T][NV]; S0: the state before the window.
struct WinLog { float *hist, *k, *d, *dc, *S0; };
// conv over the window's rows, its new state in place, hist for the replay
template <int T>
__global__ void __launch_bounds__(256) gdn_wconv_k(const float* __restrict__ raw, int ld, const float* __restrict__ w, float* __restrict__ st, float* __restrict__ c,
                                                   float* __restrict__ hist, int C) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const float4 wv = __ldg((const float4*) (w + 4 * ch));
    float r[3 + T];
#pragma unroll
    for (int i = 0; i < 3; ++i) r[i] = st[i * C + ch];
#pragma unroll
    for (int i = 0; i < T; ++i) r[3 + i] = __ldg(raw + (size_t) i * ld + ch);
#pragma unroll
    for (int i = 0; i < T; ++i) {
        const float v = wv.x * r[i] + wv.y * r[i + 1] + wv.z * r[i + 2] + wv.w * r[i + 3];
        c[(size_t) i * C + ch] = v * sigm(v);
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) st[i * C + ch] = r[T + i];
    if (T > 1)
#pragma unroll
        for (int i = 0; i < 3 + T; ++i) hist[(size_t) i * C + ch] = r[i];
}
struct Tri { float4 k, q, n; };
// One CTA per V head; thread = v column, its state column in registers. PF: shared-memory operands fetched PF groups of four ahead.
template <int T, int PF>
__global__ void __launch_bounds__(128) gdn_win_k(const float* __restrict__ c, int ld, const float* __restrict__ z, const float* __restrict__ bv,
                                                 const float* __restrict__ av, const float* __restrict__ A, const float* __restrict__ dt_bias, const float* __restrict__ norm,
                                                 float* __restrict__ S, float* __restrict__ o, int ldo, float eps, int NK, int NV, WinLog lg) {
    __shared__ __align__(16) float q[T][DK], k[T][DK];
    __shared__ float dec[T], bet[T], sh[2][T][4];
    const int t = threadIdx.x, lane = t & 31, wp = t >> 5, j = blockIdx.x, kh = j % NK, C = DK * 2 * NK + DV * NV;
    float* Sj = S + (size_t) j * DK * DV + t;
    float s[DK], qv[T], kv[T], vv[T];
#pragma unroll
    for (int kk = 0; kk < DK; ++kk) s[kk] = Sj[kk * DV];
#pragma unroll
    for (int i = 0; i < T; ++i) {
        const float* cr = c + (size_t) i * C;
        qv[i] = __ldg(cr + kh * DK + t), kv[i] = __ldg(cr + NK * DK + kh * DK + t), vv[i] = __ldg(cr + 2 * NK * DK + j * DV + t);
    }
    if (t < T) {
        const float a = av[(size_t) t * ld + j] + dt_bias[j];
        const float g = A[j] * (a > 20.f ? a : log1pf(__expf(a)));
        const float dy = __expf(g);
        dec[t] = dy;
        bet[t] = sigm(bv[(size_t) t * ld + j]);
        if (T > 1) lg.dc[t * NV + j] = dy;
    }
    auto wsum = [&](float v) {
#pragma unroll
        for (int x = 16; x > 0; x >>= 1) v += __shfl_xor_sync(0xffffffffu, v, x);
        return v;
    };
#pragma unroll
    for (int i = 0; i < T; ++i) {
        const float a = wsum(qv[i] * qv[i]), b = wsum(kv[i] * kv[i]);
        if (lane == 0) sh[0][i][wp] = a, sh[1][i][wp] = b;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < T; ++i) {
        q[i][t] = qv[i] * rsqrtf(sh[0][i][0] + sh[0][i][1] + sh[0][i][2] + sh[0][i][3] + 1e-6f) * rsqrtf((float) DK);
        const float kn = kv[i] * rsqrtf(sh[1][i][0] + sh[1][i][1] + sh[1][i][2] + sh[1][i][3] + 1e-6f);
        k[i][t] = kn;
        if (T > 1 && j < NK) lg.k[((size_t) i * NK + kh) * DK + t] = kn;
    }
    __syncthreads();
    if (T > 1) {
        float* S0 = lg.S0 + (size_t) j * DK * DV + t;
#pragma unroll
        for (int kk = 0; kk < DK; ++kk) S0[kk * DV] = s[kk];
    }
    float skv = 0.f, out[T];
#pragma unroll
    for (int kk = 0; kk < DK; kk += 8) {
        const float4 n = *(const float4*) &k[0][kk], m = *(const float4*) &k[0][kk + 4];
        skv = fmaf(s[kk], n.x, skv); skv = fmaf(s[kk + 1], n.y, skv); skv = fmaf(s[kk + 2], n.z, skv); skv = fmaf(s[kk + 3], n.w, skv);
        skv = fmaf(s[kk + 4], m.x, skv); skv = fmaf(s[kk + 5], m.y, skv); skv = fmaf(s[kk + 6], m.z, skv); skv = fmaf(s[kk + 7], m.w, skv);
    }
#pragma unroll 1   // unrolled, 3 to 6 rows spill registers
    for (int i = 0; i < T; ++i) {
        const float decay = dec[i], delta = (vv[i] - decay * skv) * bet[i];
        if (T > 1) lg.d[((size_t) i * NV + j) * DV + t] = delta;
        float ov = 0.f;
        skv = 0.f;
        const int nx = i + 1 < T ? i + 1 : i;   // the last row's s . k is not used
        auto get = [&](int g) { Tri r; r.k = *(const float4*) &k[i][4 * g], r.q = *(const float4*) &q[i][4 * g], r.n = *(const float4*) &k[nx][4 * g]; return r; };
        Tri b[PF + 1];
#pragma unroll
        for (int g = 0; g < PF; ++g) b[g] = get(g);
#pragma unroll
        for (int g = 0; g < DK / 4; ++g) {
            if (g + PF < DK / 4) b[PF] = get(g + PF);
            const float kq[4] = {b[0].k.x, b[0].k.y, b[0].k.z, b[0].k.w}, qq[4] = {b[0].q.x, b[0].q.y, b[0].q.z, b[0].q.w}, nq[4] = {b[0].n.x, b[0].n.y, b[0].n.z, b[0].n.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float v = fmaf(s[4 * g + e], decay, kq[e] * delta);
                s[4 * g + e] = v;
                ov = fmaf(v, qq[e], ov);
                if (T > 1) skv = fmaf(v, nq[e], skv);
            }
#pragma unroll
            for (int p = 0; p < PF; ++p) b[p] = b[p + 1];
        }
        out[i] = ov;
    }
#pragma unroll
    for (int kk = 0; kk < DK; ++kk) Sj[kk * DV] = s[kk];
#pragma unroll
    for (int i = 0; i < T; ++i) { const float v = wsum(out[i] * out[i]); if (lane == 0) sh[0][i][wp] = v; }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < T; ++i) {
        const float ms = (sh[0][i][0] + sh[0][i][1] + sh[0][i][2] + sh[0][i][3]) / (float) DV;
        o[(size_t) i * ldo + j * DV + t] = out[i] * rsqrtf(ms + eps) * norm[t] * sigm(z[(size_t) i * ld + j * DV + t]);
    }
}
// the state after the first `keep` rows of the logged window
template <int KP>
__global__ void __launch_bounds__(128) gdn_replay_k(float* __restrict__ S, float* __restrict__ cst, int NK, int NV, WinLog lg) {
    __shared__ float k[KP][DK];
    const int j = blockIdx.x, kh = j % NK, t = threadIdx.x, C = DK * 2 * NK + DV * NV;
    const float* S0 = lg.S0 + (size_t) j * DK * DV + t;
    float s[DK], d[KP], dc[KP];
#pragma unroll
    for (int kk = 0; kk < DK; ++kk) s[kk] = __ldg(S0 + kk * DV);
#pragma unroll
    for (int i = 0; i < KP; ++i) d[i] = __ldg(lg.d + ((size_t) i * NV + j) * DV + t), dc[i] = __ldg(lg.dc + i * NV + j), k[i][t] = __ldg(lg.k + ((size_t) i * NK + kh) * DK + t);
    for (int ch = j * 128 + t; ch < C; ch += NV * 128)
#pragma unroll
        for (int i = 0; i < 3; ++i) cst[i * C + ch] = __ldg(lg.hist + (size_t) (KP + i) * C + ch);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < KP; ++i)
#pragma unroll
        for (int kk = 0; kk < DK; ++kk) s[kk] = fmaf(s[kk], dc[i], k[i][kk] * d[i]);
#pragma unroll
    for (int kk = 0; kk < DK; ++kk) S[(size_t) j * DK * DV + kk * DV + t] = s[kk];
}
}  // namespace

// The window's rows at stride ld in the packed projection (raw at 0, z / b / a at their offsets), o at stride ldo; c [t][C] scratch.
extern "C" int wm_gdn_window(const float* p, int ld, int zo, int bo, int ao, const float* conv_w, float* conv, float* c, const float* A, const float* dt_bias, const float* norm,
                             float* S, float* o, int ldo, float eps, int nk, int nv, int t, float* hist, float* lk, float* ld_, float* ldc, float* S0, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    const int C = DK * 2 * nk + DV * nv;
    if (nv % nk || C % 256 || (t > 1 && !S0)) return 1;
    const WinLog lg{hist, lk, ld_, ldc, S0};
#define GW(T) case T:                                                                                                                       \
        gdn_wconv_k<T><<<C / 256, 256, 0, s>>>(p, ld, conv_w, conv, c, hist, C);                                                              \
        gdn_win_k<T, 1><<<nv, 128, 0, s>>>(c, ld, p + zo, p + bo, p + ao, A, dt_bias, norm, S, o, ldo, eps, nk, nv, lg);                       \
        break;
    switch (t) { GW(1) GW(2) GW(3) GW(4) GW(5) GW(6) GW(7) GW(8) default: return 1; }
#undef GW
    return (int) cudaGetLastError();
}
// Live state <- the state after the first `keep` rows of the logged window.
extern "C" int wm_gdn_replay(float* S, float* conv, int nk, int nv, int keep, float* hist, float* lk, float* ld_, float* ldc, float* S0, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    const WinLog lg{hist, lk, ld_, ldc, S0};
#define GR(K) case K: gdn_replay_k<K><<<nv, 128, 0, s>>>(S, conv, nk, nv, lg); break;
    switch (keep) { GR(1) GR(2) GR(3) GR(4) GR(5) GR(6) GR(7) default: return 1; }
#undef GR
    return (int) cudaGetLastError();
}
