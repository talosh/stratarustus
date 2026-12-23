// T098: the GDN recurrence with other warp counts and orders. Included by fill_bench.cu only.
#pragma once
#if FPART == 3
// T098: gdn_rec_pipe_k with the two running sums one step apart. Row i needs only s . k (its delta); s . q is an output. Warp 0
// updates its part of the state and extends s . k(i + 1) in one loop, the next warps follow; each warp extends s . q(i) one
// step after its s . k, the last one while the next row begins. Every term is still added in gdn_rec_seq_k's order: bitwise.
template <int P>
__global__ void __launch_bounds__(32 * P) gdn_rec_st_k(const float* __restrict__ c, int C, const float* __restrict__ qk, const float* __restrict__ bv,
                                                       const float* __restrict__ av, int ld, const float* __restrict__ A, const float* __restrict__ dt_bias,
                                                       float* __restrict__ S, float* __restrict__ oraw, int NK, int NV, int t) {
    constexpr int KP = DK / P, TH = 32 * P, NF = TH >= DK ? 1 : DK / TH;
    __shared__ __align__(16) float q[3][DK], k[3][DK];  // rows i - 1 (q; then row i + 2 arrives in its place), i, i + 1
    __shared__ float dec[2][128], bet[2][128], cs[2][32], co[32];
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
            if (d < DK) qn[u] = __ldg(p + d), kn[u] = __ldg(p + DK + d);
        }
    };
    auto put = [&](int slot) {
#pragma unroll
        for (int u = 0; u < NF; ++u) {
            const int d = tid + TH * u;
            if (d < DK) q[slot][d] = qn[u], k[slot][d] = kn[u];
        }
    };
    auto scal = [&](int i) {
#pragma unroll
        for (int u = 0; u < NF; ++u) {
            const int d = tid + TH * u, r = i + d;
            if (d < 128 && r < t) {
                const float a = av[(size_t) r * ld + j] + dtb;
                const float g = Aj * (a > 20.f ? a : log1pf(__expf(a)));
                dec[(i >> 7) & 1][d] = __expf(g);
                bet[(i >> 7) & 1][d] = sigm(bv[(size_t) r * ld + j]);
            }
        }
    };
    auto chain = [&](float a, const float4* v) {
#pragma unroll
        for (int kk = 0; kk < KP; kk += 4) {
            const float4 n = v[kk / 4];
            a = fmaf(s[kk], n.x, a);
            a = fmaf(s[kk + 1], n.y, a);
            a = fmaf(s[kk + 2], n.z, a);
            a = fmaf(s[kk + 3], n.w, a);
        }
        return a;
    };
    req(0);
    put(0);
    req(1);
    put(1);
    req(2);
    scal(0);
    float vn = __ldg(cv);
    __syncthreads();
#pragma unroll
    for (int p = 0; p < P; ++p) {
        if (w == p) cs[0][lane] = chain(p ? cs[0][lane] : 0.f, (const float4*) &k[0][k0]);
        __syncthreads();
    }
    int cur = 0, nxt = 1, arr = 2;
    float4 q4[KP / 4], n4[KP / 4];
    for (int i = 0; i < t; ++i) {
        const int ci = i & 1;
        const float vv = vn, beta = bet[(i >> 7) & 1][i & 127], decay = dec[(i >> 7) & 1][i & 127];
        vn = __ldg(cv + (size_t) min(i + 1, t - 1) * C);
        const float delta = (vv - decay * cs[ci][lane]) * beta;
        if (w == P - 1) {  // the last part of row i - 1's output, from the state it still holds, with the update
            float o = co[lane];
#pragma unroll
            for (int kk = 0; kk < KP; kk += 4) {
                const float4 kc = *(const float4*) &k[cur][k0 + kk];
                const float kv[4] = {kc.x, kc.y, kc.z, kc.w}, qv[4] = {q4[kk / 4].x, q4[kk / 4].y, q4[kk / 4].z, q4[kk / 4].w};
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    o = fmaf(s[kk + v], qv[v], o);
                    s[kk + v] = fmaf(s[kk + v], decay, kv[v] * delta);
                }
            }
            if (i > 0) oraw[(size_t) (i - 1) * NV * DV + j * DV + col] = o;
        } else if (w == 0) {
            float a = 0.f;
#pragma unroll
            for (int kk = 0; kk < KP; kk += 4) {
                const float4 kc = *(const float4*) &k[cur][k0 + kk], nx = *(const float4*) &k[nxt][k0 + kk];
                const float kv[4] = {kc.x, kc.y, kc.z, kc.w}, nv[4] = {nx.x, nx.y, nx.z, nx.w};
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    s[kk + v] = fmaf(s[kk + v], decay, kv[v] * delta);
                    a = fmaf(s[kk + v], nv[v], a);
                }
            }
            cs[ci ^ 1][lane] = a;
        } else {
#pragma unroll
            for (int kk = 0; kk < KP; kk += 4) {
                const float4 kc = *(const float4*) &k[cur][k0 + kk];
                s[kk] = fmaf(s[kk], decay, kc.x * delta);
                s[kk + 1] = fmaf(s[kk + 1], decay, kc.y * delta);
                s[kk + 2] = fmaf(s[kk + 2], decay, kc.z * delta);
                s[kk + 3] = fmaf(s[kk + 3], decay, kc.w * delta);
            }
        }
#pragma unroll
        for (int u = 0; u < KP / 4; ++u) q4[u] = *(const float4*) &q[cur][k0 + 4 * u], n4[u] = *(const float4*) &k[nxt][k0 + 4 * u];
        __syncthreads();  // row i - 1 is done with
        put(arr);
        req(i + 3);
        if (((i + 1) & 127) == 0) scal(i + 1);
#pragma unroll
        for (int p = 1; p < P; ++p) {
            if (w == p) cs[ci ^ 1][lane] = chain(cs[ci ^ 1][lane], n4);
            else if (w == p - 1) co[lane] = chain(p > 1 ? co[lane] : 0.f, q4);
            __syncthreads();
        }
        const int x = cur;
        cur = nxt, nxt = arr, arr = x;
    }
    if (w == P - 1) oraw[(size_t) (t - 1) * NV * DV + j * DV + col] = chain(co[lane], q4);
#pragma unroll
    for (int kk = 0; kk < KP; ++kk) Sj[kk * DV] = s[kk];
}
// gdn_rec_pipe_k as it is, with P warps per column set (T015: P = 4)
template <int P>
__global__ void __launch_bounds__(32 * P) gdn_rec_p_k(const float* __restrict__ c, int C, const float* __restrict__ qk, const float* __restrict__ bv,
                                                      const float* __restrict__ av, int ld, const float* __restrict__ A, const float* __restrict__ dt_bias,
                                                      float* __restrict__ S, float* __restrict__ oraw, int NK, int NV, int t) {
    constexpr int KP = DK / P, TH = 32 * P, NF = TH >= DK ? 1 : DK / TH;
    __shared__ __align__(16) float q[3][DK], k[3][DK];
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
            if (d < DK) qn[u] = __ldg(p + d), kn[u] = __ldg(p + DK + d);
        }
    };
    auto put = [&](int slot, const float* a, const float* b) {
#pragma unroll
        for (int u = 0; u < NF; ++u) {
            const int d = tid + TH * u;
            if (d < DK) q[slot][d] = a[u], k[slot][d] = b[u];
        }
    };
    auto scal = [&](int i) {
#pragma unroll
        for (int u = 0; u < NF; ++u) {
            const int d = tid + TH * u, r = i + d;
            if (d < 128 && r < t) {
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
        float qa[NF], ka[NF];
#pragma unroll
        for (int u = 0; u < NF; ++u) qa[u] = qn[u], ka[u] = kn[u];
        req(i + 3);
        const float delta = (vv - decay * cs[lane]) * beta;
        if (i > 0 && w == 0) oraw[(size_t) (i - 1) * NV * DV + j * DV + col] = co[lane];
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
        __syncthreads();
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
        put(arr, qa, ka);
        if (((i + 1) & 127) == 0) scal(i + 1);
        __syncthreads();
        const int x = cur;
        cur = nxt, nxt = arr, arr = x;
    }
    if (w == 0) oraw[(size_t) (t - 1) * NV * DV + j * DV + col] = co[lane];
#pragma unroll
    for (int kk = 0; kk < KP; ++kk) Sj[kk * DV] = s[kk];
}
// The same with KEEP: the update takes k(i) from the registers that extended s . k(i) one row earlier instead of reading it from
// shared memory again (a third of the loads); NB: no barrier between the update and the sums (cs alternates between two rows);
// the last warp stores the output itself.
template <int P, bool KEEP, bool NB>
__global__ void __launch_bounds__(32 * P) gdn_rec_kp_k(const float* __restrict__ c, int C, const float* __restrict__ qk, const float* __restrict__ bv,
                                                       const float* __restrict__ av, int ld, const float* __restrict__ A, const float* __restrict__ dt_bias,
                                                       float* __restrict__ S, float* __restrict__ oraw, int NK, int NV, int t) {
    constexpr int KP = DK / P, TH = 32 * P, NF = TH >= DK ? 1 : DK / TH;
    __shared__ __align__(16) float q[3][DK], k[3][DK];  // rows i, i + 1 in use, i + 2 arriving
    __shared__ float dec[2][128], bet[2][128], cs[2][32], co[32];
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
            if (d < DK) qn[u] = __ldg(p + d), kn[u] = __ldg(p + DK + d);
        }
    };
    auto put = [&](int slot, const float* a, const float* b) {
#pragma unroll
        for (int u = 0; u < NF; ++u) {
            const int d = tid + TH * u;
            if (d < DK) q[slot][d] = a[u], k[slot][d] = b[u];
        }
    };
    auto scal = [&](int i) {
#pragma unroll
        for (int u = 0; u < NF; ++u) {
            const int d = tid + TH * u, r = i + d;
            if (d < 128 && r < t) {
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
            float a = p ? cs[0][lane] : 0.f;
#pragma unroll
            for (int kk = 0; kk < KP; kk += 4) {
                a = fmaf(s[kk], n4[kk / 4].x, a);
                a = fmaf(s[kk + 1], n4[kk / 4].y, a);
                a = fmaf(s[kk + 2], n4[kk / 4].z, a);
                a = fmaf(s[kk + 3], n4[kk / 4].w, a);
            }
            cs[0][lane] = a;
        }
        __syncthreads();
    }
    int cur = 0, nxt = 1, arr = 2;
    for (int i = 0; i < t; ++i) {
        const int ci = NB ? i & 1 : 0, cn = NB ? ci ^ 1 : 0;
        const float vv = vn, beta = bet[(i >> 7) & 1][i & 127], decay = dec[(i >> 7) & 1][i & 127];
        vn = __ldg(cv + (size_t) min(i + 1, t - 1) * C);
        float qa[NF], ka[NF];
#pragma unroll
        for (int u = 0; u < NF; ++u) qa[u] = qn[u], ka[u] = kn[u];
        req(i + 3);
        const float delta = (vv - decay * cs[ci][lane]) * beta;
#pragma unroll
        for (int kk = 0; kk < KP; kk += 4) {
            const float4 k4 = KEEP ? n4[kk / 4] : *(const float4*) &k[cur][k0 + kk];
            s[kk] = fmaf(s[kk], decay, k4.x * delta);
            s[kk + 1] = fmaf(s[kk + 1], decay, k4.y * delta);
            s[kk + 2] = fmaf(s[kk + 2], decay, k4.z * delta);
            s[kk + 3] = fmaf(s[kk + 3], decay, k4.w * delta);
        }
#pragma unroll
        for (int u = 0; u < KP / 4; ++u) q4[u] = *(const float4*) &q[cur][k0 + 4 * u], n4[u] = *(const float4*) &k[nxt][k0 + 4 * u];
        if (!NB) __syncthreads();
#pragma unroll
        for (int p = 0; p < P; ++p) {
            if (w == p) {
                float out = p ? co[lane] : 0.f, skv = p ? cs[cn][lane] : 0.f;
#pragma unroll
                for (int u = 0; u < KP / 4; ++u) {
                    const float qv[4] = {q4[u].x, q4[u].y, q4[u].z, q4[u].w}, nv[4] = {n4[u].x, n4[u].y, n4[u].z, n4[u].w};
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        out = fmaf(s[4 * u + v], qv[v], out);
                        skv = fmaf(s[4 * u + v], nv[v], skv);
                    }
                }
                cs[cn][lane] = skv;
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
#endif
