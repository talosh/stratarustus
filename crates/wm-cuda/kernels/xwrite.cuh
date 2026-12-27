// The last step of a mixer or a feed-forward of NemoChonk: the card's addend and the other one's, into the streams, and what the next products read. Used by a kernel of its own
// (`xwrite_k`, nemo.cu) and by blocks of the product that makes the addend (`mulx_k`, nemo_chunk.cu).
#pragma once
#include "in8.cuh"
#include "xpack.cuh"
__device__ __forceinline__ float xbf(float x) {   // to BF16
    const uint32_t b = __float_as_uint(x);
    return __uint_as_float((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}
__device__ __forceinline__ float xwarp(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// A kernel's wait for a step of another stream: `at` holds the window's number * 64 + call once it is done
struct Gate {
    const int *at, *step;
    int call;
};
__device__ __forceinline__ void through(const Gate& g, int* late) {
    if (!g.at) return;
    const int want = g.step[1] * 64 + g.call;
    for (int n = 1; *(const volatile int*) g.at != want; ++n)
        if ((n & 4095) == 0 && (n >= XTRIES || *(volatile int*) late)) {
            *late = 1;
            break;
        }
    __threadfence();
}
// BF16 values as floats have 16 bits to spare: a product can write the number of the window and the call into each (`nemo_mul8`), and whoever waits for them sees which are there
__device__ __forceinline__ uint32_t tag(const int* step, int call) { return ((uint32_t) (step[1] * 64 + call) & 0x7fffu) | 0x8000u; }
// four values behind a gate; one with `step` but not `at`: they carry tags
__device__ __forceinline__ float4 gated(const float* p, const Gate& g, int* late) {
    int4 v = xload4(p);
    if (g.step && !g.at) {
        const uint32_t w = tag(g.step, g.call);
        for (int n = 1; (((uint32_t) v.x ^ w) | ((uint32_t) v.y ^ w) | ((uint32_t) v.z ^ w) | ((uint32_t) v.w ^ w)) & 0xffffu; ++n) {
            if ((n & 4095) == 0 && (n >= XTRIES || *(volatile int*) late)) {
                *late = 1;
                break;
            }
            v = xload4(p);
        }
        v.x &= 0xffff0000, v.y &= 0xffff0000, v.z &= 0xffff0000, v.w &= 0xffff0000;
    }
    return make_float4(__int_as_float(v.x), __int_as_float(v.y), __int_as_float(v.z), __int_as_float(v.w));
}
// What the next product reads, as read_k makes it
struct Next {
    const float *w, *norm;
    float* y;
    uint32_t* p;
};
// What one row's block does (384 threads). v = bf(own addend + the other card's); streams[r] = streams[r] keep[r] + write[r] (u + v), u may be null; what follows reads the streams at
// once (NM73): N inputs. Whatever else a thread needs it fetches while the other card's part is on its way. The own addend: `own`: packed, each eight values as soon as they carry
// `mark` (NM106), else at `part`; X = false: `part` has the sums (swap_k). sh [12 max(N, 1)]: shared memory.
template <int N, bool X>
__device__ __forceinline__ void xwrite_row(int row, float* sh, float* __restrict__ h, const float* __restrict__ part, const int4* own, int4* tx, const int4* rx, int* late, int mark,
                                           const float* __restrict__ u, const float* __restrict__ keep, const float* __restrict__ wr, Next n0, Next n1, int t, float eps, Gate gate) {
    constexpr int M = N ? N : 1, H = 3072, S = 3;
    const int i0 = threadIdx.x, j = row * 384 + i0;
    int4 mine = make_int4(0, 0, 0, 0);
    if (X && !own) mine = xsend(part + 8 * j, tx + j, mark);
    const Next to[2] = {n0, n1};
    float4* p = (float4*) (h + (size_t) row * S * H + 8 * i0);
    float4 v[S][2], add[2], c[M][2];
    float k0[S], k1[S], w[M][S];
#pragma unroll
    for (int r = 0; r < S; ++r) {
        v[r][0] = p[r * (H / 4)], v[r][1] = p[r * (H / 4) + 1], k0[r] = keep[r], k1[r] = wr[r];
#pragma unroll
        for (int n = 0; n < N; ++n) w[n][r] = to[n].w[r];
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
#pragma unroll
        for (int n = 0; n < N; ++n) c[n][q] = ((const float4*) (to[n].norm + 8 * i0))[q];
    }
    float d[8], s[S][8];
    if (X && own) {
        mine = xawait(own + j, mark, late);
        __syncwarp();   // so that the warp's 512 bytes go in one store
        __asm__ volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(tx + j), "r"(mine.x), "r"(mine.y), "r"(mine.z), "r"(mine.w));
    }
    if (X) xsums(mine, rx + j, mark, late, d);
    else
#pragma unroll
        for (int i = 0; i < 8; ++i) d[i] = part[8 * j + i];
    through(gate, late);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        add[q] = u ? gated(u + 8 * j + 4 * q, gate, late) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        float* e = d + 4 * q;
        e[0] = xbf(e[0]) + add[q].x, e[1] = xbf(e[1]) + add[q].y, e[2] = xbf(e[2]) + add[q].z, e[3] = xbf(e[3]) + add[q].w;
#pragma unroll
        for (int r = 0; r < S; ++r) {
            float* o = s[r] + 4 * q;
            const float4 a = v[r][q];
            o[0] = fmaf(a.x, k0[r], k1[r] * e[0]), o[1] = fmaf(a.y, k0[r], k1[r] * e[1]), o[2] = fmaf(a.z, k0[r], k1[r] * e[2]), o[3] = fmaf(a.w, k0[r], k1[r] * e[3]);
            p[r * (H / 4) + q] = make_float4(o[0], o[1], o[2], o[3]);
        }
    }
    if (!N) return;
    float x[M][8];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        float q = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) x[n][i] = xbf(fmaf(s[0][i], w[n][0], fmaf(s[1][i], w[n][1], s[2][i] * w[n][2]))), q += x[n][i] * x[n][i];
        q = xwarp(q);
        if ((i0 & 31) == 0) sh[(i0 >> 5) * M + n] = q;
    }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < N; ++n) {
        float q = 0.f, o[8];
#pragma unroll
        for (int i = 0; i < 12; ++i) q += sh[i * M + n];
        const float inv = rsqrtf(q / H + eps);
        const float k[8] = {c[n][0].x, c[n][0].y, c[n][0].z, c[n][0].w, c[n][1].x, c[n][1].y, c[n][1].z, c[n][1].w};
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = xbf(x[n][i] * inv * k[i]);
        if (to[n].y) {
            float4* y = (float4*) (to[n].y + 8 * j);
            y[0] = make_float4(o[0], o[1], o[2], o[3]), y[1] = make_float4(o[4], o[5], o[6], o[7]);
        }
        if (to[n].p) in8_put<8>(to[n].p, in8_sums(to[n].p, H, t), H, row, i0 / 4, o);
    }
}
