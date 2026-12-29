// UR5K-63: the recurrence over a chunk on cards without tensor cores, `gdp_seq_k` with the same arithmetic and the same bits. A block has eight of a head's rows, two a warp, and fetches each
// token's four vectors once for all of them. With one warp a block every warp read them from the L2 cache for itself, 32 times in all, and held so much of them that only 8 fitted an SM:
// they waited for memory half of the time. All 96 blocks of a launch have to be there at once, also when `fetch_k` has an SM for itself: hence six for each. In nemo.cu's namespace.
#pragma once
constexpr int TK = 2;   // tokens a step
struct Seq { float4 x[2][TK][4][2][16], a[2][TK][3]; float v[2][TK][3][8]; };   // [turn][token][vector][4 columns: even ones, odd ones]; `aux`; [value][row]
__global__ void __launch_bounds__(128, 6) gdp_seq4_k(const float* __restrict__ u, int ld, const float* __restrict__ aux, float* __restrict__ bank, const int* __restrict__ step, float* __restrict__ o, int nh, int t) {
    __shared__ Seq sh;
    const int h = blockIdx.x, id = threadIdx.x, lane = id & 31, wid = id >> 5, pos = lane & 15, q8 = 2 * wid + (lane >> 4), r = blockIdx.y * 8 + q8;
    const size_t at0 = ((size_t) h * DV + r) * DK + 8 * pos;
    float m[8];
    {
        const float4* sp = (const float4*) (bank + step[2] * ((size_t) nh * DV * DK) + at0);
        const float4 m0 = sp[0], m1 = sp[1];
        m[0] = m0.x, m[1] = m0.y, m[2] = m0.z, m[3] = m0.w, m[4] = m1.x, m[5] = m1.y, m[6] = m1.z, m[7] = m1.w;
    }
    // TK tokens a step: a warp fetches one of their vectors, some threads the scalars and the rows' values too. Pointers run along: multiplying addresses out took a tenth of the instructions
    float4 y[TK], ya;
    float yv;
    const bool isa = id < 3 * TK, isv = id >= 128 - 24 * TK;
    const int vi = id - (128 - 24 * TK);
    const float *xp = u + ((wid + 1 & 3) * nh + h) * DK + 4 * lane, *ap = aux + ((size_t) (isa ? id / 3 : 0) * nh + h) * AUX + 4 * (id % 3);
    const float* vp = u + (size_t) (isv ? vi / 24 : 0) * ld + (4 * nh * DK + h * DV + blockIdx.y * 8) + (isv ? (vi / 8 % 3) * nh * DV + (vi & 7) : 0);
    const int tv = isv ? vi / 24 : 0, ta = isa ? id / 3 : 0;
    auto ask = [&](int left) {   // left: tokens there are from here on
#pragma unroll
        for (int e = 0; e < TK; ++e) {
            if (e < left) y[e] = *(const float4*) xp;
            xp += ld;
        }
        if (isa && ta < left) ya = *(const float4*) ap;
        if (isv && tv < left) yv = *vp;
        ap += TK * nh * AUX, vp += TK * ld;
    };
    auto give = [&](int n) {
#pragma unroll
        for (int e = 0; e < TK; ++e) sh.x[n][e][wid][lane & 1][lane >> 1] = y[e];
        if (isa) sh.a[n][0][id] = ya;
        if (isv) sh.v[n][0][0][vi] = yv;
    };
    const bool u2 = lane & 2, u1 = lane & 1;
    float* op = o + h * DV + r;
    auto row = [&](int n, int k) {
        const float4 a0 = sh.a[n][k][0], a1 = sh.a[n][k][1], a2 = sh.a[n][k][2];
        float s[4], x[4][8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 p = sh.x[n][k][j][0][pos], q = sh.x[n][k][j][1][pos];
            s[j] = fmaf(m[0], p.x, fmaf(m[1], p.y, fmaf(m[2], p.z, m[3] * p.w))) + fmaf(m[4], q.x, fmaf(m[5], q.y, fmaf(m[6], q.z, m[7] * q.w)));
            x[j][0] = p.x, x[j][1] = p.y, x[j][2] = p.z, x[j][3] = p.w, x[j][4] = q.x, x[j][5] = q.y, x[j][6] = q.z, x[j][7] = q.w;
        }
        // sums over the row's 16 lanes: each lane ends up with one of the four, then they are handed round
        const float k0 = (u2 ? s[2] : s[0]) + __shfl_xor_sync(0xffffffffu, u2 ? s[0] : s[2], 2), k1 = (u2 ? s[3] : s[1]) + __shfl_xor_sync(0xffffffffu, u2 ? s[1] : s[3], 2);
        float w = (u1 ? k1 : k0) + __shfl_xor_sync(0xffffffffu, u1 ? k0 : k1, 1);
        w += __shfl_xor_sync(0xffffffffu, w, 4);
        w += __shfl_xor_sync(0xffffffffu, w, 8);
        w *= a0.x;
        const float w1 = __shfl_xor_sync(0xffffffffu, w, 1), lo = u1 ? w1 : w, hi = u1 ? w : w1;
        const float lo2 = __shfl_xor_sync(0xffffffffu, lo, 2), hi2 = __shfl_xor_sync(0xffffffffu, hi, 2);
        const float e0 = u2 ? lo2 : lo, e1 = u2 ? hi2 : hi, e2 = u2 ? lo : lo2, e3 = u2 ? hi : hi2;
        const float c0 = (sh.v[n][k][0][q8] - e0) * a0.y;
        const float c1 = (sh.v[n][k][1][q8] - fmaf(c0, a1.x, e1)) * a0.z;
        const float c2 = (sh.v[n][k][2][q8] - fmaf(c0, a1.y, fmaf(c1, a1.z, e2))) * a0.w;
        if (pos == 0) *op = bf(fmaf(c0, a1.w, fmaf(c1, a2.x, fmaf(c2, a2.y, e3))) * 0.08838834764831845f);
#pragma unroll
        for (int c = 0; c < 8; ++c) m[c] = fmaf(c0, x[0][c], fmaf(c1, x[1][c], fmaf(c2, x[2][c], m[c] * a0.x)));
        op += nh * DV;
    };
    ask(t), give(0), ask(t - TK);
    __syncthreads();
#pragma unroll 1
    for (int i = 0; i < t; i += TK) {
        const int n = i / TK & 1;
#pragma unroll
        for (int k = 0; k < TK; ++k) {
            if (k == 1 && i + TK < t) give(n ^ 1);
            if (k == 1) ask(t - i - 2 * TK);
            if (i + k < t) row(n, k);
        }
        __syncthreads();
    }
    float4* p = (float4*) (bank + at0);
    p[0] = make_float4(m[0], m[1], m[2], m[3]), p[1] = make_float4(m[4], m[5], m[6], m[7]);
}
