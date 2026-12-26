// The index scores of 32 rows on the tensor cores (NM55). Keys and queries hold BF16 values, which fit f16 once scaled: the sums are of exact products, as iscore_k's.
// A dot product does not care about the order of its columns: lane 4 g + q takes the columns 32 q .. 32 q + 31 of its keys, 2 of them a step, so it reads whole uint4s.
// q [32][IH][128] to f16, each query by its power of two: o[query / 8][step][lane], the lane's (32 q + 2 step, g), (.. + 1, g)
__global__ void __launch_bounds__(128) qrows_k(const float* __restrict__ q, uint32_t* __restrict__ o, int* __restrict__ ex) {
    __shared__ float sh[4];
    const int r = blockIdx.x, l = threadIdx.x;
    float v = q[(size_t) r * ID + l], m = fabsf(v);
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
    if ((l & 31) == 0) sh[l >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    const int e = m > 0.f ? (int) (__float_as_uint(m) >> 23) - 127 : 0;
    v *= pow2(14 - e);
    const float n = __shfl_xor_sync(0xffffffffu, v, 1);
    if (l & 1) return;
    const uint32_t h = (uint32_t) __half_as_ushort(__float2half_rn(v)) | (uint32_t) __half_as_ushort(__float2half_rn(n)) << 16;
    o[((size_t) (r >> 3) * 16 + ((l & 31) >> 1)) * 32 + (l >> 5) + (r & 7) * 4] = h;
    if (l == 0) ex[r] = e - 14;
}
// two BF16 values to f16 times 2^KS; below 2^-(14 + KS) they become 0; the caller vouches for |v| < 2^(16 - KS)
constexpr int KS = 11;
__device__ __forceinline__ uint32_t keys2(uint32_t w) {
    constexpr uint32_t H = 0x80008000u, B = (uint32_t) (127 - 15 - KS) << 7;
    const uint32_t r = (w | H) - (B | B << 16), g = r & H;
    return ((r & (g - (g >> 15))) << 3) | (w & H);
}
// M: tiles of two rows; SP: panels of 16 keys a warp
template <int M, int SP>
__global__ void __launch_bounds__(256) iscore_tc_k(const uint32_t* __restrict__ q, const int* __restrict__ ex, const float* __restrict__ w, const uint16_t* __restrict__ keys, float* __restrict__ score, int stride, const int* __restrict__ at, int rows) {
#if TC
    __shared__ __align__(16) uint32_t qs[M * 16 * 32];
    __shared__ float ws[M * 8];
    const int n = *at + rows, id = threadIdx.x, lane = id & 31, g = lane >> 2, c4 = lane & 3;
    const int first = blockIdx.x * (256 / 32) * SP * 16;
    if (first >= n) return;
    for (int i = id; i < M * 16 * 32 / 4; i += 256) ((uint4*) qs)[i] = ((const uint4*) q)[i];
    if (id < M * 8) ws[id] = id >= rows * IH ? 0.f : w[id] * 0.044194173824159216f * pow2(ex[id] - KS);
    __syncthreads();
#pragma unroll 1
    for (int p = 0; p < SP; ++p) {
        const int k0 = first + ((id >> 5) * SP + p) * 16;
        if (k0 >= n) return;
        const uint4 *a0 = (const uint4*) (keys + (size_t) (k0 + g) * ID + c4 * 32), *a1 = a0 + ID;   // 8 keys on: 8 * ID * 2 bytes = ID uint4s
        const uint4 u[4] = {a0[0], a0[1], a0[2], a0[3]}, v[4] = {a1[0], a1[1], a1[2], a1[3]};
        float c[M][4] = {};
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const uint4 x = u[s >> 2], y = v[s >> 2];
            const uint32_t a = keys2((s & 3) == 0 ? x.x : (s & 3) == 1 ? x.y : (s & 3) == 2 ? x.z : x.w), b = keys2((s & 3) == 0 ? y.x : (s & 3) == 1 ? y.y : (s & 3) == 2 ? y.z : y.w);
#pragma unroll
            for (int m = 0; m < M; ++m) mma(c[m], a, b, qs[(m * 16 + s) * 32 + (c4 + g * 4)]);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {   // two rows a tile, their heads in lanes q = 0, 1 and 2, 3
            const float w0 = ws[m * 8 + 2 * c4], w1 = ws[m * 8 + 2 * c4 + 1];
            float s0 = w0 * fmaxf(c[m][0], 0.f) + w1 * fmaxf(c[m][1], 0.f), s1 = w0 * fmaxf(c[m][2], 0.f) + w1 * fmaxf(c[m][3], 0.f);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1), s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            const int t = 2 * m + (c4 >> 1);
            if (!(c4 & 1) && t < rows) {
                float* o = score + (size_t) t * stride + k0 + g;
                if (k0 + g < n) o[0] = s0;
                if (k0 + g + 8 < n) o[8] = s1;
            }
        }
    }
#endif
}
// As select_k, in three rounds over the scores instead of six: 4,096 classes by a score's upper 12 bits, then those of the class the k-th is in, exactly, then the output.
constexpr int SC = 4096;
__global__ void __launch_bounds__(1024) select3_k(const float* __restrict__ score, int stride, int* __restrict__ sel, const int* __restrict__ at, int k) {
    const int pos = *at;
    __shared__ uint32_t hist[SC], pre, rem, some, sub[256];
    __shared__ int cnt[32], wide;
    __shared__ uint32_t best[32];
    const int t = blockIdx.x, n = pos + t + 1, id = threadIdx.x, lane = id & 31, wid = id >> 5;
    const float* s = score + (size_t) t * stride;
    if (n <= k) {
        for (int i = id; i < n; i += 1024) sel[(size_t) t * k + i] = i;
        return;
    }
    for (int i = id; i < SC; i += 1024) hist[i] = 0;
    __syncthreads();
    for (int i = id; i < (n + 3) / 4; i += 1024) {
        const float4 v = ((const float4*) s)[i];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (i * 4 + j < n) atomicAdd(&hist[okey(j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w) >> 20], 1u);
    }
    __syncthreads();
    // from the top: sums of 128 classes a warp, then inside the one
    {
        uint32_t m = 0;
        for (int i = lane; i < 128; i += 32) m += hist[(31 - wid) * 128 + i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m += __shfl_xor_sync(0xffffffffu, m, o);
        if (lane == 0) best[wid] = m;
    }
    __syncthreads();
    if (id == 0) {
        uint32_t r = k; int g = 0;
        while (g < 31 && best[g] < r) r -= best[g++];
        int b = (31 - g) * 128 + 127;
        while (b > 0 && hist[b] < r) r -= hist[b--];
        pre = b, rem = r, some = 0, wide = hist[b] > SC;
    }
    __syncthreads();
    const uint32_t cls = pre;
    uint32_t th = cls << 20;
    if (!wide) {   // the class's scores, kept in `hist`
        for (int i = id; i < (n + 3) / 4; i += 1024) {
            const float4 v = ((const float4*) s)[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t o = okey(j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w);
                if (o >> 20 == cls && i * 4 + j < n) hist[atomicAdd(&some, 1u)] = o;
            }
        }
        __syncthreads();
    }
    const int m = some;
    for (int sh = 12; sh >= -4; sh -= 8) {
        if (id < 256) sub[id] = 0;
        __syncthreads();
        const int lo8 = max(sh, 0), bits = sh < 0 ? 15 : 255;   // 8, 8 and 4 bits
        const uint32_t up = sh == 12 ? ~0u << 20 : sh == 4 ? ~0u << 12 : ~0u << 4;
        if (!wide) {
            for (int i = id; i < m; i += 1024) if ((hist[i] & up) == th) atomicAdd(&sub[(hist[i] >> lo8) & bits], 1u);
        } else
            for (int i = id; i < n; i += 1024) { const uint32_t o = okey(s[i]); if ((o & up) == th) atomicAdd(&sub[(o >> lo8) & bits], 1u); }
        __syncthreads();
        if (id == 0) {
            int b = bits;
            while (b > 0 && sub[b] < rem) rem -= sub[b--];
            pre = th | (uint32_t) b << lo8;
        }
        __syncthreads();
        th = pre;
        __syncthreads();
    }
    // above the threshold: all; at it: the first `rem`. Warp w takes the w-th run of positions, 32 of them at a time, so the output is in order.
    const int run = ((n + 1023) / 1024) * 32, a = min(n, wid * run), z = min(n, a + run), left = (int) rem;
    int eq = 0, over = 0;
    for (int i = a + lane; i < z; i += 32) { const uint32_t v = okey(s[i]); over += v > th, eq += v == th; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) over += __shfl_xor_sync(0xffffffffu, over, o), eq += __shfl_xor_sync(0xffffffffu, eq, o);
    auto before = [&](int mine) {
        if (lane == 0) cnt[wid] = mine;
        __syncthreads();
        int v = 0;
        for (int j = lane; j < wid; j += 32) v += cnt[j];
        int r = 0;
        for (int j = 0; j < wid; ++j) r += cnt[j];
        __syncthreads();
        return r;
    };
    int e = before(eq), o = before(over + max(0, min(eq, left - e)));
    int* out = sel + (size_t) t * k;
    for (int i = a; i < z; i += 32) {
        const uint32_t v = i + lane < z ? okey(s[i + lane]) : 0u, bit = 1u << lane;
        const uint32_t is = __ballot_sync(0xffffffffu, i + lane < z && v == th);
        const bool mine = i + lane < z && (v > th || (v == th && e + __popc(is & (bit - 1)) < left));
        const uint32_t all = __ballot_sync(0xffffffffu, mine);
        if (mine) out[o + __popc(all & (bit - 1))] = i + lane;
        o += __popc(all), e += __popc(is);
    }
}
