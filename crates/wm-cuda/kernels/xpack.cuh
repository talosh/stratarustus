// NM62: both cards' addends exchanged through page-locked RAM in half the bytes and without emptying. This platform's PCIe moves some 11 GB/s in all, whatever the direction, so only
// fewer bytes help: eight values go as 14 bits each under one exponent, off by at most 2^-13 of the largest of the eight (the sum is rounded to BF16 afterwards, off by up to 2^-9 of
// itself). Each 32-bit word also carries a mark. A place's marks are 0 and 1 in turn, so what is new is known without putting anything back, and any number of threads may look; the memory starts with every bit
// set. As before a place is used again only after another exchange, and a card takes its own values as the other one sees them: both get the same sums.
#pragma once
#include "xspin.cuh"
__device__ __forceinline__ int4 xpack(const float* v, int mark) {
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
    const int e = min(max(__float_as_int(m) >> 23, 13), 254);
    const float k = __int_as_float((266 - e) << 23);
    int w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int a = min(__float2int_rn(v[2 * i] * k), 8191), b = min(__float2int_rn(v[2 * i + 1] * k), 8191);
        w[i] = a << 18 | (b & 0x3fff) << 4 | (e >> 2 * i & 3) << 1 | mark;
    }
    return make_int4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ void xunpack(int4 p, float* v) {
    const int w[4] = {p.x, p.y, p.z, p.w};
    int e = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) e |= (w[i] >> 1 & 3) << 2 * i;
    const float k = __int_as_float((e - 12) << 23);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[2 * i] = (float) (w[i] >> 18) * k, v[2 * i + 1] = (float) (w[i] << 14 >> 18) * k;
}
// Whether a wait that has looked `n` times is to end: long after the host gives up (5 s), which then lets go whatever waits for it and can say what was missing, or when another wait has
// ended so. By the clock, since a look at this card's memory takes a quarter of the time of one at the host's. `what`: 1 the other card, 2 the CPU, 16 + n this card's MoE call n.
__device__ __forceinline__ bool xover(int n, long long& since, int* late, int what) {
    if (n & 4095) return false;
    if (n == 4096) since = clock64();
    if (*(volatile int*) late) return true;
    if (clock64() - since < 20000000000ll) return false;
    *(volatile int*) late = what;
    return true;
}
// eight values once they carry `mark`; a wait that runs out: as in xrecv4
__device__ __forceinline__ int4 xawait(const int4* p, int mark, int* late) {
    long long since = 0;
    int4 v = xload4((const float*) p);
    for (int n = 1; ((v.x ^ mark) | (v.y ^ mark) | (v.z ^ mark) | (v.w ^ mark)) & 1; ++n) {
        if (xover(n, since, late, 1)) return make_int4(2, 6, 0, 0);   // zeros
        v = xload4((const float*) p);
    }
    return v;
}
// `v`: a thread's eight addends; the thread's place in the other card's memory
__device__ __forceinline__ int4 xsend(const float* v, int4* tx, int mark) {
    const int4 a = xpack(v, mark);
    __asm__ volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(tx), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w));
    return a;
}
// A value of each lane, eight neighbours (all of the warp must be here) to a place: as xsend, a word from every second lane
__device__ __forceinline__ void xsend1(float v, int4* tx, int mark) {
    const int l = threadIdx.x & 7;
    float m = fabsf(v);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const int e = min(max(__float_as_int(m) >> 23, 13), 254), a = min(__float2int_rn(v * __int_as_float((266 - e) << 23)), 8191);
    const int b = __shfl_xor_sync(0xffffffffu, a, 1);
    if (l & 1) return;
    __asm__ volatile("st.volatile.global.b32 [%0], %1;" :: "l"((int*) tx + l / 2), "r"(a << 18 | (b & 0x3fff) << 4 | (e >> l & 3) << 1 | mark));
}
// The sums with the other card's. One thread waits for the warp's last ones, so that nobody's questions keep the link busy; `early`: they were sent long ago, so all ask at once first.
__device__ __forceinline__ void xsums(int4 mine, const int4* rx, int mark, int* late, float* d, bool early = false) {
    float b[8];
    int4 v = make_int4(0, 0, 0, 0);
    bool here = false;
    if (early) {
        v = xload4((const float*) rx);
        here = __all_sync(0xffffffffu, (((v.x ^ mark) | (v.y ^ mark) | (v.z ^ mark) | (v.w ^ mark)) & 1) == 0);
    }
    if (!here) {
        if ((threadIdx.x & 31) == 31) xawait(rx, mark, late);
        __syncwarp();
        v = xawait(rx, mark, late);
    }
    xunpack(v, b);
    xunpack(mine, d);
#pragma unroll
    for (int i = 0; i < 8; ++i) d[i] += b[i];
}
