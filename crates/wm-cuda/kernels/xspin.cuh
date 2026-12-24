// T115 / T118: an exchange between two linked cards without an event. The receiving slot lies in this card's memory and holds XEMPTY, a NaN no
// computation makes (the cards' own is 0x7fffffff), where nothing has come yet; the other card stores its values straight into it over NVLink; the one
// thread that reads a value puts XEMPTY back. Two slots taken in turn: a card writes a slot again only after it has seen the other card's partial of the
// exchange between, so what the slot held was read and emptied by then. Volatile accesses go past the L1. A value that does not come within some seconds
// counts as 0 (a NaN would make the router pick experts that do not exist: an illegal access, and the process is lost) and *late (host memory) is set; no
// wait lasts long from then on. The host looks at it after every window.
#pragma once
#include <cuda_runtime.h>
constexpr int XEMPTY = -1;
constexpr int XTRIES = 1 << 22;   // about 4 s
__device__ __forceinline__ int4 xload4(const float* p) {
    int4 v;
    __asm__ volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void xstore4(float* p, float4 v) {
    __asm__ volatile("st.volatile.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}
__device__ __forceinline__ bool xmissing(int4 v) { return v.x == XEMPTY || v.y == XEMPTY || v.z == XEMPTY || v.w == XEMPTY; }
// four values of the slot once they are there; the slot is emptied
__device__ __forceinline__ float4 xrecv4(float* p, int* late) {
    int4 v = xload4(p);
    for (int n = 1; xmissing(v); ++n) {
        if ((n & 4095) == 0 && (n >= XTRIES || *(volatile int*) late)) {
            *late = 1;
            v = make_int4(v.x == XEMPTY ? 0 : v.x, v.y == XEMPTY ? 0 : v.y, v.z == XEMPTY ? 0 : v.z, v.w == XEMPTY ? 0 : v.w);
            break;
        }
        v = xload4(p);
    }
    *(int4*) p = make_int4(XEMPTY, XEMPTY, XEMPTY, XEMPTY);
    return make_float4(__int_as_float(v.x), __int_as_float(v.y), __int_as_float(v.z), __int_as_float(v.w));
}
// A value and the tag of its exchange in one 64-bit access, so both are seen together: any number of threads may wait for it, and nothing is put back. A tag
// never comes twice in a place (T112 within one launch, T119 between the cards).
__device__ __forceinline__ void xput(long long* p, float v, int tag) {
    __asm__ volatile("st.volatile.global.b64 [%0], %1;" :: "l"(p), "l"((long long) tag << 32 | (long long) (unsigned) __float_as_int(v)) : "memory");
}
__device__ __forceinline__ long long xpeek(const long long* p) {
    long long v;
    __asm__ volatile("ld.volatile.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ bool xfits(long long v, int tag) { return (int) (v >> 32) == tag; }
__device__ __forceinline__ float xvalue(long long v) { return __int_as_float((int) v); }
// N values at p, p + step, .. once all of them carry `tag`; a wait that runs out: as in xrecv4
template <int N>
__device__ __forceinline__ void xwait(const long long* p, size_t step, int tag, float* out, int* late) {
    long long v[N];
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = xpeek(p + i * step);
    for (int n = 1;; ++n) {
        bool all = true;
#pragma unroll
        for (int i = 0; i < N; ++i)
            if (!xfits(v[i], tag)) all = false, v[i] = xpeek(p + i * step);
        if (all) break;
        if ((n & 4095) == 0 && (n >= XTRIES || *(volatile int*) late)) {
            *late = 1;
#pragma unroll
            for (int i = 0; i < N; ++i)
                if (!xfits(v[i], tag)) v[i] = 0;
            break;
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) out[i] = xvalue(v[i]);
}
