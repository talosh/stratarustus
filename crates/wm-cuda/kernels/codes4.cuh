// Integer products of cards without tensor cores: an expert's codes as signed bytes, and pairs of 16-bit activations times pairs of bytes
#pragma once
#include <cstdint>
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t c) {   // unlike `__byte_perm`, sure to give a byte's sign eight times where a nibble of c has its high bit
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
struct Tab4 { uint32_t lo, hi; };
__device__ __forceinline__ Tab4 tab4(uint32_t d) { return {0x03020100u << (3u - d), 0x0c080604u << (3u - d)}; }   // d <= 3
// the values of the four codes in v's low half. All bytes of the table are positive: the first look-up gives 0 for negative codes, the second for the others
__device__ __forceinline__ uint32_t bytes4(const Tab4& t, uint32_t v) { return (prmt(t.lo, t.hi, v) - prmt(t.lo, t.hi, v ^ 0x8888u) + 0x80808080u) ^ 0x80808080u; }
// c + the products of both halves of x with bytes 0, 1 (lo) or 2, 3 of w
__device__ __forceinline__ int dp2lo(uint32_t x, uint32_t w, int c) { int o; asm("dp2a.lo.s32.s32 %0, %1, %2, %3;" : "=r"(o) : "r"(x), "r"(w), "r"(c)); return o; }
__device__ __forceinline__ int dp2hi(uint32_t x, uint32_t w, int c) { int o; asm("dp2a.hi.s32.s32 %0, %1, %2, %3;" : "=r"(o) : "r"(x), "r"(w), "r"(c)); return o; }
