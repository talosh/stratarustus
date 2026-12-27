// An expert's exponents in two bits each (NM71): behind the codes of a card's part of W1 or W2. crates/chonk-cpu/src/exps.rs describes and writes the layout.
//   W1: a word pair for each row: its largest exponent (8 bits), then how far below that each of its 24 blocks is.
//   W2: the 768 rows' largest exponents; [group of 32 columns][96] half words: rows 32 (l / 4) + 4 (l % 4) .. + 3, then the same + 16; then a list of the few blocks further away.
#pragma once
#include <cstdint>
__host__ __device__ __forceinline__ size_t half_bytes(int ff) { return (size_t) ff * (768 / 2 + 8) + 768; }
// 2^-d
__device__ __forceinline__ float below(uint32_t d) { return d > 126u ? 0.f : __uint_as_float((127u - d) << 23); }
// `late` (xspin's word in host memory) when an expert is none
constexpr int NO_EXPERT = 3;
struct Steps {
    const uint8_t* top;
    const uint16_t* step;
    const uint32_t* list;
    __device__ __forceinline__ Steps(const uint8_t* e, int ff) : top(e), step((const uint16_t*) (e + 768)), list((const uint32_t*) (e + 768 + (size_t) ff * 6)) {}
    // The list's head: a bit for each group that has blocks in it, and how many blocks. More than there is room for (`exps::ROOM`) can only be a slot whose expert has not arrived or
    // was written over (UR5K-40): the host hears of it through `late`, and the number is not followed.
    uint32_t some[2] = {0u, 0u}, n = 0u;
    __device__ __forceinline__ void open(int ff, int* late) {
        const uint4 h = *(const uint4*) list;
        some[0] = h.x, some[1] = h.y, n = h.z;
        if (n > (uint32_t) ff / 2 - 4) *(volatile int*) late = NO_EXPERT, n = 0u;
    }
    // a bit for each of the groups g .. (of one word) that have blocks in the list
    __device__ __forceinline__ uint32_t odd(int g) const { return some[g >> 5] >> (g & 31); }
    // lane l's eight distances in group g, `some`: it may have blocks in the list
    __device__ __forceinline__ void get(int g, int l, bool some, uint32_t* d) const {
        const uint32_t v = step[(size_t) g * 96 + l];
#pragma unroll
        for (int b = 0; b < 8; ++b) d[b] = v >> 2 * b & 3u;
        if (some) patch(g, l, d);
    }
    __device__ __forceinline__ void patch(int g, int l, uint32_t* d) const {
#pragma unroll 1
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t x = list[4 + i];
            if ((x >> 10 & 63u) == g && (x & 1023u) / 32 * 4 + (x & 15u) / 4 == l) d[(x & 3u) + (x >> 2 & 4u)] = x >> 16;
        }
    }
};
