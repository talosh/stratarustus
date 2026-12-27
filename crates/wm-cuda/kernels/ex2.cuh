// An expert's exponents in two bits each (NM71): behind the codes of a card's part of W1 or W2. crates/chonk-cpu/src/exps.rs describes and writes the layout.
//   W1: a word pair for each row: its largest exponent (8 bits), then how far below that each of its 24 blocks is.
//   W2: the 768 rows' largest exponents; [group of 32 columns][96] half words: rows 32 (l / 4) + 4 (l % 4) .. + 3, then the same + 16; then a list of the few blocks further away.
#pragma once
#include <cstdint>
__host__ __device__ __forceinline__ size_t half_bytes(int ff) { return (size_t) ff * (768 / 2 + 8) + 768; }
// 2^-d
__device__ __forceinline__ float below(uint32_t d) { return d > 126u ? 0.f : __uint_as_float((127u - d) << 23); }
struct Steps {
    const uint8_t* top;
    const uint16_t* step;
    const uint32_t* list;
    __device__ __forceinline__ Steps(const uint8_t* e, int ff) : top(e), step((const uint16_t*) (e + 768)), list((const uint32_t*) (e + 768 + (size_t) ff * 6)) {}
    // a bit for each of the groups g .. (of one word) that have blocks in the list
    __device__ __forceinline__ uint32_t odd(int g) const { return list[g >> 5] >> (g & 31); }
    // lane l's eight distances in group g, `some`: it may have blocks in the list
    __device__ __forceinline__ void get(int g, int l, bool some, uint32_t* d) const {
        const uint32_t v = step[(size_t) g * 96 + l];
#pragma unroll
        for (int b = 0; b < 8; ++b) d[b] = v >> 2 * b & 3u;
        if (some) patch(g, l, d);
    }
    __device__ __forceinline__ void patch(int g, int l, uint32_t* d) const {
#pragma unroll 1
        for (uint32_t i = 0; i < list[2]; ++i) {
            const uint32_t x = list[4 + i];
            if ((x >> 10 & 63u) == g && (x & 1023u) / 32 * 4 + (x & 15u) / 4 == l) d[(x & 3u) + (x >> 2 & 4u)] = x >> 16;
        }
    }
};
