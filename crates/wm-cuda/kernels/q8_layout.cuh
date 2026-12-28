// AQ5: the scales of Q8_0 experts (moe_q8.cu)
#pragma once
// where scale n of a row of `s` stands: the scales of blocks s / 4 apart lie together (moe_q6k.cu, Q8X)
__host__ __device__ __forceinline__ int q8_si(int n, int s) { return n % (s / 4) * 4 + n / (s / 4); }
