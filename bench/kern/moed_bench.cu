// RC2-G10: decode routed-expert kernels (moe_gate_up_p_k / moe_down_p_k, t = 1) on synthetic split-Q6_K experts.
// Includes the production kernels (crates/wm-cuda/kernels/moe_q6k.cu) and compares candidate kernels against them
// bitwise for many random expert sets, then launches each kernel REPS times (a different expert set per launch: the
// weights come cold from DRAM, as in decode). Time with nsys (kernel durations); event timing is too coarse here.
//
// build: nvcc -O3 -std=c++17 -arch=sm_61 -lineinfo -Wno-deprecated-gpu-targets -o target/rc2/moed_bench bench/kern/moed_bench.cu
// run:   nsys profile -t cuda -o <out> target/rc2/moed_bench
#include "../../crates/wm-cuda/kernels/moe_q6k.cu"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#include <functional>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

namespace {
// the raw words of one block for lane m (q6k_block_dot16's loads), and the same arithmetic on them
struct Q6Raw { uint32_t qlA, qlB, qh, sc0, sc1; float d; };
__device__ __forceinline__ Q6Raw q6_load(const uint8_t* __restrict__ base, size_t gi, int m) {
    const uint8_t* blk = q6s_blk(base, gi);
    const int n = m >> 3, p = 4 * (m & 7);
    Q6Raw r;
    r.qlA = __ldg((const uint32_t*) (blk + 64 * n + p));
    r.qlB = __ldg((const uint32_t*) (blk + 64 * n + 32 + p));
    r.qh = __ldg((const uint32_t*) (blk + 128 + 32 * n + p));
    r.sc0 = __ldg((const uint32_t*) (blk + 192 + 8 * n));
    r.sc1 = __ldg((const uint32_t*) (blk + 196 + 8 * n));
    r.d = q6s_d(base, gi);
    return r;
}
__device__ __forceinline__ float q6_dot(const Q6Raw& r, const float* xs, int m) {
    const int n = m >> 3, p = 4 * (m & 7);
    const int hi16 = p >> 4;
    float s = 0.f;
#pragma unroll
    for (int quad = 0; quad < 4; ++quad) {
        const uint32_t ql = (quad & 1) ? r.qlB : r.qlA;
        const float4 xv = *(const float4*) (xs + 128 * n + 32 * quad + p);
        const float xa[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t lo4 = (quad >= 2 ? (ql >> 4) : ql) & 0x0F0F0F0Fu;
        const uint32_t q6 = lo4 | (((r.qh >> (2 * quad)) & 0x03030303u) << 4);
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float qf = __int_as_float((int) __byte_perm(q6, 0x4B000000u, 0x7640 + i)) - 8388640.f;
            part += qf * xa[i];
        }
        const int si = 2 * quad + hi16;
        const int8_t scv = (int8_t) (((si < 4 ? r.sc0 : r.sc1) >> (8 * (si & 3))) & 0xff);
        s += (float) scv * part;
    }
    return r.d * s;
}

// gate/up: the first PF iterations' weights are requested before x is staged; iteration i + PF is requested while
// iteration i computes. Same per-lane order (b = h, h + 2, ...) and warp sum: bit-identical.
template <int NB, int PF>
__global__ void __launch_bounds__(256) gu_pf_k(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up, const int* __restrict__ ids,
                                               const float* __restrict__ x, float* __restrict__ a, int ff) {
    constexpr int NI = NB / 2;
    __shared__ __align__(16) float xs[NB * QK];
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5), j = blockIdx.y;
    const int h = lane >> 4, m = lane & 15;
    const size_t e = (size_t) __ldg(ids + j), g0 = (e * ff + min(r, ff - 1)) * NB;
    Q6Raw rg[NI], ru[NI];
#pragma unroll
    for (int i = 0; i < PF; ++i) {
        rg[i] = q6_load(gate, g0 + h + 2 * i, m);
        ru[i] = q6_load(up, g0 + h + 2 * i, m);
    }
    for (int i = threadIdx.x; i < NB * QK; i += 256) xs[i] = x[i];
    __syncthreads();
    if (r >= ff) return;
    float sg = 0.f, su = 0.f;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        if (i + PF < NI) {
            rg[i + PF] = q6_load(gate, g0 + h + 2 * (i + PF), m);
            ru[i + PF] = q6_load(up, g0 + h + 2 * (i + PF), m);
        }
        sg += q6_dot(rg[i], xs + (h + 2 * i) * QK, m);
        su += q6_dot(ru[i], xs + (h + 2 * i) * QK, m);
    }
    sg = warp_sum(sg);
    su = warp_sum(su);
    if (lane == 0) a[(size_t) j * ff + r] = silu(sg) * su;
}

// down: same idea; iteration i = (slot j, block b) pair jb = h + 2 i
template <int NB, int K, int PF>
__global__ void __launch_bounds__(256) dn_pf_k(const uint8_t* __restrict__ down, const int* __restrict__ ids, const float* __restrict__ w,
                                               const float* __restrict__ a, float* __restrict__ y, int dim) {
    constexpr int ff = NB * QK, NI = K * NB / 2;
    __shared__ __align__(16) float as[K * ff];
    const int lane = threadIdx.x & 31, d = min(blockIdx.x * 8 + (threadIdx.x >> 5), dim - 1);
    const int h = lane >> 4, m = lane & 15;
    Q6Raw rw[NI];
    auto gidx = [&](int i) {
        const int jb = h + 2 * i, jj = jb / NB, b = jb % NB;
        return ((size_t) __ldg(ids + jj) * dim + d) * NB + b;
    };
#pragma unroll
    for (int i = 0; i < PF; ++i) rw[i] = q6_load(down, gidx(i), m);
    for (int i = threadIdx.x; i < K * ff; i += 256) as[i] = a[i];
    __syncthreads();
    if (blockIdx.x * 8 + (threadIdx.x >> 5) >= dim) return;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        if (i + PF < NI) rw[i + PF] = q6_load(down, gidx(i + PF), m);
        const int jb = h + 2 * i, jj = jb / NB, b = jb % NB;
        acc += __ldg(w + jj) * q6_dot(rw[i], as + jj * ff + b * QK, m);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[d] = acc;
}
}  // namespace

static void fill_q6(std::vector<uint8_t>& v, std::mt19937& rng) {
    for (auto& b : v) b = (uint8_t) rng();
    // valid small fp16 d at the end of every group of 8 blocks
    std::uniform_int_distribution<int> dd(0x1000, 0x2400);
    for (size_t g = 0; g + GB8 <= v.size(); g += GB8)
        for (int i = 0; i < 8; ++i) { const uint16_t h = (uint16_t) dd(rng); memcpy(&v[g + 1664 + 2 * i], &h, 2); }
}

int main() {
    const int NE = 256, K = 8, DIM = 2048, FF = 256, SETS = 64, REPS = 300;
    const int NL = getenv("NL") ? atoi(getenv("NL")) : 1;   // layers: separate allocations, as in the engine (TLB reach)
    std::mt19937 rng(7);
    const size_t gu_bytes = (size_t) NE * FF * (DIM / QK) / 8 * GB8, dn_bytes = (size_t) NE * DIM * (FF / QK) / 8 * GB8;
    std::vector<uint8_t> hg(gu_bytes), hu(gu_bytes), hd(dn_bytes);
    fill_q6(hg, rng); fill_q6(hu, rng); fill_q6(hd, rng);
    std::vector<int> hids(SETS * K);
    std::vector<float> hw(SETS * K), hx(DIM), ha(SETS * K * FF);
    for (int s = 0; s < SETS; ++s) {
        std::vector<int> p(NE);
        for (int i = 0; i < NE; ++i) p[i] = i;
        std::shuffle(p.begin(), p.end(), rng);
        for (int k = 0; k < K; ++k) { hids[s * K + k] = p[k]; hw[s * K + k] = std::uniform_real_distribution<float>(0.f, 0.3f)(rng); }
    }
    for (auto& v : hx) v = std::normal_distribution<float>(0.f, 1.f)(rng);
    for (auto& v : ha) v = std::normal_distribution<float>(0.f, 0.5f)(rng);
    std::vector<uint8_t*> lg(NL), lu(NL), ld(NL);
    for (int l = 0; l < NL; ++l) {
        CK(cudaMalloc(&lg[l], gu_bytes)); CK(cudaMalloc(&lu[l], gu_bytes)); CK(cudaMalloc(&ld[l], dn_bytes));
        CK(cudaMemcpy(lg[l], hg.data(), gu_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(lu[l], hu.data(), gu_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ld[l], hd.data(), dn_bytes, cudaMemcpyHostToDevice));
    }
    uint8_t *g, *u, *dn; int* ids; float *w, *x, *act, *a1, *a2, *y1, *y2;
    CK(cudaMalloc(&g, gu_bytes)); CK(cudaMalloc(&u, gu_bytes)); CK(cudaMalloc(&dn, dn_bytes));
    CK(cudaMemcpy(g, hg.data(), gu_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(u, hu.data(), gu_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dn, hd.data(), dn_bytes, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&ids, hids.size() * 4)); CK(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&w, hw.size() * 4)); CK(cudaMemcpy(w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&x, DIM * 4)); CK(cudaMemcpy(x, hx.data(), DIM * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&act, ha.size() * 4)); CK(cudaMemcpy(act, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&a1, K * FF * 4)); CK(cudaMalloc(&a2, K * FF * 4)); CK(cudaMalloc(&y1, DIM * 4)); CK(cudaMalloc(&y2, DIM * 4));
    const dim3 ggu((FF + 7) / 8, K);
    const int gdn = (DIM + 7) / 8;
    auto gu_ref = [&](int s) { moe_gate_up_p_k<8><<<ggu, 256>>>(g, u, ids + s * K, x, a1, FF); };
    auto dn_ref = [&](int s) { moe_down_p_k<1, 8><<<gdn, 256>>>(dn, ids + s * K, w + s * K, act + s * K * FF, y1, DIM); };
    struct V { const char* name; std::function<void(int)> f; bool gu; };
    std::vector<V> vs = {
        {"gu_pf1", [&](int s) { gu_pf_k<8, 1><<<ggu, 256>>>(g, u, ids + s * K, x, a2, FF); }, true},
        {"gu_pf2", [&](int s) { gu_pf_k<8, 2><<<ggu, 256>>>(g, u, ids + s * K, x, a2, FF); }, true},
        {"gu_pf4", [&](int s) { gu_pf_k<8, 4><<<ggu, 256>>>(g, u, ids + s * K, x, a2, FF); }, true},
        {"dn_pf1", [&](int s) { dn_pf_k<1, 8, 1><<<gdn, 256>>>(dn, ids + s * K, w + s * K, act + s * K * FF, y2, DIM); }, false},
        {"dn_pf2", [&](int s) { dn_pf_k<1, 8, 2><<<gdn, 256>>>(dn, ids + s * K, w + s * K, act + s * K * FF, y2, DIM); }, false},
        {"dn_pf4", [&](int s) { dn_pf_k<1, 8, 4><<<gdn, 256>>>(dn, ids + s * K, w + s * K, act + s * K * FF, y2, DIM); }, false},
    };
    // bitwise check on every expert set
    std::vector<float> r1(DIM), r2(DIM);
    for (auto& v : vs) {
        int bad = 0;
        for (int s = 0; s < SETS; ++s) {
            const int n = v.gu ? K * FF : DIM;
            if (v.gu) gu_ref(s); else dn_ref(s);
            v.f(s);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(r1.data(), v.gu ? a1 : y1, n * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(r2.data(), v.gu ? a2 : y2, n * 4, cudaMemcpyDeviceToHost));
            bad += memcmp(r1.data(), r2.data(), n * 4) != 0;
        }
        printf("%-8s bitwise vs production: %d / %d sets differ\n", v.name, bad, SETS);
    }
    // timing runs (nsys): production then each variant, a different set per launch
    for (int rep = 0; rep < REPS; ++rep) gu_ref(rep % SETS);
    for (int rep = 0; rep < REPS; ++rep) dn_ref(rep % SETS);
    if (getenv("DIRTY")) {   // 2 MB of dirty L2 lines before each production launch (the GDN state writes before the MoE)
        uint8_t* dirt;
        CK(cudaMalloc(&dirt, 2 << 20));
        for (int rep = 0; rep < REPS; ++rep) {
            CK(cudaMemsetAsync(dirt, rep & 0xff, 2 << 20));
            gu_ref(rep % SETS);
        }
        for (int rep = 0; rep < REPS; ++rep) {
            CK(cudaMemsetAsync(dirt, rep & 0xff, 2 << 20));
            dn_ref(rep % SETS);
        }
        CK(cudaDeviceSynchronize());
        printf("done DIRTY\n");
        return 0;
    }
    if (NL > 1) {   // production kernels cycling over NL layers' allocations, gate/up and down interleaved as in decode
        for (int rep = 0; rep < REPS; ++rep) {
            const int l = rep % NL, s = rep % SETS;
            moe_gate_up_p_k<8><<<ggu, 256>>>(lg[l], lu[l], ids + s * K, x, a1, FF);
            moe_down_p_k<1, 8><<<gdn, 256>>>(ld[l], ids + s * K, w + s * K, a1, y1, DIM);
        }
        CK(cudaDeviceSynchronize());
        printf("done NL=%d\n", NL);
        return 0;
    }
    for (auto& v : vs)
        for (int rep = 0; rep < REPS; ++rep) v.f(rep % SETS);
    CK(cudaDeviceSynchronize());
    printf("done\n");
}
