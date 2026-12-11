// C2: host-backed paged KV for the attention layers (docs/CONTEXT_256K.md).
//
// The residency resolve (CLOCK second-chance victim sweep, epoch stamps that protect the slots one call uses, missing
// pages claimed once with a CAS) is adapted from upstream Strata engine/src/kernels/cuda/kv_stream.cu at the pinned
// commit 3f72fa2 (MIT, THIRD_PARTY_NOTICES.md). Differences: our pages hold f32 (or f16) rows of one card's KV head;
// slots [0, fixed) permanently hold pages [0, fixed) (positions < 2048, which the dense kernels address directly);
// the host copy is split into segments of SEG positions (allocated as the context grows); after the resolve the
// selection lists are rewritten in place to pool rows, so the attention kernels are unchanged.
//
// Layout: pool K/V [n_slots * 4][NKV][HD] of the cache element type; host segment s holds positions
// [s * SEG, (s + 1) * SEG) in the same row layout; page table pt[cap / 4] (slot, -1 absent, -2 claimed).
#include <cstdint>
#include <cuda_runtime.h>

namespace {
constexpr int RT = 1024;
constexpr int NSEL = 2051;
constexpr int SEGB = 14, SEGM = (1 << SEGB) - 1;  // 16384 positions per host segment

struct KvMap {
    int* pt;
    int* slot_block;
    int* slot_stamp;
    int* slot_ref;
    int* ctl;  // [0] epoch [1] hand [2] misses of the last call [3] overflow count; u64 at [4] misses [6] lookups [8] calls
    int* miss_block;
    int* miss_slot;
    int n_slots;
    int fixed;
};

__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int tt = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, tt, o);
            if (lane >= o) tt += y;
        }
        warp_sums[lane] = tt;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

// One block: make every page the t selection rows name resident (rows r0..r0+t of sel [*][NSEL], -1 padded).
__global__ void __launch_bounds__(RT) resolve_k(KvMap m, const int* __restrict__ sel, int t) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    int lookups = 0;
    for (int q = 0; q < t; ++q) {
        const int* qi = sel + (size_t) q * NSEL;
        for (int i = threadIdx.x; i < NSEL; i += RT) {
            const int p = qi[i];
            if (p < 0) continue;
            const int b = p >> 2;
            if (b < m.fixed) continue;
            if (i > 0 && qi[i - 1] >= 0 && (qi[i - 1] >> 2) == b) continue;  // ascending: one lookup per page
            ++lookups;
            const int sl = m.pt[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.pt[b], -1, -2) == -1) {
                m.miss_block[atomicAdd(&s_nmiss, 1)] = b;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();
    // victims: a clock sweep over the dynamic slots from the hand; never a slot this call uses
    const int need = s_nmiss, n = m.n_slots - m.fixed;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = m.fixed + (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = threadIdx.x < n && !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = n < RT ? n : RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if (threadIdx.x < cut && threadIdx.x < n && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.pt[b] = -1; continue; }  // overflow: the caller's row tiling prevents it
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.pt[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.pt[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

// One block per missed page (grid-stride): K and V page rows from the host segments into the slot.
__global__ void copy_k(KvMap m, void* const* __restrict__ hk, void* const* __restrict__ hv, uint8_t* __restrict__ pk, uint8_t* __restrict__ pv, int kpage, int vpage) {
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        const long long p = b * 4;
        const long long in = (p & SEGM) / 4;  // page index inside the segment
        const uint4* sk = reinterpret_cast<const uint4*>((const uint8_t*) hk[p >> SEGB] + in * kpage);
        const uint4* sv = reinterpret_cast<const uint4*>((const uint8_t*) hv[p >> SEGB] + in * vpage);
        uint4* dk = reinterpret_cast<uint4*>(pk + sl * kpage);
        uint4* dv = reinterpret_cast<uint4*>(pv + sl * vpage);
        for (int i = threadIdx.x; i < kpage / 16; i += blockDim.x) dk[i] = sk[i];
        for (int i = threadIdx.x; i < vpage / 16; i += blockDim.x) dv[i] = sv[i];
    }
}

// sel entries (positions) -> pool rows, in place
__global__ void translate_k(const int* __restrict__ pt, int* __restrict__ sel, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int p = sel[i];
        if (p >= 0) sel[i] = pt[p >> 2] * 4 + (p & 3);
    }
}

__global__ void reset_k(KvMap m, int n_blocks) {
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x, st = gridDim.x * blockDim.x;
    for (int i = i0; i < n_blocks; i += st) m.pt[i] = i < m.fixed ? i : -1;
    for (int i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = i < m.fixed ? i : -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < 16) m.ctl[i0] = 0;
}
// slots [fixed, fixed + n) hold pages [b0, b0 + n) (the warm start after a prompt; contents copied by the caller)
__global__ void warm_k(KvMap m, int b0, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int sl = m.fixed + i;
        m.slot_block[sl] = b0 + i;
        m.pt[b0 + i] = sl;
    }
}
}  // namespace

extern "C" {
// map: int pointers {pt, slot_block, slot_stamp, slot_ref, ctl, miss_block, miss_slot}
static KvMap mk(int* const* a, int n_slots, int fixed) { return KvMap{a[0], a[1], a[2], a[3], a[4], a[5], a[6], n_slots, fixed}; }
int wm_kv_resolve(int* const* a, int n_slots, int fixed, const int* sel, int t, void* const* hk, void* const* hv, void* pk, void* pv, int kpage, int vpage, void* s) {
    const KvMap m = mk(a, n_slots, fixed);
    resolve_k<<<1, RT, 0, (cudaStream_t) s>>>(m, sel, t);
    copy_k<<<96, 128, 0, (cudaStream_t) s>>>(m, hk, hv, (uint8_t*) pk, (uint8_t*) pv, kpage, vpage);
    translate_k<<<(t * NSEL + 255) / 256, 256, 0, (cudaStream_t) s>>>(m.pt, (int*) sel, t * NSEL);
    return (int) cudaGetLastError();
}
int wm_kv_reset(int* const* a, int n_slots, int fixed, int n_blocks, void* s) {
    reset_k<<<64, 256, 0, (cudaStream_t) s>>>(mk(a, n_slots, fixed), n_blocks);
    return (int) cudaGetLastError();
}
int wm_kv_warm(int* const* a, int n_slots, int fixed, int b0, int n, void* s) {
    if (n > 0) warm_k<<<(n + 255) / 256, 256, 0, (cudaStream_t) s>>>(mk(a, n_slots, fixed), b0, n);
    return (int) cudaGetLastError();
}
}
