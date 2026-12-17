// PS-1..5 kernel bench: every opt-in prompt kernel against the kernel it replaces, on the engine's shapes, interleaved, with
// a bitwise check of each output. Random operands (the arithmetic does not depend on the values); the expert routing is
// uniform or skewed. Includes the production kernels in this translation unit.
//
// build: nvcc -O3 -std=c++17 -arch=sm_61 -Xcompiler -mno-avx -o target/ps/ps_bench bench/kern/ps_bench.cu
// usage: ps_bench [--t 1024,512,128] [--rounds 9] [--ms 12] [--only gemm|swiglu|gr|moe] [--mode i8|x2f|x2] [--csv FILE]
//                 [--pick PREFIX]
//        --rounds: interleaved rounds (the start rotates); --ms: target time of one sample (launches are repeated)
//        --pick: write the switches to test next to <PREFIX>-<mode>.env, the verdict table to <PREFIX>-<mode>.tsv
// output: median ms per launch, ratio to today's kernel (median over rounds of the per-round ratio, min .. max), bitwise flag;
//         then a VERDICT per mode: each switch as the engine would run it, weighted by the engine's launches per prompt, over
//         every --t of 512 rows or more (the engine launches 1024 rows with enough free VRAM, 512 at the 96K production context)
// modes: i8 = the int8 default, x2f, x2 = also the prompt chunks of the split mode (WM_ACT=x2f WM_ACT_PREFILL=x2)
#include "../../crates/wm-cuda/kernels/prefill.cu"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

extern "C" int wm_act_passes() { return 1; }
extern "C" int wm_act_np_at(const void*, const char*) { return 1; }
extern "C" int wm_act_np(const void*) { return 1; }
extern "C" int wm_act_fixed() { return 0; }
extern "C" int wm_qx_plane2(const int8_t*, const int8_t**, const float**) { return 1; }
#define CK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static int g_rounds = 9;
static float g_ms = 12.f;
static FILE* g_csv = nullptr;
static std::mt19937 g_rng(17);
static int g_bad = 0;

template <class T> static T* up(const std::vector<T>& h) {
    T* d;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> static T* alloc(size_t n) {
    T* d;
    CK(cudaMalloc(&d, n * sizeof(T)));
    CK(cudaMemset(d, 0, n * sizeof(T)));
    return d;
}
// Q8_0 planes: [rows][k] int8, [rows][k / 32] half
static uint8_t* q8w(int rows, int k) {
    std::vector<uint8_t> w((size_t) rows * k + (size_t) rows * (k / 32) * 2);
    for (size_t i = 0; i < (size_t) rows * k; ++i) w[i] = (uint8_t) (int8_t) ((int) (g_rng() % 255) - 127);
    for (size_t b = 0; b < (size_t) rows * (k / 32); ++b) {
        const __half h = __float2half(0.001f + 0.002f * (float) (g_rng() % 1000) / 1000.f);
        memcpy(&w[(size_t) rows * k + 2 * b], &h, 2);
    }
    return up(w);
}
static int8_t* i8v(size_t n) {
    std::vector<int8_t> v(n);
    for (auto& x : v) x = (int8_t) ((int) (g_rng() % 255) - 127);
    return up(v);
}
static float* f32v(size_t n, float s) {
    std::vector<float> v(n);
    for (auto& x : v) x = s * (0.1f + (float) (g_rng() % 1000) / 1000.f);
    return up(v);
}
struct Cand {
    std::string name;
    std::function<void()> f;
    std::string tag = "";  // verdict: "roll", "d8", "d8r" (dual tile, rolled), "dp2"
};
// one measured case, for the verdict: launches per 8K prompt on both cards at t = 1024 (bench/runs/pp10: the P5000 profile)
struct Meas {
    float ms, hi;  // median ms; highest ratio to today over the rounds but one (a single hiccup does not decide)
    bool same;
};
struct Case {
    std::string what, sect, mode;  // sect: dense, gr, moe
    int t, n, pick;  // pick: tokens per thread of the dual tile the engine would launch (0: it keeps today's kernel)
    std::map<std::string, Meas> m;  // by tag; "" = today
};
static std::vector<Case> g_cases;
// c[0] is today's kernel; out [n] floats is what every candidate writes
// pick: tokens per thread the engine's chooser (dual_ts) takes at WM_MMQ_DUAL=8 / WM_GR_UPC=8 (0: not a dual tile)
static void compare(const std::string& what, const std::vector<Cand>& c, float* out, size_t n, Case cs) {
    std::vector<float> ref(n), got(n);
    std::vector<bool> same(c.size());
    for (size_t i = 0; i < c.size(); ++i) {
        CK(cudaMemset(out, 0x7f, n * 4));
        c[i].f();
        CK(cudaMemcpy((i ? got : ref).data(), out, n * 4, cudaMemcpyDeviceToHost));
        same[i] = i == 0 || !memcmp(ref.data(), got.data(), n * 4);
        if (!same[i]) ++g_bad;
    }
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    auto run = [&](size_t i, int reps) {
        c[i].f();  // warm caches: not timed
        CK(cudaEventRecord(a));
        for (int r = 0; r < reps; ++r) c[i].f();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        return ms / reps;
    };
    const int reps = std::max(1, std::min(400, (int) (g_ms / std::max(run(0, 3), 1e-3f))));
    std::vector<std::vector<float>> ms(c.size());
    for (int r = 0; r < g_rounds; ++r)
        for (size_t j = 0; j < c.size(); ++j) {
            const size_t i = (j + r) % c.size();
            ms[i].push_back(run(i, reps));
        }
    CK(cudaGetLastError());
    auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    printf("%s  (%d launches per sample)", what.c_str(), reps);
    if (cs.pick) printf("  engine's tile: %d tokens per thread", cs.pick);
    else if (cs.sect == "dense") printf("  engine's tile: today's kernel");
    printf("\n");
    cs.what = what;
    for (size_t i = 0; i < c.size(); ++i) {
        std::vector<float> q;
        for (int r = 0; r < g_rounds; ++r) q.push_back(ms[i][r] / ms[0][r]);
        const float lo = *std::min_element(q.begin(), q.end()), hi = *std::max_element(q.begin(), q.end());
        printf("    %-22s %8.4f ms   x%.3f  (%.3f .. %.3f)  %s\n", c[i].name.c_str(), med(ms[i]), med(q), lo, hi, i == 0 ? "today" : same[i] ? "bitwise" : "DIFFERENT");
        std::sort(q.begin(), q.end());
        if (i == 0 || !c[i].tag.empty()) cs.m[i == 0 ? "" : c[i].tag] = Meas{med(ms[i]), q.size() >= 5 ? q[q.size() - 2] : hi, (bool) same[i]};
        if (g_csv) fprintf(g_csv, "%s,%s,%.5f,%.4f,%.4f,%.4f,%d\n", what.c_str(), c[i].name.c_str(), med(ms[i]), med(q), lo, hi, (int) same[i]);
    }
    fflush(stdout);
    g_cases.push_back(cs);
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
}

struct Acts {
    int8_t *q1, *q2;
    float *d1, *d2;
    Acts(int t, int k) : q1(i8v((size_t) t * k)), q2(i8v((size_t) t * k)), d1(f32v((size_t) t * k / 32, 0.01f)), d2(f32v((size_t) t * k / 32, 0.00004f)) {}
    ~Acts() { cudaFree(q1); cudaFree(q2); cudaFree(d1); cudaFree(d2); }
};
static std::string tile(const char* n, int ts, bool roll) { return std::string(n) + std::to_string(ts) + (roll ? " rolled" : ""); }

// what the engine launches for this shape under WM_MMQ_DUAL=8: the policy (mmq_dual_for), then the tile (dual_ts)
static int engine_pick(bool sw, int rows, int k, int t, int planes) {
    wm_ps_set(8, 8, 0, 0);
    const int v = mmq_dual_for(rows, k, t, planes);
    wm_ps_set(0, 0, 0, 0);
    return v ? dual_ts(v, dual_row_tiles(sw ? DK_SWIGLU : DK_MUL, rows), t) : 0;
}
template <int MODE> static void gemm(const char* mode, int rows, int k, int t, bool sw, int launches) {
    const uint8_t *w = q8w(rows, k), *u = sw ? q8w(rows, k) : nullptr;
    Acts x(t, k);
    const size_t n = (size_t) t * rows;
    float* y = alloc<float>(n);
    const dim3 g2((t + 31) / 32, (rows + 127) / 128), g1((t + NBT - 1) / NBT, (rows + 127) / 128), g4((rows + MB - 1) / MB, (t + NBT - 1) / NBT);
    std::vector<Cand> c;
    if constexpr (MODE == DM_I8) {
        if (sw) c.push_back({"today 4x4", [=, &x] { mmq_q8p_k<true, MB, 2><<<g4, 256>>>(w, u, x.q1, x.d1, y, rows, k, t); }});
        else if (k == H) c.push_back({"today 4x4 (GR)", [=, &x] { mmq_q8p_k<false><<<g4, 256>>>(w, nullptr, x.q1, x.d1, y, rows, k, t); }});
        if (!sw) c.push_back({k == H ? "R8T4" : "today R8T4", [=, &x] { mmq_r8_k<false><<<g1, 256>>>(w, x.q1, x.d1, y, rows, k, t); }});
        if (!sw) c.push_back({"R8T4 rolled", [=, &x] { mmq_r8_k<false, 1><<<g1, 256>>>(w, x.q1, x.d1, y, rows, k, t); }, k == H ? "" : "roll"});
    } else {
        constexpr int M = MODE;
        // the SwiGLU of x2f runs two chains (PP-7); DM_DP2 and DM_FIX give the same bits
        if (sw && MODE != DM_ADA) c.push_back({"today R8T2 (2 chains)", [=, &x] { mmq_x2f_k<8, 2, true, 1><<<g2, 256>>>(w, u, x.q1, x.q2, x.d1, y, rows, k, t); }});
        else if (sw) c.push_back({"today R8T2", [=, &x] { mmq_x2f_k<8, 2, true, M><<<g2, 256>>>(w, u, x.q1, x.q2, x.d1, y, rows, k, t, x.d2); }});
        else c.push_back({"today R8T2", [=, &x] { mmq_x2f_k<8, 2, false, M><<<g2, 256>>>(w, nullptr, x.q1, x.q2, x.d1, y, rows, k, t, x.d2); }});
        if (sw && MODE != DM_ADA) c.push_back({"R8T2 rolled (2 chains)", [=, &x] { mmq_x2f_k<8, 2, true, 1, 1><<<g2, 256>>>(w, u, x.q1, x.q2, x.d1, y, rows, k, t); }, "roll"});
        else if (sw) c.push_back({"R8T2 rolled", [=, &x] { mmq_x2f_k<8, 2, true, M, 1><<<g2, 256>>>(w, u, x.q1, x.q2, x.d1, y, rows, k, t, x.d2); }, "roll"});
        else c.push_back({"R8T2 rolled", [=, &x] { mmq_x2f_k<8, 2, false, M, 1><<<g2, 256>>>(w, nullptr, x.q1, x.q2, x.d1, y, rows, k, t, x.d2); }, "roll"});
    }
    for (int ts : {4, 6, 8})
        for (bool roll : {false, true})
            c.push_back({tile("dual R4T", ts, roll), [=, &x] {
                if (sw) dual_any<MODE, DK_SWIGLU>(ts, w, u, x.q1, x.q2, x.d1, x.d2, y, rows, k, t, nullptr, nullptr, nullptr, roll, nullptr);
                else dual_any<MODE, DK_MUL>(ts, w, nullptr, x.q1, x.q2, x.d1, x.d2, y, rows, k, t, nullptr, nullptr, nullptr, roll, nullptr);
            }, "d" + std::to_string(ts) + (roll ? "r" : "")});
    compare(std::string(sw ? "swiglu " : "gemm ") + mode + " " + std::to_string(rows) + "x" + std::to_string(k) + " t=" + std::to_string(t), c, y, n,
            Case{"", "dense", mode, t, launches, engine_pick(sw, rows, k, t, MODE == DM_I8 ? 1 : 2), {}});
    CK(cudaFree((void*) w));
    if (u) CK(cudaFree((void*) u));
    CK(cudaFree(y));
}
// PS-1: GatedResidual up projection + combine (today: two kernels and a [t][8192] buffer between them)
template <int MODE> static void gr_up(const char* mode, int t) {
    const uint8_t* wu = q8w(H, R);
    Acts x(t, R);
    float *gl = alloc<float>((size_t) t * H), *h = f32v((size_t) t * H, 1.f), *rstd = f32v((size_t) t * HC, 1.f), *nw = f32v(H, 1.f), *out = alloc<float>((size_t) t * D);
    std::vector<Cand> c;
    c.push_back({"today up + combine", [=, &x] {
        if constexpr (MODE == DM_I8) mmq_q8p_k<false><<<dim3(H / MB, (t + NBT - 1) / NBT), 256>>>(wu, nullptr, x.q1, x.d1, gl, H, R, t);
        else mmq_x2f<false, MODE>(wu, nullptr, x.q1, x.q2, x.d1, gl, H, R, t, nullptr, x.d2);
        gr_comb_rows_k<<<dim3(D / 256, t), 256>>>(gl, h, rstd, nw, out);
    }});
    if constexpr (MODE != DM_I8)
        c.push_back({"up rolled + combine", [=, &x] {
            mmq_x2f_k<8, 2, false, MODE, 1><<<dim3((t + 31) / 32, (H + 127) / 128), 256>>>(wu, nullptr, x.q1, x.q2, x.d1, gl, H, R, t, x.d2);
            gr_comb_rows_k<<<dim3(D / 256, t), 256>>>(gl, h, rstd, nw, out);
        }, "roll"});
    for (int ts : {4, 6, 8})
        for (bool roll : {false, true})
            c.push_back({tile("fused R4T", ts, roll), [=, &x] {
                dual_any<MODE, DK_COMB>(ts, wu, nullptr, x.q1, x.q2, x.d1, x.d2, out, H, R, t, h, rstd, nw, roll, nullptr);
            }, "d" + std::to_string(ts) + (roll ? "r" : "")});
    compare(std::string("gr-up+combine ") + mode + " t=" + std::to_string(t), c, out, (size_t) t * D,
            Case{"", "gr", mode, t, 1280, dual_ts(8, dual_row_tiles(DK_COMB, H), t), {}});
    for (void* p : {(void*) wu, (void*) gl, (void*) h, (void*) rstd, (void*) nw, (void*) out}) CK(cudaFree(p));
}
static uint8_t* q6w(size_t blocks) {  // padded split layout: GB8 = 1696 bytes per group of 8 blocks
    std::vector<uint8_t> w(blocks / 8 * GB8);
    for (auto& b : w) b = (uint8_t) g_rng();
    for (size_t g = 0; g < blocks / 8; ++g)
        for (int b = 0; b < 8; ++b) {
            const __half h = __float2half(0.0005f);
            memcpy(&w[g * GB8 + 1664 + 2 * b], &h, 2);
        }
    return up(w);
}
static void experts(int t, bool skew) {
    const int ff = 256, dim = 2048, ne = 256;
    static const uint8_t *g = q6w((size_t) ne * ff * dim / 256), *u = q6w((size_t) ne * ff * dim / 256), *dn = q6w((size_t) ne * dim * ff / 256);
    std::vector<int> ids;
    for (int r = 0; r < t; ++r) {
        std::vector<int> row;
        while (row.size() < 8) {
            const float v = (float) (g_rng() % 100000) / 1e5f;
            const int e = skew ? (int) (v * v * 256.f) : (int) (v * 256.f);
            if (std::find(row.begin(), row.end(), e) == row.end()) row.push_back(e);
        }
        ids.insert(ids.end(), row.begin(), row.end());
    }
    int *di = up(ids), *offs = alloc<int>(257), *perm = alloc<int>((size_t) t * 8);
    float *x = f32v((size_t) t * dim, 1.f), *act = alloc<float>((size_t) t * 8 * ff), *yp = alloc<float>((size_t) t * 8 * dim);
    if (wm_moe_sort(di, t, offs, perm, nullptr)) exit(1);
    // the production entry points prepare the quantised planes and tile lists; then the kernels alone are timed on them
    tc_force = 0;
    wm_ps_set(0, 0, 0, 0);
    if (wm_moe_gate_up_dp(g, u, offs, perm, x, act, ff, dim, t, nullptr)) exit(1);
    CK(cudaDeviceSynchronize());
    int dev = 0;
    cudaGetDevice(&dev);
    DpScratch& d = g_dp[dev][g_dp_slot];
    const size_t mt = (size_t) t * 8 / 8 + 256, ms = (size_t) t * 8 / Q6R_S + 256;
    const std::string id = std::string(skew ? " skewed" : " uniform") + " t=" + std::to_string(t);
    compare("experts gate_up" + id, {
        {"today", [=, &d] { moe_q6pf_k<true, 8><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, act, ff, dim); }},
        {"DP2A", [=, &d] { moe_q6pf2_k<8><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, act, ff, dim); }, "dp2"},
    }, act, (size_t) t * 8 * ff, Case{"", "moe", "", t, 320, 0, {}});
    if (wm_moe_down_dp(dn, offs, perm, act, yp, ff, dim, t, nullptr)) exit(1);
    CK(cudaDeviceSynchronize());
    const dim3 gd(dim / 128, ms);
    std::vector<Cand> c;
#define DN(K) [=, &d] { K<<<gd, 256>>>(dn, offs, perm, d.stiles, d.nst, d.q1, d.q2, d.d2, yp, dim, ff); }
    const bool wide = t * 8 / 256 >= 12;
    if (wide) c = {{"today tiles of 16", DN(moe_q6em_k<16>)}, {"DP2A 16, pairs x1", DN((moe_q6em2_k<16, 1>)), "dp2"}, {"DP2A 16, pairs x2", DN((moe_q6em2_k<16, 2>))},
                   {"DP2A 16, pairs x4", DN((moe_q6em2_k<16, 4>))}, {"DP2A 8, pairs x1", DN((moe_q6em2_k<8, 1>))}};
    else c = {{"today tiles of 8", DN(moe_q6em_k<8>)}, {"DP2A 8, pairs x1", DN((moe_q6em2_k<8, 1>)), "dp2"}, {"DP2A 8, pairs x2", DN((moe_q6em2_k<8, 2>))},
              {"DP2A 8, pairs x4", DN((moe_q6em2_k<8, 4>))}, {"DP2A 16, pairs x1", DN((moe_q6em2_k<16, 1>))}};
    compare("experts down" + id, c, yp, (size_t) t * 8 * dim, Case{"", "moe", "", t, 320, 0, {}});
    for (void* p : {(void*) di, (void*) offs, (void*) perm, (void*) x, (void*) act, (void*) yp}) CK(cudaFree(p));
}

// The switches as the engine runs them (the chooser's tile for every shape, losing shapes included), weighted by launches.
struct Arm {
    const char* env;
    bool upc, dual, roll, dp2;
};
static const Meas* under(const Case& c, const Arm& a) {
    std::string tag;
    if (c.sect == "moe") tag = a.dp2 ? "dp2" : "";
    else if (c.sect == "gr" ? a.upc : a.dual && c.pick) tag = "d" + std::to_string(c.pick) + (a.roll ? "r" : "");
    else tag = a.roll ? "roll" : "";
    const auto i = c.m.find(tag);
    return i == c.m.end() ? &c.m.at("") : &i->second;
}
static void verdict(const std::string& mode, const std::vector<int>& ts, bool p5000, const std::string& pick) {
    // all GPU kernels of an 8K prompt, both cards, ms (P5000, bench/runs/pp10)
    const double all = mode == "i8" ? 12343 : mode == "x2f" ? 14039 : 14137;
    std::map<int, std::vector<const Case*>, std::greater<int>> cs;
    for (const Case& c : g_cases)
        if (c.t >= 512 && std::count(ts.begin(), ts.end(), c.t) && (c.mode == mode || c.mode.empty())) cs[c.t].push_back(&c);
    if (cs.empty()) return;
    const Arm arms[] = {{"WM_GR_UPC=8", true, false, false, false}, {"WM_MMQ_DUAL=8", false, true, false, false}, {"WM_MOE_DP2=1", false, false, false, true},
                        {"WM_ROLL=1", false, false, true, false}, {"WM_PS=1 (all three)", true, true, false, true},
                        {"WM_PS=1 WM_ROLL=1", true, true, true, true}};
    struct Row {
        const Arm* a;
        double today = 0, now = 0, high = 0, slow = 0;  // ms per 8K prompt (mean over the launch sizes); slow: highest ratio of one size
        int slow_t = 0;
        bool same = true;
        std::vector<double> q;  // ratio per launch size
        std::string label;
        bool win = false;
    };
    std::vector<Row> rows;
    for (const Arm& a : arms) {
        Row r{&a};
        for (const auto& [t, cases] : cs) {
            double today = 0, now = 0, high = 0;
            for (const Case* c : cases) {
                const double n = c->n * 1024.0 / t / cs.size(), t0 = c->m.at("").ms;
                const Meas* m = under(*c, a);
                if (m == &c->m.at("")) continue;  // this switch does not touch the case
                today += n * t0;
                now += n * m->ms;
                high += n * t0 * m->hi;
                r.same &= m->same;
            }
            if (today == 0) continue;
            r.today += today, r.now += now, r.high += high;
            r.q.push_back(now / today);
            if (now / today > r.slow) r.slow = now / today, r.slow_t = t;
        }
        if (r.q.empty()) continue;
        const double q = r.now / r.today, h = r.high / r.today;
        if (!r.same) r.label = "NOT BITWISE: do not use";
        else if (q > 1.01) r.label = "LOSER";
        else if (r.slow > 1.01) r.label = "slower at " + std::to_string(r.slow_t) + " rows";
        else if (q < 0.97) r.win = true, r.label = h < 0.99 ? "*** CLEAR WINNER ***" : "likely winner (noisy)";
        else if (q < 0.99 && h < 1.005) r.win = true, r.label = "winner";
        else r.label = "no difference";
        rows.push_back(r);
    }
    std::stable_sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.today - a.now > b.today - b.now; });
    const char* full = mode == "i8" ? "int8 (the default mode)" : mode == "x2f" ? "x2f" : "split (and x2)";
    printf("\n==================== VERDICT: %s ====================\n", full);
    if (!p5000) printf("(this card is not a P5000: good for correctness, NOT a basis for choosing P5000 defaults)\n");
    printf("%-27s %-23s %9s", "switch", "verdict", "saves ms");
    for (const auto& c : cs) printf("   %4d rows", c.first);
    printf("   %s\n", p5000 ? "prompt speed, estimate" : "");
    FILE* f = pick.empty() ? nullptr : fopen((pick + "-" + mode + ".tsv").c_str(), "w");
    if (f) {
        fprintf(f, "switch\tverdict\ttoday_ms\tnew_ms\tratio");
        for (const auto& c : cs) fprintf(f, "\tratio_%d", c.first);
        fprintf(f, "\tprompt_speed_pct\n");
    }
    for (const Row& r : rows) {
        const double pct = 100 * (all / (all - (r.today - r.now)) - 1);
        printf("%-27s %-23s %9.0f", r.a->env, r.label.c_str(), r.today - r.now);
        for (double q : r.q) printf("      x%.3f", q);
        if (p5000) printf("   %+.1f%%", pct);
        printf("\n");
        if (!f) continue;
        fprintf(f, "%s\t%s\t%.1f\t%.1f\t%.4f", r.a->env, r.label.c_str(), r.today, r.now, r.now / r.today);
        for (double q : r.q) fprintf(f, "\t%.4f", q);
        fprintf(f, p5000 ? "\t%.2f\n" : "\t\n", pct);
    }
    if (f) fclose(f);
    // the pick: every single switch that wins; rolled loops only if they beat the same set without them
    auto win = [&](const char* env) {
        for (const Row& r : rows)
            if (!strcmp(r.a->env, env)) return r.win;
        return false;
    };
    std::string p;
    const bool u = win("WM_GR_UPC=8"), d = win("WM_MMQ_DUAL=8"), e = win("WM_MOE_DP2=1");
    if (u && d && e) p = "WM_PS=1";
    else p = std::string(u ? "WM_GR_UPC=8 " : "") + (d ? "WM_MMQ_DUAL=8 " : "") + (e ? "WM_MOE_DP2=1 " : "");
    double plain = 0, rolled = 0;
    for (const auto& [t, cases] : cs)
        for (const Case* c : cases) {
            plain += c->n * under(*c, Arm{"", u, d, false, e})->ms / t;
            rolled += c->n * under(*c, Arm{"", u, d, true, e})->ms / t;
        }
    if (rolled < 0.985 * plain) p += (p.empty() || p.back() == ' ' ? "" : " ") + std::string("WM_ROLL=1");
    while (!p.empty() && p.back() == ' ') p.pop_back();
    printf(">>> TEST NEXT IN THE ENGINE, %s: %s\n", full, p.empty() ? "nothing (no switch wins)" : p.c_str());
    if (!pick.empty() && (f = fopen((pick + "-" + mode + ".env").c_str(), "w"))) fprintf(f, "%s\n", p.c_str()), fclose(f);
    for (const auto& [t, cases] : cs)
        for (const Case* c : cases) {  // shapes where another choice is at least 3% faster than what the engine would launch
            if (c->sect == "moe") continue;
            const float today = c->m.at("").ms;
            std::string best;
            for (const char* o : {"d4", "d6", "d8"})
                if (c->m.count(o) && (best.empty() || c->m.at(o).ms < c->m.at(best).ms)) best = o;
            const float eng = c->pick ? c->m.at("d" + std::to_string(c->pick)).ms : today;
            if (c->pick && today < 0.97f * eng && today <= c->m.at(best).ms)
                printf("    hint: %s: today's kernel beats the dual tile: exclude the shape in mmq_dual_for (dual.cuh)\n", c->what.c_str());
            else if (c->m.at(best).ms < 0.97f * eng)
                printf("    hint: %s: %s tokens per thread is %.0f%% faster than the engine's choice (%s)\n", c->what.c_str(), best.c_str() + 1, 100 * (1 - c->m.at(best).ms / eng),
                       c->pick ? "adjust DUAL_COST in dual.cuh" : "include the shape in mmq_dual_for, dual.cuh");
        }
}

int main(int argc, char** argv) {
    std::vector<int> ts = {1024, 512, 128};
    std::string only, mode, pick;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--t") {
            ts.clear();
            for (size_t p = 0; p < v.size();) {
                ts.push_back(atoi(v.c_str() + p));
                p = v.find(',', p);
                p = p == std::string::npos ? v.size() : p + 1;
            }
        } else if (a == "--rounds") g_rounds = atoi(v.c_str());
        else if (a == "--ms") g_ms = (float) atof(v.c_str());
        else if (a == "--only") only = v;
        else if (a == "--mode") mode = v;
        else if (a == "--pick") pick = v;
        else if (a == "--csv") g_csv = fopen(v.c_str(), "w");
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    auto on = [&](const char* sect, const char* m) { return (only.empty() || only == sect) && (mode.empty() || m == nullptr || mode == m); };
    if (g_csv) fprintf(g_csv, "case,kernel,ms,ratio,ratio_min,ratio_max,bitwise\n");
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    printf("%s, sm_%d%d, %d SMs; ratio = time / today's kernel, below 1 is faster\n", p.name, p.major, p.minor, p.multiProcessorCount);
    // one card's share of the engine's projections {rows, k, launches per 8K prompt at t = 1024}: GDN input, attention input,
    // mixer output, shared-expert down, GatedResidual down
    const int shapes[][3] = {{6176, 2048, 480}, {4608, 2048, 160}, {2048, 2048, 640}, {2048, 256, 640}, {R, H, 1280}};
    for (int t : ts) {
        for (auto& s : shapes) {
            if (on("gemm", "i8")) gemm<DM_I8>("i8", s[0], s[1], t, false, s[2]);
            if (on("gemm", "x2f")) s[1] >= 1024 ? gemm<DM_DP2>("x2f", s[0], s[1], t, false, s[2]) : gemm<DM_FIX>("x2f", s[0], s[1], t, false, s[2]);
            if (on("gemm", "x2")) gemm<DM_ADA>("x2", s[0], s[1], t, false, s[2]);
        }
        if (on("swiglu", "i8")) gemm<DM_I8>("i8", 256, 2048, t, true, 640);
        if (on("swiglu", "x2f")) gemm<DM_DP2>("x2f", 256, 2048, t, true, 640);
        if (on("swiglu", "x2")) gemm<DM_ADA>("x2", 256, 2048, t, true, 640);
        if (on("gr", "i8")) gr_up<DM_I8>("i8", t);
        if (on("gr", "x2f")) gr_up<DM_FIX>("x2f", t);
        if (on("gr", "x2")) gr_up<DM_ADA>("x2", t);
        if (on("moe", nullptr)) experts(t, false), experts(t, true);
    }
    const bool p5000 = p.major == 6 && p.minor == 1;
    for (const char* m : {"x2", "x2f", "i8"})
        if (mode.empty() || mode == m) verdict(m, ts, p5000, pick);
    if (g_csv) fclose(g_csv);
    printf(g_bad ? "%d candidates DIFFER from today's kernels\n" : "every candidate bitwise equal to today's kernels\n", g_bad);
    return g_bad != 0;
}
