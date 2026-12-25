// SSE4.1 vs scalar CPU expert kernels of both NemoChonk runtimes, on random slabs (no pack, no GPU).
//   sse_test check            accuracy of every codec, M = 1..8, odd row ranges, post128 and bf16 rounding
//   sse_test ncx ISA THREADS  speed of the pack runtime's pool (ISA: scalar | sse41 | sse41i)
//   sse_test nc THREADS       speed of the GGUF runtime's pool (STRATA_NC_CPU_ISA=scalar | sse41i for the other paths)
// Speed runs walk 1 GiB of slabs, so the weights come from RAM as they do in the engine.
#include "nc_cpu_mxfp4.hpp"
#include "ncx_cpu_expert.hpp"
#include "ncx_cpu_expert_impl.hpp"
#include "nc_chonk_abi.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
using namespace ncx::cpux;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::mt19937_64 rng(7);
static size_t mbytes(int code, int rows, int K) { return code == DC_MX ? (size_t)rows * (K / 2 + K / 32) : (size_t)rows * (K / 256) * sb_bytes(code); }
static void fill(int code, uint8_t* p, int rows, int K) {
    const size_t n = mbytes(code, rows, K);
    for (size_t i = 0; i + 8 <= n; i += 8) { uint64_t v = rng(); std::memcpy(p + i, &v, 8); }
    if (code == DC_MX) for (size_t i = (size_t)rows * (K / 2); i < n; ++i) p[i] = (rng() % 50) ? 118 + rng() % 5 : 0;
    else for (size_t i = 0; i < n; i += sb_bytes(code)) { p[i] = rng(); p[i + 1] = 0x18 + rng() % 8; }  // half scale ~ 2^-9..2^-8
}
static const char* nm(int c) { return c == DC_MX ? "MXFP4" : c == DC_S3 ? "S3_K" : "S2_E8P"; }
int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "check";
    std::vector<uint8_t> e8p(2048);
    for (auto& v : e8p) v = rng() % 12;
    std::normal_distribution<float> nd;
    const int codes[] = {DC_MX, DC_S3, DC_E8P};
    if (mode == "check") {
        auto T = std::make_unique<Tables>(); T->build(e8p.data());
        int bad = 0;
        for (int code : codes) for (int K : {768, 4096}) {
            const int rows = 48; std::vector<uint8_t> b(mbytes(code, rows, K) + 8); fill(code, b.data(), rows, K);
            std::vector<std::vector<float>> x(8, std::vector<float>(K)); for (auto& v : x) for (auto& f : v) f = nd(rng);
            double worst = 0, wi = 0;
            for (int M = 1; M <= 8; ++M) for (int r0 : {0, 5}) {
                const int nr = r0 ? 37 : rows; float ref[8][48], got[8][48]; const float* xs[8]; float* o[8];
                for (int m = 0; m < M; ++m) { xs[m] = x[m].data(); o[m] = got[m]; rows_dot_scalar(*T, code, b.data(), rows, K, r0, nr, xs[m], ref[m]); }
                rows_dot_m_sse41(*T, code, b.data(), rows, K, r0, nr, xs, M, o);
                for (int m = 0; m < M; ++m) { double n = 0, d = 0; for (int i = 0; i < nr; ++i) { const double e = got[m][i] - ref[m][i]; n += e * e; d += (double)ref[m][i] * ref[m][i]; } worst = std::max(worst, d > 0 && std::isfinite(n) ? std::sqrt(n / d) : 1.0); }
                if (!chonk_rows(code, T->e8p_raw, b.data(), rows, K, r0, nr, xs, M, o)) wi = 1;
                for (int m = 0; m < M; ++m) { double n = 0, d = 0; for (int i = 0; i < nr; ++i) { const double e = got[m][i] - ref[m][i]; n += e * e; d += (double)ref[m][i] * ref[m][i]; } wi = std::max(wi, d > 0 && std::isfinite(n) ? std::sqrt(n / d) : 1.0); }
            }
            const bool ok = worst < 2e-6 && wi < 1e-4; bad += !ok;
            std::printf("%-7s K=%4d M=1..8  worst relative L2 vs scalar: float %.2e, int16 %.2e  %s\n", nm(code), K, worst, wi, ok ? "PASS" : "FAIL");
        }
        double wp = 0; int wf = 0;
        for (int t = 0; t < 2000; ++t) {
            float a[128], b[128], c[128], d[128]; for (int i = 0; i < 128; ++i) a[i] = b[i] = c[i] = d[i] = nd(rng) * std::exp(nd(rng) * 2);
            post128_scalar(a, 1); post128_sse41(b, 1); for (int i = 0; i < 128; ++i) if (a[i] > 1e-12f) wp = std::max(wp, std::fabs((double)b[i] / a[i] - 1));
            post128_scalar(c, 2); post128_sse41(d, 2); wf += std::memcmp(c, d, sizeof c) != 0;
        }
        std::printf("activation: worst relative error %.2e  %s\nFWHT128: %d of 2000 differ from scalar  %s\n", wp, wp < 2e-6 ? "PASS" : "FAIL", wf, wf ? "FAIL" : "PASS");
        bad += wp >= 2e-6; bad += wf != 0;
        std::printf(bad ? "FAILED %d\n" : "ALL PASS\n", bad); return bad != 0;
    }
    const int L = 768, I = 4096, nt = std::atoi(argv[argc - 1]);
    auto bench = [&](const char* what, size_t bytes, int n, auto&& run) {  // 10 experts per call (one token of one layer), best and mean of the calls
        run(); double t0 = now(); int calls = 0; do { run(); ++calls; } while (now() - t0 < 1.0);
        const double s = (now() - t0) / calls / n; std::printf("%-28s %2d threads  %7.1f us per expert  %5.1f GB/s of weights\n", what, nt, s * 1e6, bytes / s / 1e9); };
    if (mode == "ncx") {
        ncx::NcxCpuExpertPool pool(nt, e8p.data()); if (!pool.force_isa(argv[2])) return 2;
        for (int c : codes) { if (const char* o = std::getenv("ONLY")) if (std::atoi(o) != c) continue;
            const size_t w2 = (mbytes(c, I, L) + 63) & ~63ull, sz = (w2 + mbytes(c, L, I) + 63) & ~63ull; const int N = (1u << 30) / sz / 10 * 10;
            uint8_t* buf = (uint8_t*)std::aligned_alloc(64, sz * N); fill(c, buf, I, L); fill(c, buf + w2, L, I); for (int i = 1; i < N; ++i) std::memcpy(buf + i * sz, buf, sz);
            std::vector<float> z(L), y(10 * L); for (auto& v : z) v = nd(rng); int at = 0; const uint16_t fl = c == DC_MX ? 0 : 3;
            bench((std::string(argv[2]) + " " + nm(c)).c_str(), sz, 10, [&] { ncx::NcxCpuExpertJob j[10]; for (int k = 0; k < 10; ++k) j[k] = {buf + (size_t)at * sz, (uint32_t)w2, (uint8_t)c, (uint8_t)c, fl, z.data(), nullptr, y.data() + k * L}, at = (at + 1) % N; pool.run(j, 10); });
            std::free(buf);
        }
        return 0;
    }
    using namespace strata::nemochonk;
    CpuMxfp4Pool pool(nt); const size_t m1 = mbytes(DC_MX, I, L), sz = (m1 + mbytes(DC_MX, L, I) + 63) & ~63ull; const int N = (1u << 30) / sz / 10 * 10;
    uint8_t* buf = (uint8_t*)std::aligned_alloc(64, sz * N); fill(DC_MX, buf, I, L); fill(DC_MX, buf + m1, L, I); for (int i = 1; i < N; ++i) std::memcpy(buf + i * sz, buf, sz);
    for (int cnt : {1, 8}) {
        std::vector<float> z(8 * L), y(8 * L); for (auto& v : z) v = nd(rng); int at = 0;
        bench((std::string(active_mxfp4_cpu_isa()) + " MXFP4, " + std::to_string(cnt) + " token(s)").c_str(), sz, 10, [&] { CpuExpertGroup g[10]; for (auto& e : g) { uint8_t* p = buf + (size_t)at * sz; at = (at + 1) % N; e.w1_packed = p; e.w1_scale = p + (size_t)I * (L / 2); e.w2_packed = p + m1; e.w2_scale = p + m1 + (size_t)L * (I / 2); e.count = cnt; for (int m = 0; m < cnt; ++m) e.token_idx[m] = m, e.weight[m] = 1; } pool.run_groups(g, 10, z.data(), y.data(), cnt, L, I, 16.f); });
    }
}
