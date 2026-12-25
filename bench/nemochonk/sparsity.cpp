// How sparse are the experts' inner activations on real inputs? Reads a trace (NCX_TRACE_EXPERTS) and the Ultra pack, takes the experts whose two matrices are MXFP4.
//   sparsity PACK.strata TRACE [max_calls]
// Prints the share of non-zero inner values, how concentrated each expert's active columns are, and what tiered storage would read from RAM per reply token.
#include "ncx_pack.hpp"
#include "nc_chonk_abi.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
int main(int c, char** v) {
    ncx::Pack pk; std::string err;
    if (!pk.open(v[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const size_t most = c > 3 ? std::atol(v[3]) : 60000;
    struct Call { int g; size_t z; };
    std::vector<Call> calls; std::vector<uint16_t> z; std::vector<double> uses(14336); long tokens = 0, all = 0;
    std::FILE* f = std::fopen(v[2], "rb"); int32_t h[4];
    while (std::fread(h, 4, 4, f) == 4) {
        std::vector<int32_t> ids((size_t)h[1] * 10); if (std::fread(ids.data(), 4, ids.size(), f) != ids.size()) break;
        const size_t at = z.size();
        if (h[2]) { z.resize(at + (size_t)h[1] * 768); if (std::fread(z.data() + at, 2, (size_t)h[1] * 768, f) != (size_t)h[1] * 768) break; }
        if (h[1] > 8 || !h[2]) { z.resize(at); continue; }
        if (h[0] == 0) tokens += h[1];
        for (size_t p = 0; p < ids.size(); ++p) {
            const int g = h[0] * 512 + ids[p]; uses[g] += 1; ++all;
            /* the rotation flags do not apply to MXFP4 */ if (pk.experts[g].c1 == 9 && pk.experts[g].c2 == 9) calls.push_back({g, at + p / 10 * 768});
        }
    }
    const size_t step = std::max<size_t>(1, calls.size() / most), n = calls.size() / step;
    std::printf("%ld reply tokens, %ld expert calls, %zu of them MXFP4 on both sides, %zu sampled\n", tokens, all, calls.size(), n);
    if (!n) return 1;
    std::vector<float> dens(n), small(n), grp(n); std::vector<std::vector<uint16_t>> col(14336); std::vector<uint32_t> ncall(14336);
    std::vector<std::vector<uint8_t>> act(n);
    std::atomic<size_t> next{0}; std::vector<std::thread> t;
    for (int i = 0; i < 12; ++i) t.emplace_back([&] {
        std::vector<float> x(768), a(4096); size_t k;
        while ((k = next++) < n) {
            const Call& q = calls[k * step];
            for (int j = 0; j < 768; ++j) { uint32_t b = (uint32_t)z[q.z + j] << 16; std::memcpy(&x[j], &b, 4); }
            const float* xs = x.data(); float* o = a.data();
            const uint8_t* e = pk.map + pk.experts[q.g].off;
            if (!chonk_rows(9, nullptr, e, 4096, 768, 0, 4096, &xs, 1, &o)) std::abort();
            int nz = 0, gz = 0; double sum = 0; act[k].assign(4096, 0); std::vector<float> s;
            for (int j = 0; j < 4096; ++j) if (a[j] > 0) { const float u = 16 * std::tanh(a[j] / 16), w = u * u; ++nz; act[k][j] = 1; s.push_back(w * w); sum += w * w; }
            for (int j = 0; j < 128; ++j) { int any = 0; for (int i2 = 0; i2 < 32; ++i2) any |= act[k][j * 32 + i2]; gz += any; }
            std::sort(s.begin(), s.end()); double r = 0; int sm = 0; while (sm < (int)s.size() && r + s[sm] < 1e-6 * sum) r += s[sm++];   // values that together carry 1e-6 of the energy (1e-3 relative L2)
            dens[k] = nz / 4096.f; small[k] = (nz - sm) / 4096.f; grp[k] = gz / 128.f;
        }
    });
    for (auto& x : t) x.join();
    auto show = [&](const char* w, std::vector<float> d) { double m = 0; for (float q : d) m += q; std::sort(d.begin(), d.end()); std::printf("%-46s mean %.4f  p10 %.4f  p50 %.4f  p90 %.4f  max %.4f\n", w, m / d.size(), d[d.size() / 10], d[d.size() / 2], d[d.size() * 9 / 10], d.back()); return m / d.size(); };
    const double d = show("non-zero inner values", dens); show("  without the smallest (1e-3 rel. L2, lossy)", small); show("groups of 32 columns with any non-zero", grp);
    for (size_t k = 0; k < n; ++k) { auto& w = col[calls[k * step].g]; if (w.empty()) w.assign(4096, 0); ++ncall[calls[k * step].g]; for (int j = 0; j < 4096; ++j) w[j] += act[k][j]; }
    double cov[4] = {}, tot = 0; int ne = 0;
    for (int g = 0; g < 14336; ++g) if (ncall[g] >= 16) { auto w = col[g]; std::sort(w.rbegin(), w.rend()); double s = 0; int j = 0; const int at[4] = {512, 1024, 2048, 3072}; for (int q = 0; q < 4; ++q) { for (; j < at[q]; ++j) s += w[j]; cov[q] += s; } for (; j < 4096; ++j) s += w[j]; tot += s; ++ne; }
    if (tot > 0) std::printf("%d experts with 16+ calls: their most active 512 / 1024 / 2048 / 3072 columns hold %.1f / %.1f / %.1f / %.1f %% of the non-zeros\n", ne, 100 * cov[0] / tot, 100 * cov[1] / tot, 100 * cov[2] / tot, 100 * cov[3] / tot);
    // Tiers: full expert on the cards (3.34 MB, reads 0), W1 only (half, RAM reads the active columns + exponents), none. Best split for this trace, experts by use.
    std::sort(uses.rbegin(), uses.rend());
    const double M = 1671168, w2 = d * 1572864 + 98304;
    std::printf("RAM read per reply token, MB (experts sorted by use in this trace)\n  slots |  today: full or none | + W2 by columns | + W1-only tier (best split)\n");
    for (int S : {6500, 7882, 9000, 10500}) {
        double a = 0, b = 0, best = 1e99; int bf = 0;
        for (int g = S; g < 14336; ++g) a += uses[g] * 2 * M, b += uses[g] * (M + w2);
        for (int full = 0; full <= S; full += 50) { const int half = std::min(14336 - full, 2 * (S - full)); double r = 0; for (int g = full; g < 14336; ++g) r += uses[g] * (g < full + half ? w2 : M + w2); if (r < best) best = r, bf = full; }
        std::printf("  %5d | %8.1f | %8.1f | %8.1f with %d full, %d W1-only\n", S, a / tokens / 1e6, b / tokens / 1e6, best / tokens / 1e6, bf, std::min(14336 - bf, 2 * (S - bf)));
    }
}
