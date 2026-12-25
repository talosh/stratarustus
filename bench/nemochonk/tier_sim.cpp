// Replays a routing trace (NCX_TRACE_EXPERTS) through an online cache of expert HALVES and prices it in bytes read from RAM.
//   tier_sim TRACE UNITS     UNITS = cache size in half experts (1.67 MB; 16 GB cards: 2 x 7882)
// A unit is W1 or W2 of an expert. Missing W1: the CPU reads it whole. Missing W2: the CPU reads its active columns (`cols`) or all of it (`rows`).
// Heat = decayed uses per reply token. A unit is worth heat x bytes it saves per use; a miss is promoted (copied over PCIe) when
// its worth - the least valuable unit's worth (heat = uses within about a half-life) > kappa x its size. The first quarter of the trace only warms the heat.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
struct Step { int slot, T; std::vector<int> e; std::vector<int> n; };
int main(int c, char** v) {
    std::vector<Step> st; int32_t h[4]; std::FILE* f = std::fopen(v[1], "rb"); const int U = std::atoi(v[2]); long rows = 0;
    while (f && std::fread(h, 4, 4, f) == 4) { std::vector<int32_t> id((size_t)h[1] * 10); if (std::fread(id.data(), 4, id.size(), f) != id.size()) break; if (h[2]) std::fseek(f, (long)h[1] * 1536, SEEK_CUR);
        std::sort(id.begin(), id.end()); Step s{h[0], h[1], {}, {}}; for (int e : id) { if (s.e.empty() || s.e.back() != e + 512 * h[0]) s.e.push_back(e + 512 * h[0]), s.n.push_back(0); ++s.n.back(); } if (h[1] <= 8 && !h[0]) rows += h[1]; st.push_back(std::move(s)); }
    const double M = 1.671168, W2 = 0.1623 * 1.572864 + 0.098304;
    struct Cfg { bool halves, cols; double hl, kappa, pp; }; std::vector<Cfg> cf;
    for (int m = 0; m < 3; ++m) for (double hl : {64., 128., 256., 512., 1024.}) for (double k : {0., 0.5, 1., 2., 4.}) for (double pp : {0., 0.1, 0.3}) cf.push_back({m == 2, m >= 1, hl, k, pp});
    std::vector<double> cpu(cf.size()), pci(cf.size()), full(cf.size()), half(cf.size()); std::vector<std::thread> t;
    for (int w = 0; w < 10; ++w) t.emplace_back([&, w] { for (size_t q = w; q < cf.size(); q += 10) {
        const Cfg& C = cf[q]; const double s2 = C.cols ? W2 : M;
        std::vector<double> heat(14336, 1e-6); std::vector<uint8_t> in(28672); std::vector<int> order; double scale = 1; long done = 0, seen = 0; double nf = 0, nh = 0, need = 0; size_t vi = 0; bool live = false;
        // worth of a unit; whole experts: both halves carry the mean worth, so they move together
        auto val = [&](int u) { const double x = heat[u >> 1]; return C.halves ? x * (u & 1 ? s2 : M) : x * (M + s2) / 2; };
        auto rank = [&] { order.clear(); for (int u = 0; u < 28672; ++u) if (in[u]) order.push_back(u); const size_t k = std::min<size_t>(order.size(), 600); std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) { const double x = val(a), y = val(b); return x != y ? x < y : a < b; }); order.resize(k); vi = 0; };
        for (const Step& s : st) {
            const bool dec = s.T <= 8;
            if (s.slot == 0) { if (dec) { seen += s.T; scale *= std::pow(0.5, -s.T / C.hl); if (scale > 1e12) { for (auto& x : heat) x /= scale; scale = 1; } }
                if (!live && seen > rows / 4) { live = true; std::vector<int> all(28672); for (int i = 0; i < 28672; ++i) all[i] = i; std::sort(all.begin(), all.end(), [&](int a, int b) { const double x = val(a), y = val(b); return x != y ? x > y : a < b; }); for (int i = 0; i < U; ++i) in[all[i]] = 1; }
                if (live) rank(); }
            for (size_t i = 0; i < s.e.size(); ++i) heat[s.e[i]] += dec ? scale * s.n[i] : C.pp > 0 ? scale * C.pp * C.hl * s.n[i] / std::max(s.T, 64) : 0;
            if (!dec || !live) continue;
            if (s.slot == 0) done += s.T;
            for (int e : s.e) { need += 1; const bool a = in[2 * e], b = in[2 * e + 1]; nf += a && b; nh += a && !b;
                auto promote = [&](int u, int units) { double worst = 0; if (vi + units > order.size()) return false; for (int k = 0; k < units; ++k) worst = std::max(worst, val(order[vi + k]));
                    if (!((val(u) - worst) / scale > C.kappa * M)) return false; for (int k = 0; k < units; ++k) in[order[vi++]] = 0; for (int k = 0; k < units; ++k) in[u + k] = 1; pci[q] += units * M; return true; };
                if (C.halves) { if (!a && !promote(2 * e, 1)) cpu[q] += M; if (!b && !promote(2 * e + 1, 1)) cpu[q] += s2; }
                else if (!a && !promote(2 * e, 2)) cpu[q] += M + s2; }
        }
        cpu[q] /= done; pci[q] /= done; full[q] = nf / need; half[q] = nh / need; } });
    for (auto& x : t) x.join();
    const char* nm[3] = {"whole experts, W2 by rows", "whole experts, W2 by columns", "halves, W2 by columns"};
    for (int m = 0; m < 3; ++m) { std::vector<size_t> ix; for (size_t q = 0; q < cf.size(); ++q) if ((cf[q].halves ? 2 : cf[q].cols ? 1 : 0) == m) ix.push_back(q);
        // lower bound of the time per token: all RAM traffic at 23 GB/s, or the copies at 11.8 GB/s
        auto ms = [&](size_t q) { return std::max((cpu[q] + pci[q]) / 23, pci[q] / 11.8); }; std::sort(ix.begin(), ix.end(), [&](size_t a, size_t b) { return ms(a) < ms(b); });
        std::printf("%s\n", nm[m]); for (int k = 0; k < 3; ++k) { const size_t q = ix[k]; std::printf("  half-life %3.0f kappa %.2f prompt heat %.1f: CPU reads %5.1f MB + copies %5.1f MB a token, >= %.2f ms; complete in VRAM %.1f %%, W1 only %.1f %%\n", cf[q].hl, cf[q].kappa, cf[q].pp, cpu[q], pci[q], ms(q), 100 * full[q], 100 * half[q]); } }
}
