// Which socket owns each cache line of a 2 MiB huge page? No root needed: times one uncached load per line from a core on each socket (minimum of several tries).
// gcc -O2 -march=westmere -pthread; ./linehome [pages]
#define _GNU_SOURCE
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <x86intrin.h>
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); sched_setaffinity(0, sizeof s, &s); for (volatile int i = 0; i < 1000000; ++i); }
static int pkg(int c) { char b[99]; sprintf(b, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", c); FILE* f = fopen(b, "r"); int v = -1; if (f) { if (fscanf(f, "%d", &v) != 1) v = -1; fclose(f); } return v; }
enum { L = 32768 };
static uint16_t t[2][L];
int main(int c, char** v) {
    int np = c > 1 ? atoi(v[1]) : 12, cpu[2] = {-1, -1};
    for (int i = 0; i < 24; ++i) { int p = pkg(i); if (p >= 0 && p < 2 && cpu[p] < 0) cpu[p] = i; }
    size_t H = 2 << 20; char* m = mmap(0, H * (np + 1), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); m = (char*)(((uintptr_t)m + H - 1) & ~(H - 1));
    madvise(m, H * np, MADV_HUGEPAGE); memset(m, 1, H * np);
    static int ord[L]; for (int i = 0; i < L; ++i) ord[i] = i; for (int i = L - 1; i > 0; --i) { int j = rand() % (i + 1), x = ord[i]; ord[i] = ord[j]; ord[j] = x; }
    for (int p = 0; p < np; ++p) {
        char* b = m + H * p;
        for (int s = 0; s < 2; ++s) { pin(cpu[s]); for (int i = 0; i < L; ++i) t[s][i] = 65535;
            for (int r = 0; r < 7; ++r) for (int k = 0; k < L; ++k) { char* a = b + 64 * ord[k]; unsigned x; _mm_clflush(a); _mm_mfence(); _mm_lfence(); uint64_t t0 = __rdtsc(); _mm_lfence(); (void)*(volatile char*)a; uint64_t t1 = __rdtscp(&x); _mm_lfence(); uint64_t d = t1 - t0; if (d < t[s][ord[k]]) t[s][ord[k]] = d; } }
        // home of a line = the socket that reaches it faster; then test how well single address bits (and pairs xor-ed) predict it
        int h1 = 0; double a0 = 0, a1 = 0; static uint8_t h[L]; for (int i = 0; i < L; ++i) { h[i] = t[1][i] < t[0][i]; h1 += h[i]; a0 += t[0][i]; a1 += t[1][i]; }
        double best = 0; int bi = 0, bj = 0; for (int i = 6; i < 21; ++i) for (int j = i; j < 21; ++j) { int q = 0; for (int k = 0; k < L; ++k) { int bit = (k >> (i - 6)) & 1; if (j != i) bit ^= (k >> (j - 6)) & 1; q += bit == h[k]; } double f = q > L / 2 ? (double)q / L : 1 - (double)q / L; if (f > best) best = f, bi = i, bj = j; }
        printf("page %2d: %5.1f %% of lines nearer socket 1; mean cycles from s0 %.0f, from s1 %.0f; best predictor address bit %d%s", p, 100. * h1 / L, a0 / L, a1 / L, bi, bj == bi ? "" : " xor "); if (bj != bi) printf("%d", bj); printf(" (%.1f %%); first 32 lines ", 100 * best); for (int i = 0; i < 32; ++i) putchar('0' + h[i]); putchar('\n');
    }
    FILE* f = fopen("/proc/self/smaps_rollup", "r"); char l[200]; while (f && fgets(l, 200, f)) if (strstr(l, "AnonHuge")) fputs(l, stdout);
}
