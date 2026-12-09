// cpu_hw.c - M0.2 CPU / memory characterisation for 2x Xeon X5680 (Westmere-EP, SSE4.2 only). Prints JSON.
//
// build: gcc -O2 -march=westmere -pthread -o cpu_hw cpu_hw.c
// run:   ./cpu_hw [--quick]          (machine otherwise idle)
//
// The kernel sees ONE NUMA node (no SRAT from Apple firmware), so locality is measured, not queried:
//   bw        read bandwidth for thread sets: 1 core, one socket (6 cores), both sockets (12 cores), all 24 threads.
//             Each thread first-touches its own slice ("local" placement as far as Linux can tell).
//   cross     buffer first-touched by socket A threads, read by socket B threads (and vice versa).
//   latency   random pointer chase over 1 GiB, from a core on each socket, on buffers touched on each socket.
//   locality  (SUPERSEDED by numa_probe.c: 2 MiB regions fit in L3, so this measures cache, not DRAM)
//             a 2 GiB buffer first-touched by one thread on socket 0, then per 2 MiB region: chase latency
//             from a socket-0 core vs a socket-1 core. A bimodal ratio means memory is per socket;
//             a flat ratio near 1 means firmware interleaving.
//   sse       per-core throughput of PMADDUBSW+PMADDWD (int8 dot) and MULPS+ADDPS (fp32), registers only.
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>

static int quick = 0;
static int ncpu, sock_of[256], core_of[256];

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void pin(int cpu) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
static int rd_int(const char* p) { FILE* f = fopen(p, "r"); int v = -1; if (f) { if (fscanf(f, "%d", &v) != 1) v = -1; fclose(f); } return v; }

static void topo(void) {
    char p[256];
    ncpu = 0;
    for (int c = 0; c < 256; c++) {
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", c);
        int s = rd_int(p); if (s < 0) break;
        sock_of[c] = s;
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/core_id", c);
        core_of[c] = rd_int(p);
        ncpu++;
    }
}
// first `n` cpus of socket s, physical cores first (one hyperthread per core), then siblings
static int pick(int s, int n, int smt, int* out) {
    int k = 0, seen[64] = {0};
    for (int pass = 0; pass < 2 && k < n; pass++)
        for (int c = 0; c < ncpu && k < n; c++) {
            if (s >= 0 && sock_of[c] != s) continue;
            int key = sock_of[c] * 32 + core_of[c];
            if (pass == 0 && seen[key]) continue;
            if (pass == 1 && !smt) break;
            if (pass == 1) { int dup = 0; for (int i = 0; i < k; i++) if (out[i] == c) dup = 1; if (dup) continue; }
            seen[key] = 1; out[k++] = c;
        }
    return k;
}

// ------------------------------------------------------------------ bandwidth
typedef struct { int cpu; char* buf; size_t bytes; int touch; double secs; pthread_barrier_t* bar; int reps; } bw_arg;
static void* bw_thread(void* p) {
    bw_arg* a = p; pin(a->cpu);
    if (a->touch) memset(a->buf, 1, a->bytes);
    pthread_barrier_wait(a->bar);
    __m128i acc = _mm_setzero_si128();
    double t0 = now();
    for (int r = 0; r < a->reps; r++)
        for (size_t i = 0; i < a->bytes; i += 64) {
            const __m128i* q = (const __m128i*)(a->buf + i);
            acc = _mm_add_epi64(acc, _mm_add_epi64(_mm_add_epi64(_mm_load_si128(q), _mm_load_si128(q + 1)),
                                                   _mm_add_epi64(_mm_load_si128(q + 2), _mm_load_si128(q + 3))));
        }
    a->secs = now() - t0;
    volatile long sink = _mm_cvtsi128_si64(acc); (void)sink;
    return NULL;
}
// readers[i] read slice i; touchers[i] (if given) first-touch slice i before (placement), else readers touch
static double bw_run(int n, const int* readers, const int* touchers, size_t per_thread) {
    pthread_t th[64]; bw_arg a[64]; pthread_barrier_t bar;
    char* buf = aligned_alloc(4096, per_thread * n);
    if (touchers) {
        pthread_barrier_init(&bar, NULL, n);
        for (int i = 0; i < n; i++) { a[i] = (bw_arg){touchers[i], buf + i * per_thread, per_thread, 1, 0, &bar, 0}; pthread_create(&th[i], NULL, bw_thread, &a[i]); }
        for (int i = 0; i < n; i++) pthread_join(th[i], NULL);
        pthread_barrier_destroy(&bar);
    }
    int reps = quick ? 2 : 5;
    pthread_barrier_init(&bar, NULL, n);
    for (int i = 0; i < n; i++) { a[i] = (bw_arg){readers[i], buf + i * per_thread, per_thread, touchers ? 0 : 1, 0, &bar, reps}; pthread_create(&th[i], NULL, bw_thread, &a[i]); }
    double worst = 0;
    for (int i = 0; i < n; i++) { pthread_join(th[i], NULL); if (a[i].secs > worst) worst = a[i].secs; }
    pthread_barrier_destroy(&bar);
    free(buf);
    return (double)per_thread * n * reps / worst / 1e9;
}

// ------------------------------------------------------------------ latency
static void** make_chase(char* buf, size_t bytes, size_t stride, unsigned seed) {
    size_t n = bytes / stride; size_t* idx = malloc(n * sizeof *idx);
    for (size_t i = 0; i < n; i++) idx[i] = i;
    srand(seed);
    for (size_t i = n - 1; i > 0; i--) { size_t j = ((size_t)rand() << 16 ^ rand()) % (i + 1); size_t t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    for (size_t i = 0; i < n; i++) *(void**)(buf + idx[i] * stride) = buf + idx[(i + 1) % n] * stride;
    void** start = (void**)(buf + idx[0] * stride);
    free(idx);
    return start;
}
static double chase_ns(void** p, long steps) {
    // barriers: without them GCC sinks the (side-effect-free) chase past the second clock read
    __asm__ volatile("" : "+r"(p) :: "memory");
    double t0 = now();
    __asm__ volatile("" : "+r"(p) :: "memory");
    for (long i = 0; i < steps; i++) p = (void**)*p;
    __asm__ volatile("" : "+r"(p) :: "memory");
    double t = now() - t0;
    volatile void* sink = p; (void)sink;
    return t / steps * 1e9;
}
typedef struct { int cpu; char* buf; size_t bytes; double ns; int mode; void** start; long steps; } lat_arg;
static void* lat_thread(void* p) {
    lat_arg* a = p; pin(a->cpu);
    if (a->mode == 0) { memset(a->buf, 0, a->bytes); a->start = make_chase(a->buf, a->bytes, 128, 7); }
    else a->ns = chase_ns(a->start, a->steps);
    return NULL;
}
static void run_on(int cpu, lat_arg* a) { pthread_t t; a->cpu = cpu; pthread_create(&t, NULL, lat_thread, a); pthread_join(t, NULL); }

// ------------------------------------------------------------------ sse throughput (registers only)
static double sse_int8_gops(void) {
    __m128i a = _mm_set1_epi8(3), b = _mm_set1_epi8(-2), one = _mm_set1_epi16(1);
    __m128i c0 = _mm_setzero_si128(), c1 = c0, c2 = c0, c3 = c0;
    long it = quick ? 20000000 : 100000000;
    double t0 = now();
    for (long i = 0; i < it; i++) {
        c0 = _mm_add_epi32(c0, _mm_madd_epi16(_mm_maddubs_epi16(a, b), one));
        c1 = _mm_add_epi32(c1, _mm_madd_epi16(_mm_maddubs_epi16(b, a), one));
        c2 = _mm_add_epi32(c2, _mm_madd_epi16(_mm_maddubs_epi16(a, a), one));
        c3 = _mm_add_epi32(c3, _mm_madd_epi16(_mm_maddubs_epi16(b, b), one));
        __asm__ volatile("" : "+x"(a), "+x"(b));
    }
    double t = now() - t0;
    volatile int s = _mm_cvtsi128_si32(_mm_add_epi32(_mm_add_epi32(c0, c1), _mm_add_epi32(c2, c3))); (void)s;
    return it * 4.0 * 32 / t / 1e9;  // 16 int8 MACs = 32 ops per pmaddubsw chain
}
static double sse_fp32_gflops(void) {
    __m128 a = _mm_set1_ps(1.0001f), b = _mm_set1_ps(0.9999f);
    __m128 c0 = _mm_set1_ps(1), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0;
    long it = quick ? 20000000 : 100000000;
    double t0 = now();
    for (long i = 0; i < it; i++) {
        c0 = _mm_add_ps(_mm_mul_ps(c0, a), b); c1 = _mm_add_ps(_mm_mul_ps(c1, a), b); c2 = _mm_add_ps(_mm_mul_ps(c2, a), b);
        c3 = _mm_add_ps(_mm_mul_ps(c3, a), b); c4 = _mm_add_ps(_mm_mul_ps(c4, a), b); c5 = _mm_add_ps(_mm_mul_ps(c5, a), b);
        __asm__ volatile("" : "+x"(a), "+x"(b));
    }
    double t = now() - t0;
    volatile float s = _mm_cvtss_f32(_mm_add_ps(_mm_add_ps(c0, c1), _mm_add_ps(_mm_add_ps(c2, c3), _mm_add_ps(c4, c5)))); (void)s;
    return it * 6.0 * 8 / t / 1e9;
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "--quick")) quick = 1;
    topo();
    int s0[32], s1[32], all[64], n;
    printf("{\"tool\":\"cpu_hw\",\"quick\":%d,\"ncpu\":%d,\"socket_of\":[", quick, ncpu);
    for (int c = 0; c < ncpu; c++) printf("%s%d", c ? "," : "", sock_of[c]);
    printf("],\"core_of\":[");
    for (int c = 0; c < ncpu; c++) printf("%s%d", c ? "," : "", core_of[c]);
    printf("]");
    size_t per = (size_t)(quick ? 128 : 512) << 20;
    // ---- bandwidth
    printf(",\"bw_gbs\":{");
    pick(0, 1, 0, s0); printf("\"1core_s0\":%.2f", bw_run(1, s0, NULL, per));
    pick(1, 1, 0, s1); printf(",\"1core_s1\":%.2f", bw_run(1, s1, NULL, per));
    for (int k = 2; k <= 6; k += 2) { pick(0, k, 0, s0); printf(",\"%dcores_s0\":%.2f", k, bw_run(k, s0, NULL, per)); }
    pick(1, 6, 0, s1); printf(",\"6cores_s1\":%.2f", bw_run(6, s1, NULL, per));
    n = pick(-1, 12, 0, all); printf(",\"12cores_both\":%.2f", bw_run(n, all, NULL, per));
    n = pick(-1, 24, 1, all); printf(",\"24threads_smt\":%.2f", bw_run(n, all, NULL, per / 2));
    pick(0, 12, 1, s0); printf(",\"12threads_s0_smt\":%.2f", bw_run(12, s0, NULL, per / 2));
    printf("}");
    // ---- cross: touched on one socket, read from the other
    pick(0, 6, 0, s0); pick(1, 6, 0, s1);
    printf(",\"cross_gbs\":{\"touch_s0_read_s0\":%.2f", bw_run(6, s0, s0, per));
    printf(",\"touch_s0_read_s1\":%.2f", bw_run(6, s1, s0, per));
    printf(",\"touch_s1_read_s1\":%.2f", bw_run(6, s1, s1, per));
    printf(",\"touch_s1_read_s0\":%.2f}", bw_run(6, s0, s1, per));
    // ---- latency (1 GiB chase, 128 B stride)
    {
        size_t bytes = (size_t)1 << 30; long steps = quick ? 2000000 : 10000000;
        printf(",\"latency_ns\":{");
        for (int t = 0; t < 2; t++) {
            lat_arg a = {0, aligned_alloc(4096, bytes), bytes, 0, 0, NULL, steps};
            run_on(t == 0 ? s0[0] : s1[0], &a);
            a.mode = 1;
            run_on(s0[0], &a); double l0 = a.ns;
            run_on(s1[0], &a); double l1 = a.ns;
            printf("%s\"touch_s%d_from_s0\":%.1f,\"touch_s%d_from_s1\":%.1f", t ? "," : "", t, l0, t, l1);
            free(a.buf);
        }
        printf("}");
    }
    // ---- locality map: per 2 MiB region, chase latency from s0 vs s1
    {
        size_t region = 2 << 20, nreg = quick ? 64 : 1024;   // 2 GiB
        char* buf = aligned_alloc(region, region * nreg);
        pin(s0[0]);                     // first touch from a socket-0 core
        memset(buf, 0, region * nreg);
        int hist[20] = {0}; double rsum = 0;
        for (size_t r = 0; r < nreg; r++) {
            void** st = make_chase(buf + r * region, region, 128, (unsigned)r + 1);
            lat_arg b = {0, NULL, 0, 0, 1, st, 20000};
            run_on(s0[0], &b); run_on(s0[0], &b); double l0 = b.ns;
            run_on(s1[0], &b); run_on(s1[0], &b); double l1 = b.ns;
            double ratio = l1 / l0; rsum += ratio;
            int bin = (int)((ratio - 0.5) * 10); if (bin < 0) bin = 0; if (bin > 19) bin = 19; hist[bin]++;
        }
        printf(",\"locality\":{\"regions\":%zu,\"region_bytes\":%zu,\"mean_ratio_s1_over_s0\":%.3f,\"hist_ratio_0.5_step0.1\":[", nreg, region, rsum / nreg);
        for (int i = 0; i < 20; i++) printf("%s%d", i ? "," : "", hist[i]);
        printf("]}");
        free(buf);
    }
    // ---- sse throughput, one core
    pin(s0[0]);
    printf(",\"sse_per_core\":{\"int8_dot_gops\":%.2f,\"fp32_gflops\":%.2f}", sse_int8_gops(), sse_fp32_gflops());
    printf("}\n");
    return 0;
}
