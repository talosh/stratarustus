// numa_probe.c - which socket owns which physical memory? (M0.2; the kernel sees one NUMA node, no SRAT)
//
// build: gcc -O2 -march=westmere -pthread -o numa_probe numa_probe.c
// run:   sudo ./numa_probe [GiB=24] [samples=3000] > out.json      (root: /proc/self/pagemap PFNs)
//
// Allocates GiB of anonymous memory (THP hinted), reads each 2 MiB chunk's physical address, then for sampled
// chunks measures COLD DRAM latency from a socket-0 core and from a socket-1 core: 256 random cache lines of the
// chunk are flushed (clflush), then chased once in random order. Prints one JSON line per sampled chunk:
// {"phys_gib":..,"s0_ns":..,"s1_ns":..} inside an array, plus 1 GiB-bin medians of the s1/s0 ratio.
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <emmintrin.h>

#define CHUNK (2ul << 20)
#define LINES 256

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void pin(int cpu) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
static int rd_int(const char* p) { FILE* f = fopen(p, "r"); int v = -1; if (f) { if (fscanf(f, "%d", &v) != 1) v = -1; fclose(f); } return v; }

static uint64_t pfn_of(int fd, void* va) {
    uint64_t e = 0;
    if (pread(fd, &e, 8, ((uintptr_t)va / 4096) * 8) != 8) return 0;
    if (!(e >> 63)) return 0;              // not present
    return e & ((1ull << 55) - 1);
}

typedef struct { char* chunk; uint32_t* order; int cpu; double ns; } job;

// build a random cycle over LINES lines of the chunk (line i at offset order[i]*64*... spread over the 2 MiB)
static void* measure(void* p) {
    job* j = p; pin(j->cpu);
    char* c = j->chunk;
    for (int i = 0; i < LINES; i++) _mm_clflush(c + (size_t)j->order[i] * 4096 + (j->order[i] % 64) * 64);
    _mm_mfence();
    void** first = (void**)(c + (size_t)j->order[0] * 4096 + (j->order[0] % 64) * 64);
    void** q = first;
    __asm__ volatile("" : "+r"(q) :: "memory");
    double t0 = now();
    __asm__ volatile("" : "+r"(q) :: "memory");
    for (int i = 0; i < LINES; i++) q = (void**)*q;
    __asm__ volatile("" : "+r"(q) :: "memory");
    j->ns = (now() - t0) / LINES * 1e9;
    volatile void* sink = q; (void)sink;
    return NULL;
}

static double run_on(int cpu, char* chunk, uint32_t* order) {
    job j = {chunk, order, cpu, 0}; pthread_t t;
    pthread_create(&t, NULL, measure, &j); pthread_join(t, NULL);
    return j.ns;
}

int main(int argc, char** argv) {
    size_t gib = argc > 1 ? strtoul(argv[1], 0, 10) : 24;
    int samples = argc > 2 ? atoi(argv[2]) : 3000;
    int c0 = -1, c1 = -1;
    char p[128];
    for (int c = 0; c < 256 && (c0 < 0 || c1 < 0); c++) {
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", c);
        int s = rd_int(p); if (s < 0) break;
        if (s == 0 && c0 < 0) c0 = c;
        if (s == 1 && c1 < 0) c1 = c;
    }
    size_t bytes = gib << 30, n = bytes / CHUNK;
    char* buf = mmap(NULL, bytes + CHUNK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { perror("mmap"); return 1; }
    buf = (char*)(((uintptr_t)buf + CHUNK - 1) & ~(CHUNK - 1));
    madvise(buf, bytes, MADV_HUGEPAGE);
    memset(buf, 0, bytes);
    int fd = open("/proc/self/pagemap", O_RDONLY);
    if (fd < 0) { perror("pagemap"); return 1; }
    // a random cycle over LINES distinct 4 KiB pages of a chunk, one line per page (defeats the adjacent-line prefetcher)
    uint32_t order[LINES];
    for (int i = 0; i < LINES; i++) order[i] = i * (512 / LINES);
    srand(1);
    for (int i = LINES - 1; i > 0; i--) { int k = rand() % (i + 1); uint32_t t = order[i]; order[i] = order[k]; order[k] = t; }
    double bin_r[256][64]; int bin_n[256] = {0};
    printf("{\"tool\":\"numa_probe\",\"gib\":%zu,\"cpu_s0\":%d,\"cpu_s1\":%d,\"chunks\":[", gib, c0, c1);
    int nonzero = 0;
    for (int s = 0; s < samples; s++) {
        size_t ci = (size_t)rand() % n;
        char* ch = buf + ci * CHUNK;
        for (int i = 0; i < LINES; i++) {
            void** at = (void**)(ch + (size_t)order[i] * 4096 + (order[i] % 64) * 64);
            uint32_t nx = order[(i + 1) % LINES];
            *at = ch + (size_t)nx * 4096 + (nx % 64) * 64;
        }
        uint64_t pfn = pfn_of(fd, ch);
        if (pfn) nonzero = 1;
        double phys = pfn * 4096.0 / (1ull << 30);
        double l0 = 1e9, l1 = 1e9;
        for (int r = 0; r < 3; r++) {   // min of 3 cold passes each
            double a = run_on(c0, ch, order), b = run_on(c1, ch, order);
            if (a < l0) l0 = a;
            if (b < l1) l1 = b;
        }
        printf("%s{\"phys_gib\":%.3f,\"s0_ns\":%.1f,\"s1_ns\":%.1f}", s ? "," : "", phys, l0, l1);
        int b = (int)phys; if (b > 255) b = 255;
        if (bin_n[b] < 64) bin_r[b][bin_n[b]++] = l1 / l0;
    }
    printf("],\"pfn_visible\":%d,\"bins\":[", nonzero);
    int first = 1;
    for (int b = 0; b < 256; b++) {
        if (!bin_n[b]) continue;
        double* r = bin_r[b]; int k = bin_n[b];
        for (int i = 1; i < k; i++) for (int j = i; j > 0 && r[j - 1] > r[j]; j--) { double t = r[j]; r[j] = r[j - 1]; r[j - 1] = t; }
        printf("%s{\"gib\":%d,\"n\":%d,\"median_s1_over_s0\":%.3f}", first ? "" : ",", b, k, r[k / 2]);
        first = 0;
    }
    printf("]}\n");
    return 0;
}
