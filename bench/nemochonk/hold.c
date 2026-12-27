// takes all free memory in 2 MB pages and keeps what lies outside [FROM, TO) GB of physical address, so that whoever allocates next gets pages from inside; until killed. Root (page numbers).
// hold FROM TO [LEAVE_MB]
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
static long meminfo(const char* k) { char l[128]; long v = 0; FILE* f = fopen("/proc/meminfo", "r"); while (fgets(l, sizeof l, f)) if (!strncmp(l, k, strlen(k))) v = atol(l + strlen(k) + 1); fclose(f); return v; }
int main(int c, char** v) {
    const uint64_t from = strtoull(v[1], 0, 10) << 18, to = strtoull(v[2], 0, 10) << 18; const long leave = (c > 3 ? atol(v[3]) : 2048) << 10;
    int g = open("/proc/self/pagemap", O_RDONLY); size_t kept = 0, given = 0, small = 0, max = 100ull << 9; char** keep = malloc(sizeof(char*) * max); char** back = malloc(sizeof(char*) * max);
    char* p = mmap(0, max << 21, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    p = (char*) (((uintptr_t) p + (2 << 20) - 1) & ~((uintptr_t) (2 << 20) - 1));
    madvise(p, (max - 1) << 21, MADV_HUGEPAGE);
    for (size_t i = 0; i + 1 < max && meminfo("MemFree") > leave; ++i) {
        char* q = p + (i << 21); uint64_t m;
        for (size_t j = 0; j < 2 << 20; j += 4096) q[j] = 1;
        if (pread(g, &m, 8, (uintptr_t) q / 4096 * 8) != 8) return 1;
        const uint64_t a = m & ((1ull << 55) - 1), b = (pread(g, &m, 8, (uintptr_t) (q + (2 << 20) - 4096) / 4096 * 8), m & ((1ull << 55) - 1));
        if (b != a + 511) ++small;
        if (a >= from && a < to) back[given++] = q; else keep[kept++] = q;
    }
    for (size_t i = 0; i < given; ++i) madvise(back[i], 2 << 20, MADV_DONTNEED);
    printf("holding %.1f GB outside, gave back %.1f GB inside, %zu not huge; free now %.1f GB\n", kept / 512.0, given / 512.0, small, meminfo("MemFree") / 1048576.0); fflush(stdout);
    pause();
}
