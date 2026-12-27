// where a file's pages lie in RAM, by 2 GB of physical address (needs root for the page numbers; reads only): where FILE
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
int main(int c, char** v) {
    int f = open(v[1], O_RDONLY); struct stat s; fstat(f, &s);
    volatile char* p = mmap(0, s.st_size, PROT_READ, MAP_SHARED, f, 0);
    size_t n = s.st_size / 4096; uint64_t* m = malloc(8 * 65536); size_t by[64] = {0}, none = 0, run = 0; uint64_t last = 0;
    int g = open("/proc/self/pagemap", O_RDONLY);
    for (size_t i = 0; i < n; i += 65536) {
        size_t k = n - i < 65536 ? n - i : 65536;
        for (size_t j = 0; j < k; ++j) (void) p[(i + j) * 4096];
        if (pread(g, m, 8 * k, ((uintptr_t) p / 4096 + i) * 8) != (ssize_t) (8 * k)) return 1;
        for (size_t j = 0; j < k; ++j) { uint64_t a = m[j] & ((1ull << 55) - 1); if (!a) { ++none; continue; } by[(a >> 19) & 63]++; run += a == last + 1; last = a; }
    }
    size_t fast = 0; for (int i = 0; i < 64; ++i) if (by[i]) { printf("%3d-%3d GB %5.1f %%\n", 2 * i, 2 * i + 2, 100.0 * by[i] / n); if (i >= 2 && i < 34) fast += by[i]; }
    printf("%.1f %% between 4 and 68 GB, %.1f %% follow the page before, %zu unknown of %zu\n", 100.0 * fast / n, 100.0 * run / n, none, n);
}
