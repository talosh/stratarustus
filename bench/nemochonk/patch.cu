// can a range that is mapped from a tmpfs file in 2 MB pieces in any order be page-locked, and is copying from it as fast? patch GB
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e = (x); if (e) { printf("%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c, char** v) {
    const size_t P = 2 << 20, n = (size_t) atoi(v[1]) * 512; uint8_t* dev; CK(cudaMalloc(&dev, P * 64));
    for (int mode = 0; mode < 2; ++mode) {
        int f = memfd_create("t", 0); if (ftruncate(f, 2 * n * P)) return 1;
        std::vector<int> at(n); for (size_t i = 0; i < n; ++i) at[i] = mode ? 2 * i : i; if (mode) std::shuffle(at.begin(), at.end(), std::mt19937(1));
        double t0 = now(); if (fallocate(f, 0, 0, (mode ? 1 : 1) * n * P)) return 1; printf("mode %d: fallocate %.2f s", mode, now() - t0);
        uint8_t* p = (uint8_t*) mmap(0, n * P, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); t0 = now();
        for (size_t i = 0; i < n; ++i) if (mmap(p + i * P, P, 3, MAP_SHARED | MAP_FIXED, f, (off_t) at[i] * P) == MAP_FAILED) { perror("mmap"); return 1; }
        printf(", map %.3f s", now() - t0); t0 = now();
        for (size_t i = 0; i < n * P / 8; i += 512) ((uint64_t*) p)[i] = i * 0x9e3779b97f4a7c15ull; printf(", touch %.2f s", now() - t0); t0 = now();
        CK(cudaHostRegister(p, n * P, cudaHostRegisterPortable)); printf(", lock %.2f s", now() - t0);
        // copies across the borders of pieces
        std::vector<uint64_t> back(P * 64 / 8); size_t bad = 0; t0 = now(); size_t bytes = 0;
        for (size_t o = P / 2; o + 64 * P <= n * P; o += 64 * P) { CK(cudaMemcpyAsync(dev, p + o, 64 * P, cudaMemcpyHostToDevice, 0)); bytes += 64 * P; } CK(cudaDeviceSynchronize());
        printf(", copy %.2f GB/s", bytes / 1e9 / (now() - t0));
        for (size_t o = P / 2; o + 64 * P <= n * P; o += 640 * P) { CK(cudaMemcpy(dev, p + o, 64 * P, cudaMemcpyHostToDevice)); CK(cudaMemcpy(back.data(), dev, 64 * P, cudaMemcpyDeviceToHost)); for (size_t i = 0; i < back.size(); i += 512) bad += back[i] != (o / 8 + i) * 0x9e3779b97f4a7c15ull; }
        printf(", wrong %zu\n", bad); CK(cudaHostUnregister(p)); munmap(p, n * P); close(f);
    }
}
