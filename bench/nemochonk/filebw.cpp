// reading a mapped file's random pieces as the expert pool does: filebw FILE [KB a piece] [threads]; GB/s of all threads, each its own piece
#include <emmintrin.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
int main(int c, char** v) {
    int f = open(v[1], O_RDONLY); struct stat s; fstat(f, &s); const size_t P = (c > 2 ? atoi(v[2]) : 768) << 10; const int T = c > 3 ? atoi(v[3]) : 12;
    const char* p = (const char*) mmap(0, s.st_size, PROT_READ, MAP_SHARED | MAP_POPULATE, f, 0);
    for (int round = 0; round < 3; ++round) {
        std::atomic<long> bytes{0}; std::atomic<int> sink{0}; auto t0 = std::chrono::steady_clock::now(); std::vector<std::thread> t;
        for (int i = 0; i < T; ++i) t.emplace_back([&, i] {
            cpu_set_t m; CPU_ZERO(&m); CPU_SET(i % 24, &m); pthread_setaffinity_np(pthread_self(), sizeof m, &m);
            uint64_t x = 88172645463325252ull + 977 * i + 31337 * round; __m128i a = _mm_setzero_si128(); long n = 0;
            while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(700)) {
                x ^= x << 13, x ^= x >> 7, x ^= x << 17;
                const char* q = p + x % (s.st_size / P) * P;
                for (size_t o = 0; o < P; o += 64) {
                    _mm_prefetch(q + o + 768, _MM_HINT_NTA);
                    a = _mm_xor_si128(a, _mm_xor_si128(_mm_xor_si128(_mm_load_si128((__m128i*) (q + o)), _mm_load_si128((__m128i*) (q + o + 16))), _mm_xor_si128(_mm_load_si128((__m128i*) (q + o + 32)), _mm_load_si128((__m128i*) (q + o + 48)))));
                }
                n += P;
            }
            bytes += n; sink += _mm_cvtsi128_si32(a);
        });
        for (auto& y : t) y.join();
        printf("%zu KB pieces, %d threads: %.1f GB/s\n", P >> 10, T, bytes / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 1e9);
    }
}
