// A bench on a smaller card: with WM_BALLAST=SMS:GBPS the ballast (kernels/ballast.cu) runs between start() and stop(). Between them only streams other than the default one, no
// cudaMemcpy without a stream, nothing freed. Needs CUDA_MODULE_LOADING=EAGER.
#pragma once
#include "../../crates/wm-cuda/kernels/ballast.cu"
#include <cstdlib>
#include <unistd.h>
struct Bal {
    uint32_t* m = nullptr; int* off = nullptr; cudaStream_t s; int sms = 0, cycles = 0;
    Bal() {
        const char* v = getenv("WM_BALLAST"); double gb = 1;
        if (!v || sscanf(v, "%d:%lf", &sms, &gb) != 2 || !sms) { sms = 0; return; }
        cycles = (int) (sms * 16384. / gb * 1.8), cudaMalloc(&m, (64 << 20) + 4096), cudaMallocHost(&off, 4), cudaStreamCreate(&s);
    }
    void start() { if (sms) *(volatile int*) off = 0, wm_ballast(off, 1, m, 64 << 20, sms, cycles, 1LL << 40, m + (16 << 20), s), usleep(20000); }
    void stop() { if (sms) *(volatile int*) off = 1, cudaStreamSynchronize(s); }
};
