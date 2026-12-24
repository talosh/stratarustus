// T024: the one place that tells the RTX 6000 paths (T006 on) from the P5000 ones. Compute capability of the current device
// as major * 10 + minor; a change that only gains on Turing is taken at 70 or above.
// WM_CC=61 makes any card report 6.1 (tests of the Pascal path on a Turing machine; `cu::compute_capability` reads it too).
#pragma once
#include <cstdlib>
static inline int wm_cc() {
    static const int force = [] { const char* e = getenv("WM_CC"); return e ? atoi(e) : 0; }();
    if (force > 0) return force;
    static int cc[64] = {};
    int d = 0;
    cudaGetDevice(&d);
    d &= 63;
    if (!cc[d]) {
        int a = 0, b = 0;
        cudaDeviceGetAttribute(&a, cudaDevAttrComputeCapabilityMajor, d);
        cudaDeviceGetAttribute(&b, cudaDevAttrComputeCapabilityMinor, d);
        cc[d] = a * 10 + b;
    }
    return cc[d];
}
// SMs of the current device: a launch with fewer blocks than this leaves some idle, one with a few more needs a second wave
static inline int wm_sms() {
    static int n[64] = {};
    int d = 0;
    cudaGetDevice(&d);
    d &= 63;
    if (!n[d]) {
        cudaDeviceGetAttribute(&n[d], cudaDevAttrMultiProcessorCount, d);
        const char* e = getenv("WM_SMS");   // tests: launches as on a card with fewer SMs (48: Quadro RTX 5000)
        if (e && atoi(e) > 0 && atoi(e) < n[d]) n[d] = atoi(e);
    }
    return n[d];
}
// a Turing change with a switch: the variable forces it on (not 0) or off (0); unset: on from 7.0
static inline bool wm_turing(const char* var) {
    const char* e = getenv(var);
    return e ? e[0] != '0' : wm_cc() >= 70;
}
// a change that gains on every card (measured on sm_61 too): on unless the variable is 0
static inline bool wm_on(const char* var) {
    const char* e = getenv(var);
    return !(e && e[0] == '0');
}
