#!/usr/bin/env python3
"""Hold device memory on every card, to run a larger card's engine as if it had a smaller card (real OOMs, real paging).

    vram_stub.py --card-mib 16384        # leaves 16384 MiB per card (24576 - 16384 = 8192 MiB held, context included)
    vram_stub.py --hold-mib 8192

Prints READY once every card holds the amount; runs until killed. cudaMemGetInfo in the engine still reports the physical
total (24 GiB), so the automatic `WM_TIGHT` decision (card size) does not see the stub: set `WM_TIGHT=1` for the runs.
"""
import argparse, ctypes, signal, subprocess, sys, time

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--card-mib", type=int)
g.add_argument("--hold-mib", type=int)
a = ap.parse_args()
rt = ctypes.CDLL("libcudart.so.12")
n = ctypes.c_int()
assert rt.cudaGetDeviceCount(ctypes.byref(n)) == 0
keep = []
for d in range(n.value):
    assert rt.cudaSetDevice(d) == 0
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    assert rt.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0   # creates the context
    mib = 1 << 20
    want = a.hold_mib if a.hold_mib is not None else total.value // mib - a.card_mib
    used = (total.value - free.value) // mib                                  # what the context already takes
    p = ctypes.c_void_p()
    step = 256
    left = max(0, want - used)
    while left > 0:
        k = min(step, left)
        if rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(k * mib)) != 0:
            sys.exit(f"card {d}: cudaMalloc of {k} MiB failed")
        keep.append(p.value); p = ctypes.c_void_p(); left -= k
    rt.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
    print(f"card {d}: {free.value >> 20} MiB free of {total.value >> 20}", flush=True)
print("READY", flush=True)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
while True:
    time.sleep(3600)
