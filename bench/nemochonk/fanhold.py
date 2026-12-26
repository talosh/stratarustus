# all GPU fans to PCT % while this runs, back to automatic on SIGTERM / SIGINT; logs the cards twice a second: sudo python3 -I fanhold.py PCT LOG
import ctypes as C, sys, time, signal, os
n = C.CDLL("libnvidia-ml.so.1"); pct = int(sys.argv[1]); log = open(sys.argv[2], "a")
def ck(r, w):
    if r: raise SystemExit(f"{w}: NVML error {r}")
ck(n.nvmlInit_v2(), "init"); c = C.c_uint(); ck(n.nvmlDeviceGetCount_v2(C.byref(c)), "count"); D = []
for i in range(c.value):
    h = C.c_void_p(); ck(n.nvmlDeviceGetHandleByIndex_v2(i, C.byref(h)), "handle"); f = C.c_uint(); ck(n.nvmlDeviceGetNumFans(h, C.byref(f)), "fans"); D.append((h, f.value))
def auto(*_):
    for h, f in D:
        for k in range(f): n.nvmlDeviceSetDefaultFanSpeed_v2(h, k)
    print("fans back to automatic", flush=True); os._exit(0)
signal.signal(signal.SIGTERM, auto); signal.signal(signal.SIGINT, auto)
for h, f in D:
    for k in range(f): ck(n.nvmlDeviceSetFanSpeed_v2(h, k, C.c_uint(pct)), "set fan")
print(f"{len(D)} cards, fans {[f for _, f in D]} at {pct} %", flush=True)
def get(fn, h, *a):
    v = C.c_uint(); r = getattr(n, fn)(h, *a, C.byref(v)); return v.value if r == 0 else f"E{r}"
while True:
    s = []
    for h, f in D:
        p = get("nvmlDeviceGetPowerUsage", h); s.append(f"{get('nvmlDeviceGetTemperature', h, 0)}C {p // 1000 if isinstance(p, int) else p}W {get('nvmlDeviceGetClockInfo', h, 1)}MHz fan{get('nvmlDeviceGetFanSpeed', h)} replay{get('nvmlDeviceGetPcieReplayCounter', h)}")
    log.write(f"{time.strftime('%T')}.{int(time.time() * 10) % 10} " + " | ".join(s) + "\n"); log.flush(); time.sleep(0.5)
