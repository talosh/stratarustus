"""NM116: the drafter trained on the model's states and distributions, several passes in a row, on one or two cards: train2.py OUT.pt SET[*SHARE][,SET..] [key=value ..]
SET: SET.h, SET.t (nemo_dump) and SET.want. WM_CARDS=1,2: these cards (PCI order) train one model, gradients exchanged through host memory."""
import sys, os, time, math, json, threading, queue, numpy as np
CARDS = os.environ.get("WM_CARDS", "1").split(","); RANK = int(os.environ.get("WM_RANK", "0")); N = len(CARDS); SHM = "/dev/shm/train-" + os.path.basename(sys.argv[1])
if __name__ == "__main__" and "WM_RANK" not in os.environ:
    import subprocess
    os.path.exists(SHM) and os.remove(SHM)
    ps = [subprocess.Popen([sys.executable, "-B", "-W", "ignore", *sys.argv], env={**os.environ, "WM_RANK": str(r), "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": c}) for r, c in enumerate(CARDS)]
    import signal; signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # stopped: the parts stop too
    try:
        while all(p.poll() is None for p in ps): time.sleep(.5)
        # one that fails takes the other along
        if any(p.poll() not in (0, None) for p in ps): [p.kill() for p in ps]
        r = [p.wait() for p in ps]
    except BaseException: [p.kill() for p in ps]; raise
    finally: os.path.exists(SHM) and os.remove(SHM)
    sys.exit(max(map(abs, r)))
import torch, torch.utils.checkpoint
sys.path.insert(0, "/nvme/strata-nemochonk/train")
import drafter as d
O = dict(lr=1e-4, steps=1000, len=2048, depth=5, half=1, seed=1, warm=100, floor=0.05, wd=0.0, eval=250, init="", clip=1.0, b2=0.99, ema=0.0, context=512, freeze="", slice=32, least=0.03, kl=0.1, test="", most=4500, texts=8, until=0, held=0, use="", tlr=3.0)
for a in sys.argv[3:]: k, v = a.split("=", 1); O[k] = type(O[k])(v)
say = (lambda *a: print(*a, flush=True)) if RANK == 0 else (lambda *a: None)
say(json.dumps(O)); dev = "cuda:0"; torch.manual_seed(O["seed"]); rng = np.random.default_rng(O["seed"]); f = d.Files([d.MTP]); t = d.Files(d.TRUNK); T0 = time.time()
uses = torch.from_numpy(np.fromfile("/nvme/strata-nemochonk/runs/uses-frozen.f32", np.float32))[-512:]
USE = [int(x) for x in O["use"].split(".") if x]; m = d.Drafter(f, d.Bank(f, dev, uses, half=bool(O["half"]), slice=O["slice"]), len(USE)).to(dev); hd = d.Head(t, dev); emb = t.get("token_embd.weight").half(); start = 0
P = [p for n, p in m.named_parameters() if n not in O["freeze"].split(",")]; [p.requires_grad_(False) for n, p in m.named_parameters() if n in O["freeze"].split(",")]; size = sum(p.numel() for p in P)
new = {id(getattr(m, n)) for n in ("tap", "tnorm") if USE}; opt = torch.optim.AdamW([{"params": [p for p in P if id(p) not in new], "k": 1.0}] + ([{"params": [p for p in P if id(p) in new], "k": O["tlr"]}] if USE else []), lr=O["lr"], betas=(0.9, O["b2"]), eps=1e-8, weight_decay=O["wd"], fused=True)
if O["init"]:
    z = torch.load(O["init"], map_location="cpu"); m.load_state_dict(z.get("model", z), strict=False)
    if "opt" in z: opt.load_state_dict(z["opt"]); start = z["step"]
    del z
avg = [p.detach().clone() for p in P] if O["ema"] else None
# ---- the other card: both read and write one file in memory that the driver may reach directly
if N > 1:
    n = 4096 + N * size * 2
    if RANK == 0: open(SHM + ".new", "wb").truncate(n); os.rename(SHM + ".new", SHM)
    while not os.path.exists(SHM): time.sleep(.05)
    shm = np.memmap(SHM, np.uint8, "r+", shape=(n,)); turn = shm[:N * 64].view(np.int64); stats = shm[1024:1024 + N * 512].view(np.float64).reshape(N, 64); r = torch.cuda.cudart().cudaHostRegister(shm.ctypes.data, n, 0); assert int(r) == 0, r
    grads = [torch.from_numpy(shm[4096 + r * size * 2:4096 + (r + 1) * size * 2].view(np.float16)) for r in range(N)]
def meet():
    if N == 1: return
    turn[RANK * 8] += 1; n = turn[RANK * 8]; t = time.time()
    while min(turn[r * 8] for r in range(N)) < n:
        time.sleep(2e-4)
        if time.time() - t > 600: raise SystemExit("the other card is gone")
def total(st):
    """statistics of all cards"""
    if N == 1: return st
    v = st.double().cpu().numpy().ravel(); stats[RANK, :len(v)] = v; meet(); o = stats[:, :len(v)].sum(0).copy(); meet(); return torch.from_numpy(o).view(st.shape)
def share(k):
    """the gradients, times k, summed over the cards and in f16 on the way"""
    g = torch.cat([p.grad.view(-1) for p in P]) * k
    if N > 1:
        grads[RANK].copy_((g * 256).half()); meet(); s = None
        for r in range(N): x = grads[r].to(dev, non_blocking=False).float(); s = x if s is None else s + x
        meet(); g = s / 256
    at = 0
    for p in P: p.grad.copy_(g[at:at + p.numel()].view_as(p)); at += p.numel()
    return g
# ---- texts to windows: rows that follow each other in a text, up to len of them, the first `context` of a later piece only seen
class Set:
    def __init__(s, p):
        s.name = p.split("/")[-1]; s.t = np.fromfile(p + ".t", np.uint32).reshape(-1, 3); s.h = np.memmap(p + ".h", np.uint16, "r").reshape(len(s.t), -1, 3072); want = [[tuple(map(int, r.split("-"))) for r in l.strip().split(",") if r] for l in open(p + ".want")]
        s.want = np.zeros(len(s.t), bool); s.w = []; cut = np.flatnonzero((np.diff(s.t[:, 0].astype(np.int64)) != 0) | (np.diff(s.t[:, 1].astype(np.int64)) != 1)) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(s.t)]):
            n, p0 = int(s.t[a, 0]), int(s.t[a, 1])
            for x, y in want[n]: s.want[max(a, a + x - p0):max(a, min(b, a + y - p0))] = True
            i = a
            while i < b:
                e = min(i + O["len"], b); first = i if i == a else i + O["context"]; k = int(s.want[first:e].sum())
                if k >= 16: s.w.append((i, e, first, k))
                if e == b: break
                i = e - O["context"]
    def out(s, w): return int(s.t[w[0], 0]) % 10 == 7
def batch(xs):
    T = max(e - i for _, (i, e, _, _) in xs); H = np.zeros((len(xs), T, 1 + len(USE), 3072), np.uint16); rows = [-1] + USE; K = np.zeros((len(xs), T), np.int64); W = np.zeros((len(xs), T), bool)
    for n, (s, (i, e, a, _)) in enumerate(xs): H[n, :e - i] = s.h[i:e] if s.h.shape[1] == len(rows) == 1 else s.h[i:e][:, rows]; K[n, :e - i] = s.t[i:e, 2]; W[n, a - i:e - i] = s.want[a:e]
    k = torch.from_numpy(K); return emb[k].pin_memory(), torch.from_numpy(H.view(np.int16)).pin_memory(), k.pin_memory(), torch.from_numpy(W).pin_memory()
def put(b):
    E, H, K, W = (x.to(dev, non_blocking=True) for x in b); H = (H.int() << 16).view(torch.float32); return E.float(), H[:, :, 0], K, W, H[:, :, 1:] if USE else None
names = [x.split("*") for x in sys.argv[2].split(",")]; sets = [(Set(x[0]), float(x[1]) if len(x) > 1 else 1.0) for x in names]
# of the sets named by `test` everything is held back; of the others a tenth of the texts if held=1
tests = [Set(p) for p in O["test"].split(",") if p]; own = {s.name for s, _ in sets}; held = {s.name: [(s, w) for w in s.w if s.name not in own or s.out(w)] for s in tests}
def epoch():
    """windows of all sets in random order, a set's share: how often each of its windows comes"""
    o = []
    for s, k in sets:
        w = [(s, x) for x in s.w if not (O["held"] and s.out(x))]; n = int(k); o += w * n; r = rng.permutation(len(w))[:round((k - n) * len(w))]; o += [w[i] for i in r]
    return [o[i] for i in rng.permutation(len(o))]
def feed(q):
    order = []
    while True:
        for r in range(N):
            xs = []; n = 0
            while True:
                if not order: order = epoch()
                if xs and (n + order[-1][1][3] > O["most"] or len(xs) >= O["texts"]): break
                x = order.pop(); xs.append(x); n += x[1][3]
            if r == RANK: q.put((batch(xs), n))
def run(b, back, n=1):
    E, H, K, W, X = put(b)
    with torch.set_grad_enabled(back): m.cast(); st, z = m.learn(hd, E, H, K, W, O["depth"], back, O["least"], scale=S / n, kl=O["kl"], X=X)
    if back and z: torch.autograd.backward(*z)
    return st
def show(st): return "KL " + " ".join("%.3f" % float(x[1] / max(float(x[0]), 1e-9)) for x in st) + "  overlap " + " ".join("%.4f" % float(x[2] / max(float(x[3]), 1e-9)) for x in st) + "  kept %.4f" % (sum(float(x[4]) for x in st) / max(float(st[0][3]), 1e-9))
def test(step):
    now = [p.detach().clone() for p in P] if avg is not None else None
    if avg is not None: [p.data.copy_(a) for p, a in zip(P, avg)]
    for name, w in held.items():
        st = torch.zeros(O["depth"], 5, device=dev, dtype=torch.float64); w = sorted(w, key=lambda x: x[1][1] - x[1][0])
        for i in range(RANK * 4, len(w), N * 4): st += run(batch(w[i:i + 4]), False)
        say(f"step {step} {name}: {show(total(st))}  ({time.time() - T0:.0f} s)")
    if RANK == 0 and step: torch.save({"model": {n: p.detach().half().cpu() for n, p in m.named_parameters()}, "opt": opt.state_dict(), "step": step}, sys.argv[1] + ".new"); os.rename(sys.argv[1] + ".new", sys.argv[1])
    if now is not None: [p.data.copy_(a) for p, a in zip(P, now)]
say(f"{sum(len(s.w) for s, _ in sets)} windows with {sum(w[3] for s, _ in sets for w in s.w)} positions; tests {({k: len(v) for k, v in held.items()})}; {time.time() - T0:.0f} s; {torch.cuda.memory_allocated() / 2**30:.1f} GB")
S = 1024.0; test(0) if not O["init"] else None; tot = torch.zeros(O["depth"], 5, device=dev, dtype=torch.float64); bad = 0; T1 = time.time(); npos = 0; Q = queue.Queue(3); threading.Thread(target=feed, args=(Q,), daemon=True).start(); end = O["until"] or O["steps"]; waits = 0
for step in range(start + 1, end + 1):
    lr = O["lr"] * min(1, step / O["warm"]) * (O["floor"] + (1 - O["floor"]) * 0.5 * (1 + math.cos(math.pi * max(0, step - O["warm"]) / max(1, O["steps"] - O["warm"]))))
    for g in opt.param_groups: g["lr"] = lr * g["k"]
    t = time.time(); b, n = Q.get(); waits += time.time() - t; tot += run(b, True, O["most"]); g = share(1 / (S * N)); norm = float(g.norm()); npos += n
    if math.isfinite(norm):
        if norm > O["clip"]: [p.grad.mul_(O["clip"] / norm) for p in P]
        opt.step()
        if avg is not None: [a.lerp_(p.detach(), 1 - O["ema"]) for a, p in zip(avg, P)]
    else: bad += 1; S = max(S / 2, 1.0)
    opt.zero_grad(set_to_none=True)
    if step % 50 == 0: x = total(tot); y = float(total(torch.tensor([float(npos)]))[0]); say(f"step {step} lr {lr:.1e} |g| {norm:.3f}: {show(x)}; {y / (time.time() - T1):.0f} positions/s, {waits / (time.time() - T1) * 100:.0f} % waiting for texts, {bad} dropped, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"); tot.zero_()
    if step % O["eval"] == 0 or step == end: test(step); T1 = time.time(); npos = 0; waits = 0
say("END")
