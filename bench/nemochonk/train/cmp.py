# the sparse loss against the dense one: statistics and slopes on one piece of text, on the small card
import sys, numpy as np, torch
sys.path.insert(0, "/nvme/strata-nemochonk/train")
import drafter as new, drafter3 as old
dev = "cuda:0"; f = old.Files([old.MTP]); t = old.Files(old.TRUNK); hd = old.Head(t, dev, whole=True); emb = t.get("token_embd.weight").half(); bank = old.Bank(f, dev, half=False, slice=6)
rows = np.fromfile("eval.t", np.uint32).reshape(-1, 3); h = np.memmap("eval.h", np.uint16, "r").reshape(-1, 3072); a = int(np.flatnonzero(rows[:, 0] == 1)[0]) + 900; T = 420
K = torch.from_numpy(rows[a:a + T, 2].astype(np.int64))[None]; E = emb[K].to(dev).float(); H = (torch.from_numpy(h[a:a + T].astype(np.int32)).to(dev) << 16).view(torch.float32)[None]; K = K.to(dev); W = torch.ones(1, T, dtype=torch.bool, device=dev); W[:, :100] = False
G = []
for z in (old, new):
    m = z.Drafter(f, bank).to(dev); m.cast(); torch.cuda.synchronize(); st, hg = m.learn(hd, E, H, K, W, 5, True, 0.03, scale=1024 / T, kl=0.1); torch.autograd.backward(*hg)
    print(" ".join("%.4f" % (float(x[1]) / float(x[0])) for x in st), "|", " ".join("%.5f" % (float(x[2]) / float(x[3])) for x in st), "| rows", " ".join("%d" % x[3] for x in st), "kept %.4f" % (float(st[:, 4].sum()) / float(st[0, 3])))
    G.append({n: p.grad.flatten().double().cpu() for n, p in m.named_parameters()}); del m, hg; torch.cuda.empty_cache()
for n in G[0]: x, y = G[0][n], G[1][n]; print("%-6s cos %.5f, length %.4f" % (n, float(x @ y / x.norm() / y.norm()), float(y.norm() / x.norm())), end="; ")
print("\n%.1f GB" % (torch.cuda.max_memory_allocated() / 2**30))
