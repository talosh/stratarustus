"""the drafter in PyTorch on the twelve recorded texts: a file like runs/qrec.bin with its distributions in the drafter's place: evalq.py OUT.bin [WEIGHTS.pt] (WM_DEV=cuda:0)"""
import sys, os, numpy as np, torch, torch.utils.checkpoint
sys.path.insert(0, "/nvme/strata-nemochonk/train")
import drafter as d
dev = os.environ.get("WM_DEV", "cuda:0"); half = os.environ.get("WM_HALF", "0") == "1"
R = "/nvme/strata-nemochonk/"; W = 3 + 128 + 5 * 129
f = d.Files([d.MTP]); t = d.Files(d.TRUNK); torch.set_grad_enabled(False)
m = d.Drafter(f, d.Bank(f, dev, half=half)).to(dev)
if len(sys.argv) > 2: z = torch.load(sys.argv[2], map_location="cpu"); m.load_state_dict(z.get("model", z), strict=False); del z
m.cast(); NAMES = [int(x) for x in os.environ.get("WM_NAMES", "").split(",") if x]; hd = d.Head(t, dev, whole=bool(NAMES)); emb = t.get("token_embd.weight")
def h(a): return torch.from_numpy((a.astype(np.uint32) << 16).view(np.float32).copy())
rows = np.fromfile(R + "train/eval.t", np.uint32).reshape(-1, 3); states = np.memmap(R + "train/eval.h", np.uint16, "r").reshape(-1, 3072); rec = np.fromfile(R + "runs/qrec.bin", np.uint32).reshape(-1, W)
out = rec.copy(); at = 0; last = None; texts = []
for i, r in enumerate(rec):
    if last is None or r[1] != last + 1: texts.append([])
    last = r[1]; texts[-1].append(i)
diff = []
if NAMES:
    order = np.fromfile(R + "scratch/order.u32", np.uint32).astype(np.int64) if NAMES[0] else np.arange(262144); common = torch.zeros(262144, dtype=torch.bool); common[torch.from_numpy(order[:NAMES[0] or 65536].copy())] = True; common = common.to(dev)
for n, ix in enumerate(texts):
    s = np.flatnonzero(rows[:, 0] == n); ids = torch.from_numpy(rows[s, 2].astype(np.int64)); assert int(rec[ix[0], 0]) == int(ids[rec[ix[0], 1] + 1])
    E = emb[ids].to(dev)[None]; H = h(states[s[0]:s[-1] + 1]).to(dev)[None]; o = m.chain(E, H, 5)
    pos = torch.from_numpy(rec[ix, 1].astype(np.int64)).to(dev)
    for k in range(5):
        i = pos - 1; ok = i < o[k].shape[1]
        for a in range(0, len(i), 512):
            j = i[a:a + 512]; z = ok[a:a + 512]; j = j[z]
            if not len(j): continue
            l = torch.nn.functional.linear(o[k][0, j].half(), hd.w).float()
            if NAMES:
                # named: the common ones, and those among the text's tokens up to the last one known (j + 1 + k), not beyond
                ok2 = common.repeat(len(j), 1); idt = ids.to(dev); at = torch.arange(len(ids), device=dev)[None] <= (j + 1)[:, None]; ok2.scatter_(1, idt[None].expand(len(j), -1), at, reduce="add") if False else None
                r, q = at.nonzero(as_tuple=True); ok2[r, idt[q]] = True; l = l.masked_fill(~ok2, float("-inf"))
            v, c = l.topk(64, -1); zz = torch.logsumexp(l, -1)
            dst = np.array(ix)[a:a + 512][z.cpu().numpy()]; b = 131 + 129 * k
            if len(sys.argv) <= 2 and not NAMES:
                # against the engine's own numbers, tokens that both can name
                for q, g in zip(dst[::37], range(0, len(dst), 37)):
                    c0 = rec[q, b + 1:b + 129].reshape(64, 2); c0 = c0[c0[:, 1] < 65536]; diff.append((k, float(np.abs(l[g, c0[:, 1].astype(np.int64)].cpu().numpy() - c0[:, 0].copy().view(np.float32)).mean())))
            x = np.empty((len(dst), 129), np.uint32); x[:, 0] = zz.cpu().numpy().astype(np.float32).view(np.uint32); x[:, 1::2] = v.cpu().numpy().astype(np.float32).view(np.uint32); x[:, 2::2] = c.cpu().numpy(); out[dst, b:b + 129] = x
out.tofile(sys.argv[1])
for k in range(5):
    v = [x for q, x in diff if q == k]
    if v: print(f"depth {k + 1}: logits of the 64 likeliest off by {np.mean(v):.3f} (mean), {np.max(v):.3f} (worst of {len(v)})")
print(f"{torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GB")
