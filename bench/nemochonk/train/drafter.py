"""NemoChonk's drafter (block 40) in PyTorch, for training: the same arithmetic as crates/wm-engine/src/nemo.rs `draft`, without the BF16 rounding.
Its 512 experts, the embedding and the output layer stay as they are."""
import sys, math, struct, glob, numpy as np, torch, torch.nn.functional as F, torch.utils.checkpoint
sys.path.insert(0, "/nvme/strata-nemochonk/scratch")
from ggufls import head
M = "/nvme/strata-nemochonk/models/unsloth-q8kxl/"
MTP = glob.glob(M + "mtp-*.gguf")[0]; TRUNK = sorted(glob.glob(M + "NemoChonk*.gguf"))
DIM, LAT, INT, EXP, TOP, HEADS, AD, EPS, MINP = 3072, 768, 4096, 512, 10, 16, 256, 1e-5, 0.005
class Files:
    def __init__(s, paths):
        s.t = {}
        for p in paths:
            _, ts, base = head(p); mm = np.memmap(p, np.uint8, "r")
            for n, sh, ty, off in ts: s.t[n] = (mm, base + off, [int(x) for x in sh if x > 1 or len(sh) == 1], ty)
    def raw(s, n):
        mm, at, sh, ty = s.t[n]; k = int(np.prod(sh)); size = {0: 4 * k, 30: 2 * k, 8: k // 32 * 34, 39: k // 32 * 17}[ty]
        return mm[at:at + size], sh, ty
    def get(s, n):
        """as f32, rows first"""
        b, sh, ty = s.raw(n)
        if ty == 0: v = b.view(np.float32).copy()
        elif ty == 30: v = (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif ty == 8:
            b = b.reshape(-1, 34); d = b[:, :2].copy().view(np.float16).astype(np.float32); v = (b[:, 2:].view(np.int8).astype(np.float32) * d).reshape(-1)
        else: raise ValueError(ty)
        return torch.from_numpy(v.reshape(sh[::-1]))
def codes(f, n):
    """MXFP4 [experts][rows][k]: twice the value as int8, and the exponent of each 32"""
    b, sh, ty = f.raw(n); assert ty == 39; b = np.asarray(b).reshape(-1, 17); V = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.int8)
    v = np.empty((len(b), 32), np.int8); v[:, :16] = V[b[:, 1:] & 15]; v[:, 16:] = V[b[:, 1:] >> 4]
    return torch.from_numpy(v.reshape(sh[2], sh[1], sh[0])), torch.from_numpy(b[:, 0].astype(np.int16).reshape(sh[2], sh[1], sh[0] // 32) - 128)
def rms(x, w):
    x = x.float(); return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * w
def relu2(x):
    return (16 * torch.tanh(x.clamp(min=0) / 16)).square()
class Experts(torch.autograd.Function):
    """y = sum over a row's experts of w W2 relu2(W1 x); the weights never change, so nothing big is kept for the way back"""
    @staticmethod
    def plan(bank, sel):
        flat = bank.place[sel.reshape(-1)]; order = torch.argsort(flat, stable=True); n = torch.bincount(flat, minlength=EXP); first = torch.cumsum(n, 0) - n
        o = []; cnt = n.tolist(); fi = first.tolist(); a = 0
        while a < EXP:
            # neighbours in the bank's order, as long as the padded work stays near the real one
            b = a; most = 0; real = 0
            while b < EXP and b - a < bank.slice:
                m = max(most, cnt[b]); r = real + cnt[b]
                if b > a and m * (b - a + 1) > 2 * r + 256: break
                most, real, b = m, r, b + 1
            if most:
                j = torch.arange(most, device=sel.device).expand(b - a, most); at = first[a:b, None] + j; ok = j < n[a:b, None]
                o.append((a, b, order[at.clamp(max=len(order) - 1)], ok))
            a = b
        return o
    @staticmethod
    def forward(ctx, x, w, sel, bank):
        p = Experts.plan(bank, sel); y = torch.zeros(x.shape[0], LAT, device=x.device, dtype=torch.float32); wf = w.reshape(-1); held = []
        for a, b, pair, ok in p:
            row = pair // TOP; X = x[row] * ok[..., None]; A = torch.bmm(X, bank.w1(a, b).transpose(1, 2))
            Y = torch.bmm(relu2(A.float()).to(x.dtype), bank.w2(a, b).transpose(1, 2)); held.append((A, Y))
            y.index_add_(0, row.reshape(-1), (Y.float() * (wf[pair] * ok)[..., None]).reshape(-1, LAT))
        ctx.bank, ctx.p, ctx.held, ctx.shape = bank, p, held if x.requires_grad or w.requires_grad else None, (x.shape, x.dtype); ctx.save_for_backward(w); return y
    @staticmethod
    def backward(ctx, g):
        w, = ctx.saved_tensors; shape, ty = ctx.shape; gx = torch.zeros(shape, device=g.device, dtype=torch.float32); wf = w.reshape(-1); gw = torch.zeros(wf.shape, device=g.device, dtype=torch.float32)
        for (a, b, pair, ok), (A, Y) in zip(ctx.p, ctx.held):
            row = pair // TOP; W1, W2 = ctx.bank.w1(a, b), ctx.bank.w2(a, b); t = torch.tanh(A.float().clamp(min=0) / 16); G = g[row] * ok[..., None]
            gw.index_add_(0, pair.reshape(-1), (Y.float() * G).sum(-1).reshape(-1))
            # (16 tanh(a / 16))^2 has the slope 2 * 16 tanh * (1 - tanh^2) above zero
            GA = torch.bmm((G * wf[pair][..., None]).to(ty), W2).float() * (32 * t * (1 - t.square()))
            gx.index_add_(0, row.reshape(-1), (torch.bmm(GA.to(ty), W1).float() * ok[..., None]).reshape(-1, LAT))
        ctx.held = None; return gx.to(ty), gw.view(w.shape).to(w.dtype), None, None
class Bank:
    """the frozen experts, neighbours in order of use: as f16 if there is room, else as codes that are unpacked when needed"""
    def __init__(s, f, dev, uses=None, half=True, slice=32):
        s.slice = slice; order = torch.argsort(uses, descending=True) if uses is not None else torch.arange(EXP); s.place = torch.empty(EXP, dtype=torch.long); s.place[order] = torch.arange(EXP); s.place = s.place.to(dev); s.half = half; s.m = []
        for n in ("ffn_up_exps", "ffn_down_exps"):
            v, e = codes(f, f"blk.40.{n}.weight")
            if half:
                o = torch.empty(v.shape, dtype=torch.float16, device=dev)
                for i in range(EXP): j = int(order[i]); o[i] = Bank.unpack(v[j].to(dev), e[j].to(dev))
                s.m.append(o)
            else: s.m.append((v[order].to(dev), e[order].to(dev)))
    @staticmethod
    def unpack(v, e): return torch.ldexp(v.float().unflatten(-1, (-1, 32)), e[..., None].int()).flatten(-2).half()
    def get(s, i, a, b): return s.m[i][a:b] if s.half else Bank.unpack(s.m[i][0][a:b], s.m[i][1][a:b])
    def w1(s, a, b): return s.get(0, a, b)
    def w2(s, a, b): return s.get(1, a, b)
NAMES = dict(enorm="nextn.enorm", hnorm="nextn.hnorm", eh="nextn.eh_proj", pre="ffn_pre_exp_norm", gate="ffn_gate_inp", down="ffn_latent_down", rnorm="ffn_routed_norm", up="ffn_latent_up",
             anorm="attn_norm", q="attn_q", k="attn_k", v="attn_v", out="attn_output", fnorm="ffn_norm", sup="ffn_up_shexp", sdown="ffn_down_shexp", onorm="nextn.shared_head_norm")
class Drafter(torch.nn.Module):
    def __init__(s, f, bank, taps=0):
        """taps: how many inner blocks' states of the true rows go in beside the last one's, through a matrix that starts at zero"""
        super().__init__(); s.bank = bank; s.taps = taps
        for a, n in NAMES.items(): setattr(s, a, torch.nn.Parameter(f.get(f"blk.40.{n}.weight").float()))
        s.register_buffer("bias", f.get("blk.40.exp_probs_b.bias").float())
        if taps: s.tnorm = torch.nn.Parameter(torch.ones(taps, DIM)); s.tap = torch.nn.Parameter(torch.zeros(DIM, taps * DIM))
    def cast(s):
        """the matrices in f16, once a step"""
        s.h = {a: getattr(s, a).half() for a in ("eh", "gate", "down", "up", "q", "k", "v", "out", "sup", "sdown") + (("tap",) if s.taps else ())}
    def lin(s, a, x): return F.linear(x.half(), s.h[a])
    def block(s, d, seen, keep=None):
        """d [B][N][DIM]: a pass over rows; seen: keys and values of the true rows and of this chain's earlier passes. Returns the normalised state and this pass's keys and values"""
        B, N, _ = d.shape; m = rms(d, s.pre); lg = s.lin("gate", m).float(); p = torch.sigmoid(lg); sel = torch.topk(p.detach() + s.bias, TOP, -1).indices; w = torch.gather(p, -1, sel); w = w * (3.16 / w.sum(-1, keepdim=True))
        lat = s.lin("down", m); y = Experts.apply(lat.reshape(B * N, LAT), w.reshape(B * N, TOP), sel.reshape(B * N, TOP), s.bank).view(B, N, LAT)
        r = s.lin("up", rms(y, s.rnorm)).float(); x = rms(d, s.anorm).half(); q = s.lin("q", x).view(B, N, HEADS, AD); k, v = s.lin("k", x), s.lin("v", x)
        K, V = seen or ((), ()); a = torch.cat([torch.utils.checkpoint.checkpoint(attend, q[b:b + 1], k[b:b + 1], v[b:b + 1], tuple(z[b:b + 1] for z in K), tuple(z[b:b + 1] for z in V), use_reentrant=False) for b in range(B)])
        d = d + s.lin("out", a.reshape(B, N, HEADS * AD)).float(); f = s.lin("sdown", relu2(s.lin("sup", rms(d, s.fnorm)).float())).float(); d = d + f + r
        return rms(d, s.onorm), k, v, sel
    def enter(s, e, h, x=None):
        d = s.lin("eh", torch.cat([rms(e, s.enorm), rms(h, s.hnorm)], -1)).float()
        return d if x is None else d + s.lin("tap", rms(x, s.tnorm).flatten(-2)).float()
    def chain(s, E, H, depth, back=True):
        """E [B][T][DIM]: embeddings of the tokens, H: the model's states at them. Depth k = 0..: rows i = 0 .. T - 2 - k, the state from which token i + 2 + k is guessed"""
        T = E.shape[1]; o = []; K = []; V = []; h = H[:, :T - 1]; s.sel = []
        for k in range(depth):
            n = T - 1 - k; d = s.enter(E[:, 1 + k:1 + k + n], h[:, :n])
            h, kk, vv, sel = s.block(d, (tuple(x[:, :n] for x in K), tuple(x[:, :n] for x in V)) if k else None); K.append(kk); V.append(vv); o.append(h); s.sel.append(sel)
        return o
    def rest(s, d, x, k0, v0, cut, at, K, V):
        """the block for some rows of several texts. d [M][DIM]: what enters it, x: that normalised for the attention, k0, v0 [B][T][AD]: the true rows, cut: how many rows each text has,
        at [M]: the last true row each sees, K, V: lists of [M][AD]"""
        m = rms(d, s.pre); p = torch.sigmoid(s.lin("gate", m).float()); sel = torch.topk(p.detach() + s.bias, TOP, -1).indices; w = torch.gather(p, -1, sel); w = w * (3.16 / w.sum(-1, keepdim=True))
        r = s.lin("up", rms(Experts.apply(s.lin("down", m), w, sel, s.bank), s.rnorm)).float(); q = s.lin("q", x).view(-1, HEADS, AD); a = []; z = 0
        for b, n in enumerate(cut):
            if n: u = slice(z, z + n); z += n; a.append(torch.utils.checkpoint.checkpoint(look, q[u], k0[b], v0[b], at[u], tuple(t[u] for t in K), tuple(t[u] for t in V), use_reentrant=False))
        d = d + s.lin("out", torch.cat(a).reshape(-1, HEADS * AD)).float()
        d = d + s.lin("sdown", relu2(s.lin("sup", rms(d, s.fnorm)).float())).float() + r; return rms(d, s.onorm)
    def learn(s, hd, E, H, tok, want, depth, back, least=0.03, names=8192, scale=1.0, kl=0.1, rows=1024, X=None):
        """texts E, H [B][T][DIM]: the drafter's passes only where a token that counts is guessed and the chain is likely to get there. Both distributions are cut as the service samples (tokens at
        least MINP times as likely as the first, 64 at most); the share of drafts kept is their overlap o, and what grows is the drafts kept in a row, o1 + o1 o2 + ..; `kl` times the divergence of
        the drafter's whole distribution from the model's cut one goes along, for tokens that the drafter does not name yet. Returns by depth: weight, weighted divergence, overlap summed, rows,
        drafts kept; and the states with their gradients"""
        B, T, _ = E.shape; dev = E.device; st = torch.zeros(depth, 5, device=dev, dtype=torch.float64); os = []; ons = []; t, i = want[:, 2:].nonzero(as_tuple=True); n = hd.n
        if not len(i): return st, None
        with torch.no_grad():
            teach = H[t, i + 1].half(); pi, pv = zip(*[cutlist(F.linear(teach[a:a + rows // 2], hd.w)) for a in range(0, len(i), rows // 2)]); pi, pv = torch.cat(pi), torch.cat(pv)
            rare = torch.unique(torch.cat([tok[tok >= n], pi[(pi >= n) & (pv > 0)]])); rare = rare[rare < hd.w.shape[0]][:names]; W = torch.cat([hd.w[:n], hd.w[rare]]) if len(rare) else hd.w[:n]
            # the model's tokens in the drafter's order of names; what it cannot name counts as not kept
            if len(rare): z = torch.searchsorted(rare, pi).clamp(max=len(rare) - 1); pi = torch.where(pi < n, pi, torch.where(rare[z] == pi, n + z, torch.full_like(pi, -1)))
            else: pi = torch.where(pi < n, pi, torch.full_like(pi, -1))
            of = torch.full((B, T), -1, device=dev); of[t, i + 1] = torch.arange(len(i), device=dev)
        d = s.enter(E[:, 1:T - 1], H[:, :T - 2], None if X is None else X[:, :T - 2]); x = rms(d, s.anorm).half(); k0, v0 = s.lin("k", x), s.lin("v", x); d, x = d[t, i], x[t, i]; K = []; V = []; hs = []; gs = []; w = torch.ones(len(i), device=dev)
        for k in range(depth):
            if k:
                on = (i + 2 + k < T); on = on & want[t, (i + 2 + k).clamp(max=T - 1)] & (w > least)
                if not on.any(): break
                ons.append(on); t, i, w = t[on], i[on], w[on]; h = h[on]; K = [z[on] for z in K]; V = [z[on] for z in V]; d = s.enter(E[t, i + 1 + k], h); x = rms(d, s.anorm).half(); K.append(s.lin("k", x)); V.append(s.lin("v", x))
            h = s.rest(d, x, k0, v0, torch.bincount(t, minlength=B).tolist(), i, K, V); g = torch.zeros_like(h); o = torch.zeros(len(i), device=dev); at = of[t, i + 1 + k]
            with torch.no_grad():
                for a in range(0, len(i), rows):
                    r = at[a:a + rows]; c = w[a:a + rows]; z = F.linear(h[a:a + rows].half(), W); qi, qv, lz = cutlist(z, True); p, pt = pv[r], pi[r]
                    # both short lists on each other
                    same = qi[:, :, None] == pt[:, None, :]; pq = (same * p[:, None, :]).sum(-1) * (qv > 0); o[a:a + rows] = torch.minimum(qv, pq).sum(-1)
                    zp = torch.gather(z, 1, pt.clamp(min=0)).float() - lz[:, None]; ok = (pt >= 0) & (p > 0); st[k, 1] += (c * (torch.where(ok, p * (p.clamp(min=1e-9).log() - zp), torch.zeros_like(p))).sum(-1)).sum().double()
                    if back:
                        # the slope of the overlap: what the drafter gives too little moves up, everything it names down by its share
                        low = qv * (qv < pq); eq = qv * low.sum(-1, keepdim=True) - low + kl * (torch.gather(z, 1, qi).float() - lz[:, None]).exp() * (qv > 0); ep = -kl * p * ok
                        e = torch.cat([eq, ep], -1) * c[:, None]; g[a:a + rows] = torch.bmm((e[:, None] * 256).half(), W[torch.cat([qi, pt.clamp(min=0)], -1)])[:, 0].float() / 256
            st[k, 0] += w.sum().double(); st[k, 2] += o.sum().double(); st[k, 3] += len(i); st[k, 4] += (w * o).sum().double(); hs.append(h); gs.append(g * scale); os.append(o); w = w * o
        # a draft kept makes the later ones of its chain count
        f = torch.ones_like(os[-1])
        for k in reversed(range(len(os))):
            if k < len(os) - 1: z = torch.zeros(len(os[k]), device=dev); z[ons[k]] = os[k + 1] * f; f = 1 + z
            gs[k] = gs[k] * f[:, None]
        return st, (hs, gs)
def cutlist(z, total=False, most=64):
    """logits [R][N] in f16: the tokens the service could draw, ids [R][M] and probabilities (0: unused place); with `total` also the log of the whole sum"""
    top = z.amax(-1, keepdim=True).float(); r, c = (z >= top + math.log(MINP)).nonzero(as_tuple=True); R = z.shape[0]; n = torch.bincount(r, minlength=R); M = max(int(n.max()), most); first = torch.cumsum(n, 0) - n
    ids = torch.zeros(R, M, dtype=torch.long, device=z.device); v = torch.full((R, M), float("-inf"), device=z.device); at = torch.arange(len(r), device=z.device) - first[r]; ids[r, at] = c; v[r, at] = z[r, c].float()
    if M > most: v, k = v.topk(most, -1); ids = torch.gather(ids, 1, k)
    p = torch.softmax(v, -1); return (ids, p, torch.logsumexp(z.float(), -1)) if total else (ids, p)
def look(q, k0, v0, at, K, V):
    """q [M][HEADS][AD]: row m sees the true rows up to at[m] and its own chain's K, V"""
    M = q.shape[0]; N = k0.shape[0]; s = F.linear(q.reshape(M * HEADS, AD), k0).float().view(M, HEADS, N) / 16; s = s.masked_fill((torch.arange(N, device=q.device)[None] > at[:, None])[:, None], float("-inf"))
    if not len(K): return torch.mm(torch.softmax(s, -1).view(M * HEADS, N).half(), v0).float().view(M, HEADS, AD)
    ck, cv = torch.stack(K, 1).float(), torch.stack(V, 1).float(); w = torch.softmax(torch.cat([s, torch.bmm(q.float(), ck.transpose(1, 2)) / 16], -1), -1)
    return torch.mm(w[..., :N].reshape(M * HEADS, N).half(), v0).float().view(M, HEADS, AD) + torch.bmm(w[..., N:], cv)
def attend(q, k, v, K, V):
    """row i sees the true rows up to i (depth 0: k and v themselves) and its own chain so far"""
    B, N, H, A = q.shape; k0, v0 = (K[0], V[0]) if len(K) else (k, v); qf = q.reshape(B, N * H, A)
    s = torch.bmm(qf, k0.transpose(1, 2)).float().view(B, N, H, N) / 16; mask = torch.ones(N, N, dtype=torch.bool, device=q.device).triu(1); s = s.masked_fill(mask[None, :, None], float("-inf"))
    if len(K):
        ck = torch.stack([*K[1:], k], 2); cv = torch.stack([*V[1:], v], 2); c = torch.einsum("bnha,bnja->bnhj", q.float(), ck.float()) / 16
        w = torch.softmax(torch.cat([s, c], -1), -1); return torch.bmm(w[..., :N].reshape(B, N * H, N).half(), v0).float().view(B, N, H, A) + torch.einsum("bnhj,bnja->bnha", w[..., N:], cv.float())
    return torch.bmm(torch.softmax(s, -1).view(B, N * H, N).half(), v0).float().view(B, N, H, A)
class Head:
    """the output layer: the tokens the drafter can name, and for the teacher the sum over all of them"""
    def __init__(s, f, dev, n=65536, whole=True):
        w = f.get("output.weight"); s.n = n; s.w = (w if whole else w[:n]).half().to(dev)
def losses(hd, hs, H, tok, want, rows=512, back=True, names=8192):
    """KL of the drafter's distributions to the model's, each row weighted by the chance that its chain gets there. hs: states by depth, H [B][T][DIM]: the model's, tok [B][T], want [B][T]:
    whether token t counts. The drafter names the first `hd.n` tokens and, as in the engine, rarer ones that the text or the model bring up. Returns the gradients by depth, and by depth:
    weight, weighted KL, overlap summed over the rows that count, their number"""
    B, T, _ = H.shape; D = len(hs); dev = H.device; ov = torch.zeros(D, B, T, device=dev); g = [torch.zeros_like(h) for h in hs]; st = torch.zeros(D, 4, device=dev, dtype=torch.float64)
    for b in range(B):
        # j: the state that says what token j + 1 is; depth k's guess of it comes from row j - 1 - k
        js = torch.arange(1, T - 1, device=dev); js = js[want[b, js + 1]]
        if not len(js): continue
        rare = [tok[b][tok[b] >= hd.n]]; top = []
        for a in range(0, len(js), rows):
            lt = F.linear(H[b, js[a:a + rows]].half(), hd.w).float(); z = torch.logsumexp(lt, -1); top.append(z)
            if lt.shape[1] > hd.n: v, c = lt[:, hd.n:].topk(8, -1); rare.append(c[(v - z[:, None]) > -5.3] + hd.n)
            del lt
        rare = torch.unique(torch.cat(rare)); rare = rare[rare < hd.w.shape[0]][:names]; W = torch.cat([hd.w[:hd.n], hd.w[rare]]) if len(rare) else hd.w[:hd.n]
        for n, a in enumerate(range(0, len(js), rows)):
            j = js[a:a + rows]; lp = F.linear(H[b, j].half(), W).float() - top[n][:, None]; p = lp.exp()
            for k in range(D):
                i = j - 1 - k; u = i >= 0
                if not u.any(): continue
                i = i[u]; P, LP = (p, lp) if u.all() else (p[u], lp[u]); lq = F.log_softmax(F.linear(hs[k][b, i].detach().half(), W).float(), -1); q = lq.exp(); w = ov[:k, b, i].prod(0) if k else torch.ones(len(i), device=dev)
                o = torch.minimum(P, q).sum(-1); ov[k, b, i] = o; kl = (P * (LP - lq)).sum(-1)
                st[k] += torch.stack([w.sum(), (w * kl).sum(), o.sum(), torch.tensor(float(len(i)), device=dev)]).double()
                if back: g[k][b, i] = F.linear(((q * P.sum(-1, keepdim=True) - P) * w[:, None]).mul_(256).half(), W.t()).float() / 256
    return g, st, ov
