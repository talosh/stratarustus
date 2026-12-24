"""T109: DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2) in CuPy: the reference our kernels are checked against, and the offline test of its drafts.
Follows sglang's models/dflash.py and speculative/dflash_worker_v2.py (Apache-2.0): one block [anchor, mask x 7] at positions P .. P + 7 reads K/V of the
last 2,048 positions, made from the main model's mixer inputs of layers 20, 24, 28, 32, 36."""
import json, mmap, struct, sys
import numpy as np, cupy as cp
D, BLK, NL, NH, NKV, HD, WIN, TOPK, MASK = 2048, 8, 5, 16, 2, 128, 2048, 16, 248077
TAPS = [20, 24, 28, 32, 36]

def bf16(raw): return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
def safetensors(path):
    f = open(path, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); h.pop('__metadata__', None)
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); o = 8 + n
    return {k: bf16(m[o + v['data_offsets'][0]:o + v['data_offsets'][1]]).reshape(v['shape']) for k, v in h.items()}

def gguf(path):
    """tensor directory of a GGUF file: name -> (dims, type, absolute offset), and the map"""
    f = open(path, 'rb'); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); p = 4
    def rd(fmt):
        nonlocal p
        v = struct.unpack_from('<' + fmt, m, p); p += struct.calcsize('<' + fmt); return v[0] if len(v) == 1 else v
    def st():
        nonlocal p
        n = rd('Q'); s = m[p:p + n].decode('utf-8', 'replace'); p += n; return s
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}; F = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    def val(t):
        nonlocal p
        if t == 8: return st()
        if t == 9:
            et, n = rd('I'), rd('Q')
            if et == 8: return [st() for _ in range(n)]
            p += SZ[et] * n; return ('array', n)
        return rd(F[t])
    rd('I'); nt, nk = rd('Q'), rd('Q'); kv = {}
    for _ in range(nk): k = st(); kv[k] = val(rd('I'))
    T = {}
    for _ in range(nt):
        k = st(); nd = rd('I'); dims = [rd('Q') for _ in range(nd)]; ty = rd('I'); T[k] = (dims, ty, rd('Q'))
    al = kv.get('general.alignment', 32); base = (p + al - 1) // al * al
    return {k: (d, t, base + o) for k, (d, t, o) in T.items()}, m, kv
def rows_f32(T, m, name, ids=None):
    """rows of a tensor as float32 (F32, BF16, F16, Q8_0)"""
    (k, n), ty, o = T[name]; rb = {0: 4 * k, 1: 2 * k, 30: 2 * k, 8: k // 32 * 34}[ty]; ids = range(n) if ids is None else ids; out = np.empty((len(ids), k), np.float32)
    for i, r in enumerate(ids):
        b = m[o + r * rb:o + (r + 1) * rb]
        if ty == 0: out[i] = np.frombuffer(b, np.float32)
        elif ty == 30: out[i] = bf16(b)
        elif ty == 1: out[i] = np.frombuffer(b, np.float16)
        else:
            a = np.frombuffer(b, np.uint8).reshape(-1, 34); out[i] = (a[:, 2:].view(np.int8) * a[:, :2].copy().view(np.float16).astype(np.float32)).reshape(-1)
    return out

def rms(x, w): return x * (1.0 / cp.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)) * w
def rope(x, pos):
    """x [n, h, HD], pos [n]: halves rotated, theta 1e7"""
    f = 1.0 / (1e7 ** (cp.arange(0, HD, 2, dtype=cp.float64) / HD)); a = (pos.astype(cp.float64)[:, None] * f[None]).astype(cp.float64)
    c, s = cp.cos(a).astype(cp.float32)[:, None], cp.sin(a).astype(cp.float32)[:, None]; u, v = x[..., :HD // 2], x[..., HD // 2:]
    return cp.concatenate([u * c - v * s, v * c + u * s], -1)

class DFlash2:
    def __init__(self, path, embed_mask, vocab, head):
        """embed_mask [D]: the main model's embedding of the mask token; vocab: ids of the head's rows (sorted); head [n, D]"""
        w = safetensors(path); g = lambda k: cp.asarray(w[k]); self.w = {k: g(k) for k in w if 'codebook' not in k}
        self.A, self.B = w['candidate_selector.predecessor_codebook'], cp.asarray(w['candidate_selector.successor_codebook'][vocab]); self.vocab = np.asarray(vocab); self.head = cp.asarray(head); self.mask = cp.asarray(embed_mask)
        self.Asub = cp.asarray(self.A[self.vocab])
    def context(self, taps, pos):
        """taps [n, 5 D] -> per layer (K [n, NKV, HD], V [n, NKV, HD])"""
        W = self.w; c = rms(taps @ W['fc.weight'].T, W['hidden_norm.weight']); out = []
        for l in range(NL):
            p = f'layers.{l}.self_attn.'; k = (c @ W[p + 'k_proj.weight'].T).reshape(-1, NKV, HD); v = (c @ W[p + 'v_proj.weight'].T).reshape(-1, NKV, HD); out.append((rope(rms(k, W[p + 'k_norm.weight']), pos), v))
        return out
    def conv(self, x, delta, base):
        """x [n, BLK, D], delta [n, BLK, 2, 128], base [2, D]"""
        c = base[None, None] + cp.repeat(delta, 16, axis=-1); y = c[:, :, 0] * x; y[:, 1:] += c[:, 1:, 1] * x[:, :-1]; return y
    def hidden(self, emb, P, ctx, ctx_pos0):
        """emb [n, D] anchors' embeddings, P [n] their positions; ctx: K/V of positions ctx_pos0 .. ; returns [n, BLK, D] normalised"""
        W = self.w; n = len(P); P = cp.asarray(P); h = cp.concatenate([emb[:, None], cp.broadcast_to(self.mask, (n, BLK - 1, D))], 1); bp = (P[:, None] + cp.arange(BLK)[None])
        nc = ctx[0][0].shape[0]; cpos = cp.arange(nc) + ctx_pos0
        # who may be read: context rows below the anchor and inside each row's window; block rows up to itself
        mc = (cpos[None, None] < P[:, None, None]) & (cpos[None, None] > bp[..., None] - WIN); mb = cp.broadcast_to(cp.tril(cp.ones((BLK, BLK), bool)), (n, BLK, BLK)); mask = cp.concatenate([mc, mb], -1)
        for l in range(NL):
            q = f'layers.{l}.'; x = rms(h, W[q + 'input_layernorm.weight']); dl = (x @ W[q + 'attention_conv.kernel_projection.weight'].T).reshape(n, BLK, 2, 2, 128); bk = W[q + 'attention_conv.base_kernel']
            x = self.conv(x, dl[:, :, 0], bk[0]); a = q + 'self_attn.'; fl = x.reshape(-1, D); fp = bp.reshape(-1)
            Q = rope(rms((fl @ W[a + 'q_proj.weight'].T).reshape(-1, NH, HD), W[a + 'q_norm.weight']), fp).reshape(n, BLK, NH, HD)
            K = rope(rms((fl @ W[a + 'k_proj.weight'].T).reshape(-1, NKV, HD), W[a + 'k_norm.weight']), fp).reshape(n, BLK, NKV, HD); V = (fl @ W[a + 'v_proj.weight'].T).reshape(n, BLK, NKV, HD)
            o = cp.empty((n, BLK, NH, HD), cp.float32)
            for g in range(NKV):
                Qg = Q[:, :, g * 8:(g + 1) * 8]; s = cp.concatenate([cp.einsum('nbhd,cd->nbhc', Qg, ctx[l][0][:, g]), cp.einsum('nbhd,ncd->nbhc', Qg, K[:, :, g])], -1) / HD ** 0.5
                s = cp.where(mask[:, :, None], s, -cp.inf); s = cp.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
                o[:, :, g * 8:(g + 1) * 8] = cp.einsum('nbhc,cd->nbhd', s[..., :nc], ctx[l][1][:, g]) + cp.einsum('nbhc,ncd->nbhd', s[..., nc:], V[:, :, g])
            h = h + self.conv(o.reshape(n, BLK, D) @ W[a + 'o_proj.weight'].T, dl[:, :, 1], bk[1])
            x = rms(h, W[q + 'post_attention_layernorm.weight']); dl = (x @ W[q + 'mlp_conv.kernel_projection.weight'].T).reshape(n, BLK, 2, 2, 128); bk = W[q + 'mlp_conv.base_kernel']; x = self.conv(x, dl[:, :, 0], bk[0])
            u = x @ W[q + 'mlp.gate_proj.weight'].T; u = u / (1 + cp.exp(-u)) * (x @ W[q + 'mlp.up_proj.weight'].T); h = h + self.conv(u @ W[q + 'mlp.down_proj.weight'].T, dl[:, :, 1], bk[1])
        return rms(h, W['norm.weight'])
    def lattice(self, hid, anchors):
        """hid [n, BLK, D] -> ids [n, 7, 16] (row numbers of the head), scores [n, 7, 16, 16] (slot, predecessor, candidate); slot 0: every predecessor is the anchor"""
        n = hid.shape[0]; h = hid[:, 1:]; lg = h.reshape(-1, D) @ self.head.T; ix = cp.argpartition(-lg, TOPK, axis=1)[:, :TOPK]; U = cp.take_along_axis(lg, ix, 1); od = cp.argsort(-U, axis=1); ix = cp.take_along_axis(ix, od, 1).reshape(n, 7, TOPK); U = cp.take_along_axis(U, od, 1).reshape(n, 7, TOPK)
        hp = h @ self.w['candidate_selector.hidden_projection.weight'].T; pre = cp.empty((n, 7, TOPK, 256), cp.float32); pre[:, 0] = cp.asarray(self.A[np.asarray(anchors)])[:, None]; pre[:, 1:] = self.Asub[ix[:, :-1]]
        return ix, U[:, :, None] + cp.einsum('nspr,nscr->nspc', pre * hp[:, :, None], self.B[ix]), U
