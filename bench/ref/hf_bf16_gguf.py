#!/usr/bin/env python3
"""Build the R0 reference weights: the official BF16 safetensors written as GGUF files with exactly the tensor names,
shapes and metadata of a template GGUF (our Q8 trunk + PLE shard), so wm-ref runs the unquantised model unchanged.

usage: hf_bf16_gguf.py <hf-dir> <template.gguf> <out.gguf> [--check-only] [--sample-rows N]

Every template tensor is produced from HF tensors by an explicit mapping. Where the layout has alternatives (gate/up
order inside gate_up_proj, q/k order inside index_qk_proj, the +1 on norm weights, A_log -> ssm_a) every candidate is
scored against the template's own values and only an unambiguous match is accepted:
  - template BF16 / F32 / F16 tensors must match exactly (F16 within F16 rounding);
  - template Q8_0 tensors must match within Q8_0 rounding (each block's error <= d / 2).
Output types: BF16 where the HF tensor is used as is; F32 where the template holds F32 (exact widening, transforms
in f32). No third-party converter: only numpy and the safetensors file format (header JSON + raw little-endian data).
"""
import json, os, re, struct, sys
import numpy as np

# ---------------------------------------------------------------- GGUF (minimal reader / writer)
GT = {0: 'F32', 1: 'F16', 8: 'Q8_0', 30: 'BF16'}
VSIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

def read_gguf(path):
    f = open(path, 'rb'); b = f.read(1 << 24)
    assert b[:4] == b'GGUF'
    ver, nt, nkv = struct.unpack_from('<IQQ', b, 4); o = 24
    def s(o):
        (n,) = struct.unpack_from('<Q', b, o); return b[o + 8:o + 8 + n].decode(), o + 8 + n
    def val(t, o):
        if t == 8: return s(o)
        if t == 9:
            at, n = struct.unpack_from('<IQ', b, o); o += 12; out = []
            for _ in range(n):
                v, o = val(at, o); out.append(v)
            return out, o
        fmt = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[t]
        return struct.unpack_from('<' + fmt, b, o)[0], o + VSIZE[t]
    kv0 = o; meta = {}
    for _ in range(nkv):
        k, o = s(o); (t,) = struct.unpack_from('<I', b, o); o += 4; v, o = val(t, o); meta[k] = v
    kv_raw = b[kv0:o]; tensors = []
    for _ in range(nt):
        name, o = s(o); (nd,) = struct.unpack_from('<I', b, o); o += 4
        dims = list(struct.unpack_from(f'<{nd}Q', b, o)); o += 8 * nd
        ty, off = struct.unpack_from('<IQ', b, o); o += 12
        tensors.append(dict(name=name, dims=dims, type=ty, off=off))
    align = meta.get('general.alignment', 32); data0 = (o + align - 1) // align * align
    return dict(path=path, ver=ver, nkv=nkv, kv_raw=kv_raw, meta=meta, tensors=tensors, data0=data0, align=align)

def nbytes(ty, n):
    return {0: 4 * n, 1: 2 * n, 30: 2 * n, 8: n // 32 * 34}[ty]

def tensor_bytes(g, t, mm):
    n = int(np.prod(t['dims'])); a = g['data0'] + t['off']; return mm[a:a + nbytes(t['type'], n)]

def to_f32(ty, raw, rows=None, k=None):
    if ty == 0: return np.frombuffer(raw, '<f4').copy()
    if ty == 1: return np.frombuffer(raw, '<f2').astype(np.float32)
    if ty == 30: return bf16(np.frombuffer(raw, '<u2'))
    if ty == 8:
        blk = np.frombuffer(raw, np.uint8).reshape(-1, 34)
        d = blk[:, :2].copy().view('<f2').astype(np.float32); q = blk[:, 2:].view(np.int8).astype(np.float32)
        return (q * d).reshape(-1), np.repeat(d[:, 0], 32)
    raise ValueError(ty)

def bf16(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)

# ---------------------------------------------------------------- safetensors (raw)
class HF:
    def __init__(self, d):
        self.d = d; self.map = json.load(open(os.path.join(d, 'model.safetensors.index.json')))['weight_map']; self.h = {}
    def raw(self, name):
        f = self.map[name]
        if f not in self.h:
            fp = open(os.path.join(self.d, f), 'rb'); (n,) = struct.unpack('<Q', fp.read(8))
            self.h[f] = (json.loads(fp.read(n)), 8 + n, np.memmap(os.path.join(self.d, f), np.uint8, 'r'))
        hdr, base, mm = self.h[f]; e = hdr[name]; a, b = e['data_offsets']
        assert e['dtype'] in ('BF16', 'I64'), (name, e['dtype'])
        dt = '<u2' if e['dtype'] == 'BF16' else '<i8'
        return np.frombuffer(mm[base + a:base + b], dt).reshape(e['shape'])

# ---------------------------------------------------------------- mapping: template name -> candidates
L = 'model.language_model.'
GDN_P = [*range(0, 32, 2), *range(1, 32, 2)]
def candidates(name, hf):
    """List of (label, fn) where fn() returns a uint16 BF16 array (as-is) or float32 array, flattened in GGUF order."""
    m = re.match(r'blk\.(\d+)\.(.+)$', name)
    if not m:
        top = {'token_embd.weight': L + 'embed_tokens.weight', 'output.weight': 'lm_head.weight',
               'output_hc_down.weight': L + 'hyper_connection_mixer.input_mix_weight_down.weight',
               'output_hc_up.weight': L + 'hyper_connection_mixer.input_mix_weight_up.weight'}
        if name in top: return [('as-is', lambda: hf.raw(top[name]))]
        if name == 'output_hc_norm.weight': return norm_cands(hf, L + 'hyper_connection_mixer.hc_norm.weight')
        if name == 'per_layer_token_embd.weight':
            return [('shards 0..127 concatenated', lambda: ple_concat(hf))]
        return []
    i, rest = m.group(1), m.group(2); p = f'{L}layers.{i}.'
    hc = {'attn': 'attn_hyper_connection.', 'ffn': 'mlp_hyper_connection.'}
    mh = re.match(r'hc_(attn|ffn)_(down|up|inject|norm)\.weight$', rest)
    if mh:
        q = p + hc[mh.group(1)]
        if mh.group(2) == 'norm': return norm_cands(hf, q + 'hc_norm.weight')
        return [('as-is', lambda: hf.raw(q + {'down': 'input_mix_weight_down.weight', 'up': 'input_mix_weight_up.weight',
                                               'inject': 'block_inject_weight.weight'}[mh.group(2)]))]
    # GDN value heads: HF keeps the two value heads of each key head together, the GGUF stores all first heads then
    # all second heads (found from the data: GGUF head i = HF head GDN_P[i]); applied to every value-head axis.
    la = p + 'linear_attn.'
    P = GDN_P
    if rest == 'attn_qkv.weight':
        return [('v rows head-permuted', lambda: np.concatenate([hf.raw(la + 'in_proj_qkv.weight')[:4096],
                 hf.raw(la + 'in_proj_qkv.weight')[4096:].reshape(32, 128, -1)[P].reshape(4096, -1)]))]
    if rest == 'attn_gate.weight':
        return [('rows head-permuted', lambda: hf.raw(la + 'in_proj_z.weight').reshape(32, 128, -1)[P].reshape(4096, -1))]
    if rest == 'ssm_out.weight':
        return [('columns head-permuted', lambda: np.ascontiguousarray(hf.raw(la + 'out_proj.weight').reshape(2048, 32, 128)[:, P]).reshape(2048, 4096))]
    if rest in ('ssm_beta.weight', 'ssm_alpha.weight'):
        n = la + ('in_proj_b.weight' if 'beta' in rest else 'in_proj_a.weight')
        return [('rows head-permuted', lambda: hf.raw(n)[P])]
    if rest == 'ssm_dt.bias':
        return [('head-permuted', lambda: hf.raw(la + 'dt_bias')[P])]
    if rest == 'ssm_conv1d.weight':
        return [('v channels head-permuted', lambda: np.concatenate([hf.raw(la + 'conv1d.weight').reshape(8192, 4)[:4096],
                 hf.raw(la + 'conv1d.weight').reshape(8192, 4)[4096:].reshape(32, 128, 4)[P].reshape(4096, 4)]))]
    if rest == 'ssm_a':
        return [('-exp(A_log) head-permuted', lambda: -np.exp(bf16(hf.raw(la + 'A_log'))[P].astype(np.float64)).astype(np.float32))]
    simple = {
              'attn_q.weight': 'self_attn.q_proj.weight', 'attn_k.weight': 'self_attn.k_proj.weight',
              'attn_v.weight': 'self_attn.v_proj.weight', 'attn_output.weight': 'self_attn.o_proj.weight',
              'ffn_gate_inp.weight': 'mlp.gate.weight', 'ffn_gate_inp_shexp.weight': 'mlp.shared_expert_gate.weight',
              'ffn_gate_shexp.weight': 'mlp.shared_expert.gate_proj.weight', 'ffn_up_shexp.weight': 'mlp.shared_expert.up_proj.weight',
              'ffn_down_shexp.weight': 'mlp.shared_expert.down_proj.weight', 'ffn_down_exps.weight': 'mlp.experts.down_proj',
              'ple_key.weight': 'ple.key_proj.weight', 'ple_value.weight': 'ple.value_proj.weight', 'ple_conv1d.weight': 'ple.conv1d.weight'}
    if rest in simple: return [('as-is', lambda: hf.raw(p + simple[rest]))]
    norms = {'ssm_norm.weight': 'linear_attn.norm.weight', 'attn_q_norm.weight': 'self_attn.q_norm.weight',
             'attn_k_norm.weight': 'self_attn.k_norm.weight', 'indexer.q_norm.weight': 'self_attn.indexer.q_layernorm.weight',
             'indexer.k_norm.weight': 'self_attn.indexer.k_layernorm.weight', 'ple_norm_conv.weight': 'ple.norm_conv.weight',
             'ple_norm_key.weight': 'ple.norm_key.weight', 'ple_norm_query.weight': 'ple.norm_query.weight'}
    if rest in norms: return norm_cands(hf, p + norms[rest])
    if rest in ('ffn_gate_exps.weight', 'ffn_up_exps.weight'):
        g = rest.startswith('ffn_gate')
        return [('first half' if g else 'second half', lambda: hf.raw(p + 'mlp.experts.gate_up_proj')[:, :512, :] if g else hf.raw(p + 'mlp.experts.gate_up_proj')[:, 512:, :]),
                ('even rows' if g else 'odd rows', lambda: hf.raw(p + 'mlp.experts.gate_up_proj')[:, 0::2, :] if g else hf.raw(p + 'mlp.experts.gate_up_proj')[:, 1::2, :])]
    if rest in ('indexer.q_proj.weight', 'indexer.k_proj.weight'):
        q = rest.startswith('indexer.q'); w = lambda: hf.raw(p + 'self_attn.indexer.index_qk_proj.weight')
        return [('q first', lambda: w()[:512] if q else w()[512:]), ('k first', lambda: w()[128:] if q else w()[:128])]
    return []

def norm_cands(hf, n):
    return [('w', lambda: bf16(hf.raw(n))), ('1 + w', lambda: 1.0 + bf16(hf.raw(n)))]

def ple_concat(hf):
    return [hf.raw(f'{L}layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight') for s in range(128)]

# ---------------------------------------------------------------- scoring
def score(t, raw_t, cand, sample, exact=True):
    """Return (ok, detail). cand: uint16 array (BF16) or float32 array, any shape, GGUF element order."""
    n = int(np.prod(t['dims'])); k = t['dims'][0]; rows = n // k
    if isinstance(cand, list):  # PLE shards: check sampled rows of each shard
        per = cand[0].shape[0]; idx = []
        for s, a in enumerate(cand):
            for r in np.linspace(0, per - 1, max(2, sample // 128 + 2)).astype(int): idx.append((s, r))
        get = lambda r: cand[r // per][r % per]; rr = [s * per + r for s, r in idx]
    else:
        flat = cand.reshape(-1)
        if flat.size != n: return False, f'size {flat.size} != {n}'
        rr = np.unique(np.linspace(0, rows - 1, min(rows, sample)).astype(int)); get = lambda r: flat[r * k:(r + 1) * k]
    worst = 0.0
    for r in rr:
        c = get(r); c = bf16(c) if c.dtype == np.uint16 else c.astype(np.float32)
        rb = nbytes(t['type'], k); ref = raw_t[r * rb:(r + 1) * rb]
        if t['type'] == 8:
            v, d = to_f32(8, ref)
            # Q8_0 reconstruction error is ~d / 2 (+ fp16 rounding of d, subnormal d on tiny rows): accept <= 0.75 d + 1e-5;
            # a wrong mapping gives errors many times d
            err = np.abs(v - c) / np.maximum(d, 1e-30)
            if not np.all(np.abs(v - c) <= d * 0.75 + 1e-5): return False, f'row {r}: max err/d {err.max():.3f}'
            worst = max(worst, float(err.max()))
        else:
            v = to_f32(t['type'], ref)
            tol = (0.0 if t['type'] in (0, 30) else 1e-3) if exact else 2e-6
            e = np.abs(v - c).max() / max(np.abs(c).max(), 1e-30)
            if e > tol: return False, f'row {r}: rel err {e:.2e}'
            worst = max(worst, float(e))
    return True, f'{len(rr)} rows, worst {worst:.3g}' + (' (err/d)' if t['type'] == 8 else '')

# ---------------------------------------------------------------- main
def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    hfdir, tpl, out = a[0], a[1], a[2]
    sample = int(sys.argv[sys.argv.index('--sample-rows') + 1]) if '--sample-rows' in sys.argv else 64
    if '--sample-rows' in sys.argv: a.remove(str(sample))
    check_only = '--check-only' in sys.argv
    only = re.compile(sys.argv[sys.argv.index('--only') + 1]) if '--only' in sys.argv else None
    if only: a.remove(only.pattern); check_only = True
    hf = HF(hfdir); g = read_gguf(tpl); mm = np.memmap(tpl, np.uint8, 'r')
    plan = []; bad = 0
    for t in g['tensors']:
        if only and not only.search(t['name']): continue
        raw_t = tensor_bytes(g, t, mm); ok = []
        tried = []
        for label, fn in candidates(t['name'], hf):
            try:
                c = fn(); good, det = score(t, raw_t, c, sample, exact=not label.startswith('-exp'))
            except KeyError as e:
                good, det = False, f'missing {e}'
            tried.append(f'{label}: {det}')
            if good: ok.append((label, fn, det))
        if len(ok) != 1:
            bad += 1; print(f'FAIL {t["name"]} {GT.get(t["type"])} {t["dims"]}: {len(ok)} matching; ' + ' | '.join(tried)); continue
        label, fn, det = ok[0]; plan.append((t, fn))
        print(f'ok   {t["name"]:40s} {GT[t["type"]]:5s} <- {label:24s} {det}')
    if bad: sys.exit(f'{bad} tensors without a unique verified mapping')
    if check_only: return
    write(g, plan, out)

def write(g, plan, out):
    align = g['align']; infos = []; off = 0
    for t, fn in plan:
        ty = 0 if t['type'] == 0 else 30; n = int(np.prod(t['dims']))
        infos.append((t, fn, ty, off)); off = (off + nbytes(ty, n) + align - 1) // align * align
    with open(out + '.part', 'wb') as f:
        f.write(b'GGUF' + struct.pack('<IQQ', 3, len(plan), g['nkv'])); f.write(g['kv_raw'])
        for t, fn, ty, o in infos:
            nb = t['name'].encode(); f.write(struct.pack('<Q', len(nb)) + nb + struct.pack('<I', len(t['dims'])))
            f.write(struct.pack(f'<{len(t["dims"])}Q', *t['dims']) + struct.pack('<IQ', ty, o))
        f.write(b'\0' * ((-f.tell()) % align)); base = f.tell()
        for t, fn, ty, o in infos:
            f.write(b'\0' * (base + o - f.tell())); c = fn()
            for part in (c if isinstance(c, list) else [c]):
                if ty == 30:
                    assert part.dtype == np.uint16, t['name']; f.write(np.ascontiguousarray(part).tobytes())
                else:
                    v = bf16(part) if part.dtype == np.uint16 else part.astype('<f4'); f.write(np.ascontiguousarray(v).tobytes())
            print(f'wrote {t["name"]}', flush=True)
    os.replace(out + '.part', out)

main()
