#!/usr/bin/env python3
"""A3 validation: HF transformers (the model's source of truth) on the official BF16 checkpoint, f32 activations, CPU.

Writes oracle-format dumps that `strata-wm oracle-compare` and `bench/oracle/kl.py` read, plus the QSA indexer's
selections in the format of `strata-wm ref-forward` (`selections.txt`: "<pos> <layer> <first token of each selected
complete group>...", only for positions past the dense limit 2048 + 3).

usage: hf_qsa_ref.py <hf-dir> <tokens-file> <out-dir> [--logits-from P]

Memory: the checkpoint is ~106 GB (41 GB of it the PLE n-gram table), more than fits next to anything else. So the
model is built on the meta device, every weight is a zero-copy mmap of its safetensors bytes (BF16), and each decoder
layer is widened to f32 just before it runs and dropped after (forward hooks). Embedding, final mixer and LM head stay
f32. The n-gram table (128 checkpoint shards) is looked up shard by shard from the mmap. One forward over the whole
sequence, eager attention (the mask is built from the indexer's top-k indices, as HF does).
"""
import json, math, mmap, os, struct, sys, time
import numpy as np
import torch
from torch import nn

torch.set_grad_enabled(False)
# WM_REF_DEVICE=cuda: each decoder layer's weights go to the GPU (f32) just before it runs and are dropped after;
# activations live on the GPU. Same f32 arithmetic as on the CPU (TF32 off).
DEV = torch.device(os.environ.get('WM_REF_DEVICE', 'cpu'))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class Ckpt:
    def __init__(self, d):
        self.d = d
        self.map = json.load(open(os.path.join(d, 'model.safetensors.index.json')))['weight_map']
        self.files = {}

    def _file(self, f):
        if f not in self.files:
            fh = open(os.path.join(self.d, f), 'rb')
            (n,) = struct.unpack('<Q', fh.read(8))
            hdr = json.loads(fh.read(n))
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self.files[f] = (hdr, 8 + n, mm)
        return self.files[f]

    def get(self, key):
        """Zero-copy (read-only mmap) tensor in its stored dtype."""
        hdr, base, mm = self._file(self.map[key])
        h = hdr[key]
        a, b = h['data_offsets']
        dt = {'BF16': (np.int16, torch.bfloat16), 'F32': (np.float32, torch.float32), 'I64': (np.int64, torch.int64), 'F16': (np.float16, torch.float16)}[h['dtype']]
        arr = np.frombuffer(mm, dtype=dt[0], count=(b - a) // np.dtype(dt[0]).itemsize, offset=base + a).reshape(h['shape'])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # non-writable buffer: we never write
            t = torch.from_numpy(arr)
        return t.view(dt[1]) if dt[1] in (torch.bfloat16,) else t


class ShardedEmbedding(nn.Module):
    """nn.Embedding over the checkpoint's row shards (shard_i holds rows i*n .. i*n+n-1), f32 output."""

    def __init__(self, shards):
        super().__init__()
        self.shards = shards
        self.n = shards[0].shape[0]
        self.weight = shards[0]  # for .device in the caller

    def forward(self, ids):
        flat = ids.reshape(-1).cpu()
        out = torch.empty(flat.shape[0], self.shards[0].shape[1], dtype=torch.float32)
        s, r = flat // self.n, flat % self.n
        for si in torch.unique(s).tolist():
            m = s == si
            out[m] = self.shards[si][r[m]].float()
        return out.reshape(*ids.shape, -1).to(DEV)


def main():
    args = [a for a in sys.argv[1:]]
    lfrom = 0
    if '--logits-from' in args:
        i = args.index('--logits-from'); lfrom = int(args[i + 1]); del args[i:i + 2]
    hfdir, tokf, out = args
    os.makedirs(out, exist_ok=True)
    ids = [int(x) for x in open(tokf).read().replace(',', ' ').split()]
    T = len(ids)
    from transformers import AutoConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as Q

    cfg = AutoConfig.from_pretrained(hfdir).text_config
    cfg._attn_implementation = 'eager'
    from accelerate import init_empty_weights
    with init_empty_weights(include_buffers=False):
        model = Q.Qwen4MoeForCausalLM(cfg)
    model.eval()
    ck = Ckpt(hfdir)

    def ckey(name):
        if name == 'lm_head.weight':
            return name
        assert name.startswith('model.'), name
        return 'model.language_model.' + name[len('model.'):]

    def setp(mod, pname, t):
        mod._parameters[pname] = nn.Parameter(t, requires_grad=False)

    def modof(name):
        *path, p = name.split('.')
        m = model
        for x in path:
            m = getattr(m, x)
        return m, p

    lazy = {}  # module -> [(param owner, pname, mmap tensor)]
    for name, p in list(model.named_parameters()):
        owner, pn = modof(name)
        if '.ngram_embedding.' in name:
            continue
        t = ck.get(ckey(name))
        assert tuple(t.shape) == tuple(p.shape), (name, t.shape, p.shape)
        if name.startswith('model.layers.'):
            li = int(name.split('.')[2])
            lazy.setdefault(li, []).append((owner, pn, t))
            setp(owner, pn, t)
        else:
            setp(owner, pn, t.float().clone().to(DEV))
    # PLE n-gram table: sharded lookup on the mmap
    for li, layer in enumerate(model.model.layers):
        if layer.ple is not None:
            pe = layer.ple.ple_embedding
            pre = f'model.language_model.layers.{li}.ple.ple_embedding.ngram_embedding.'
            n_sh = sum(1 for k in ck.map if k.startswith(pre))
            pe.ngram_embedding = ShardedEmbedding([ck.get(f'{pre}shard_{i}.weight') for i in range(n_sh)])
            # buffers from the checkpoint (they are also derived at init; must agree)
            for b in ('layer_multipliers', 'ngram_heads_offsets', 'ngram_heads_vocab_sizes'):
                v = ck.get(f'model.language_model.layers.{li}.ple.ple_embedding.{b}').clone()
                assert torch.equal(v, getattr(pe, b)), b
    # buffers made at init (rotary inv_freq, PLE offsets, ...) to the device
    for mname, mod in model.named_modules():
        for bn, b in list(mod._buffers.items()):
            if b is not None and b.device.type != 'meta':
                mod._buffers[bn] = b.to(DEV)
    missing = [n for n, p in model.named_parameters() if p.device.type == 'meta']
    assert not missing, missing[:5]

    def pre(li):
        def f(mod, a, kw):
            for owner, pn, t in lazy[li]:
                setp(owner, pn, t.to(DEV).float())
        return f

    def post(li):
        def f(mod, a, kw, o):
            for owner, pn, t in lazy[li]:
                setp(owner, pn, t)
            print(f'  layer {li} done {time.time() - t0:.0f} s', flush=True)
        return f

    taps = {}
    for li, layer in enumerate(model.model.layers):
        layer.register_forward_pre_hook(pre(li), with_kwargs=True)
        layer.register_forward_hook(post(li), with_kwargs=True)

        def tap(li):
            def f(mod, a, kw, o):
                taps[li] = o[0].reshape(T, 4, -1).mean(1).float().cpu().numpy().copy()
            return f
        layer.register_forward_hook(tap(li), with_kwargs=True)
    sels = {}
    for li, layer in enumerate(model.model.layers):
        if layer.layer_type != 'linear_attention':
            def hk(li):
                def f(mod, a, kw, o):
                    sels[li] = o[0].cpu().numpy().copy()  # [T, 2048 + 3] token indices, -1 padded
                return f
            layer.self_attn.indexer.register_forward_hook(hk(li), with_kwargs=True)

    t0 = time.time()
    x = torch.tensor([ids], dtype=torch.long, device=DEV)
    hs = model.model(input_ids=x, use_cache=False).last_hidden_state  # after the final hyper-connection mixer
    print(f'forward {time.time() - t0:.0f} s', flush=True)
    D = cfg.hidden_size
    n_taps = cfg.num_hidden_layers - 1
    with open(os.path.join(out, 'taps.bin'), 'wb') as f:
        f.write(struct.pack('<4i', 0x50415453, 1, D, n_taps) + struct.pack(f'<{n_taps}i', *range(n_taps)))
        for p in range(T):
            f.write(struct.pack('<2i', p, ids[p]))
            for l in range(n_taps):
                f.write(taps[l][p].astype('<f4').tobytes())
    W = model.lm_head.weight
    with open(os.path.join(out, 'logits.bin'), 'wb') as f:
        for p0 in range(lfrom, T, 64):
            lg = (hs[0, p0:p0 + 64].float() @ W.T).cpu().numpy()
            for k in range(lg.shape[0]):
                f.write(struct.pack('<4i', 0x53474F4C, 1, lg.shape[1], p0 + k) + struct.pack('<q', p0 + k))
                f.write(lg[k].astype('<f4').tobytes())
    with open(os.path.join(out, 'selections.txt'), 'w') as f:
        for p in range(T):
            if p + 1 <= 2048 + 3:
                continue
            for l in sorted(sels):
                s = sels[l][p]
                g = sorted(int(t) for t in s if t >= 0 and t % 4 == 0 and t + 4 <= p + 1)
                f.write(f'{p} {l} ' + ' '.join(map(str, g)) + '\n')
    print(f'done {time.time() - t0:.0f} s', flush=True)


main()
