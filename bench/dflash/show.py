import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ref import gguf
_, _, kv = gguf('/nvme/stratarustus-data/models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf'); V = kv['tokenizer.ggml.tokens']; B = {}
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
B = {chr(c): b for b, c in zip(bs, cs)}; dec = lambda ids: bytes(b for i in ids for ch in V[i] for b in ([B[ch]] if ch in B else ch.encode())).decode('utf-8', 'replace')
if __name__ == '__main__':
    for w in 'chat code json math prose tool'.split():
        ids = [int(x) for x in open(f'/nvme/stratarustus-data/rtx2-runs/wl/{w}.tokens').read().split(',')]; print('==', w, len(ids), repr(dec(ids))[-230:])
    for r in json.load(open(sys.argv[1]))[:6]: print('--', r['wl'], repr(dec(r['reply'][:60])))
