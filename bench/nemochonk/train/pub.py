#!/usr/bin/env python3
"""public texts framed as the model's own writing (files through a tool call, code blocks, prose): pub.py OUT TOKENS SEED   OUT.seqs, OUT.want"""
import sys, os, glob, random, json, subprocess
sys.path.insert(0, "/nvme/stratarustus-nemo/bench/nemochonk"); sys.argv, A = ["tok"], sys.argv
import tok
enc = tok.enc; R = random.Random(int(A[3])); H = os.path.expanduser("~"); MOST = int(A[2])
code = [f for p in (H + "/.rustup/toolchains/1.99.1-x86_64-unknown-linux-gnu/lib/rustlib/src/rust/library/*/src/**/*.rs", H + "/.cargo/registry/src/*/*/src/**/*.rs", "/usr/lib/python3.12/**/*.py", "/nvme/stratarustus-nemo/crates/**/*.rs", "/nvme/stratarustus-nemo/crates/**/*.cu",
        "/nvme/stratarustus-nemo/bench/**/*.py", "/nvme/stratarustus-nemo/tools/**/*.py", "/nvme/stratarustus-nemo/bench/**/*.sh", "/usr/local/cuda-12.9/include/*.h", "/usr/include/*.h", "/usr/include/c++/*/bits/*.h", "/usr/share/nodejs/**/*.js") for f in glob.glob(p, recursive=True) if os.path.isfile(f) and 800 < os.path.getsize(f) < 400_000 and "/target/" not in f and "/raw/" not in f and "/test" not in f]
prose = [f for p in (H + "/.cargo/registry/src/*/*/README.md", H + "/.cargo/registry/src/*/*/CHANGELOG.md", "/nvme/stratarustus-nemo/*.md", "/nvme/stratarustus-nemo/docs/**/*.md", "/usr/share/perl/*/pod/*.pod", "/usr/share/doc/**/README*") for f in glob.glob(p, recursive=True) if os.path.isfile(f) and 1500 < os.path.getsize(f) < 400_000 and not f.endswith(".gz")]
man = [f for s in (1, 2, 3, 5, 7, 8) for f in glob.glob(f"/usr/share/man/man{s}/*.gz") if os.path.isfile(f) and os.path.getsize(f) > 3000]
print(len(code), "sources,", len(prose), "documents,", len(man), "manual pages", flush=True)
EFF = [[36] + enc('{"reasoning_effort": "%s"}' % e) + [37] for e in ("high", "high", "low", "none")]; LEN = (300, 3000)
def cut(t):
    l = t.split("\n"); n = R.randint(30, 400); b = R.randrange(max(1, len(l) - n)) if R.random() < .5 else 0; return "\n".join(x[:400] for x in l[b:b + n]), b
tot = want = 0; ids = []; sp = []; turns = 0
with open(A[1] + ".seqs", "w") as f, open(A[1] + ".want", "w") as g:
    k = 0
    while tot < MOST:
        x = R.random(); eff = R.choice(EFF)
        if x < .72: p = R.choice(code); t, b = cut(open(p, errors="replace").read())
        elif x < .88 or not man: p = R.choice(prose); t, b = cut(open(p, errors="replace").read())
        else:
            p = R.choice(man)
            try: t, b = cut(subprocess.run(["man", "-P", "cat", "-Tutf8", p], capture_output=True, text=True, errors="replace", timeout=20, env={**os.environ, "MANWIDTH": "100", "GROFF_NO_SGR": "1", "MAN_KEEP_FORMATTING": "0"}).stdout)
            except subprocess.TimeoutExpired: continue
        name = "/".join(p.split("/")[-2:]); lang = {"rs": "rust", "py": "python", "sh": "bash", "h": "cpp", "cu": "cpp", "js": "js"}.get(p.split(".")[-1], "")
        if len(t) < 600: continue
        if x < .40: q = R.choice([f"Write {name}.", f"Create the file {name} as we discussed.", f"Put the next part into {name}."]); a = [9] + enc("write_file") + [32] + enc(json.dumps({"path": name, "content": t}, ensure_ascii=False))
        elif x < .72: q = R.choice([f"Show me {name}.", f"What would {name} look like?", f"Write {name} for me, code only."]); a = enc(f"```{lang}\n{t}\n```")
        else: q = R.choice([f"Write the text for {name}.", f"Give me the documentation of {name.split('.')[0]}.", "Continue the document."]); a = enc(t)
        a = a[:R.randint(*LEN)]
        if len(a) < 200: continue
        # several exchanges make a text: longer ones are read faster
        if not ids: ids = [1] + eff; turns = R.randint(3, 8)
        ids += [3] + enc(q) + [4] + a + [2]; sp.append((len(ids) - len(a) - 1, len(ids))); want += len(a) + 1; turns -= 1
        if turns: continue
        n = len(ids); f.write(f"0-{n} " + " ".join(map(str, ids)) + "\n"); g.write(",".join(f"{x}-{y}" for x, y in sp) + "\n"); tot += n; k += 1; ids = []; sp = []
        if k % 500 == 0: print(k, "texts,", tot, "tokens", flush=True)
print("END", k, "texts,", tot, "tokens,", want, "count")
