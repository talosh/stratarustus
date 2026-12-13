"""T024: is the P5000's kernel code in two binaries the same? Compares the sm_61 machine code of every kernel by name.
usage: pascal_code.py <RC2 binary> <new binary>      (cuobjdump on PATH)"""
import re, subprocess, sys, hashlib
def code(b):
    t = subprocess.run(["cuobjdump", "-sass", "-arch", "sm_61", b], capture_output=True, text=True, check=True).stdout
    out = {}
    for m in re.finditer(r"Function : (\S+)\n(.*?)(?=\n\s*Function : |\nFatbin|\Z)", t, re.S):
        # strip the translation unit's hash from internal names, and layout-only text
        n = re.sub(r"_GLOBAL__N__?[0-9A-Za-z_]*?_cu_[0-9a-f]{8}(_\d+)?", "ANON", m[1]); n = re.sub(r"^_ZN\d+ANON", "_ZNANON", n); n = re.sub(r"^_ZN\d+_GLOBAL__N__[0-9a-f]{8}_", "_ZNANON_", n)
        n = re.sub(r"^_ZNANON_\d+_\w+?_cu_\w*?(?=\d+[a-z]\w*_k)", "_ZNANON", n)  # the first extern "C" name of the file
        body = "\n".join(re.sub(r"\s+", " ", l).strip() for l in m[2].splitlines() if re.match(r"\s+/\*[0-9a-f]{4}", l) or re.match(r"\s+/\* 0x", l))
        out.setdefault(n, set()).add(hashlib.md5(body.encode()).hexdigest())
    return out
a, b = code(sys.argv[1]), code(sys.argv[2])
same = [k for k in a if k in b and a[k] == b[k]]; diff = [k for k in a if k in b and a[k] != b[k]]; gone = [k for k in a if k not in b]
print(f"{len(a)} kernels in the first, {len(b)} in the second: {len(same)} identical, {len(diff)} changed, {len(gone)} missing, {len([k for k in b if k not in a])} new")
for k in diff: print("  changed:", k[:140])
for k in gone: print("  missing:", k[:140])
sys.exit(bool(diff or gone))
