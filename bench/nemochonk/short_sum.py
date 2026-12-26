# short.sh's rounds as a table: milliseconds from request to the last token read, by prompt length and setting (mean of the rounds after the first)
import re, sys, collections
T = collections.defaultdict(list)
for l in sys.stdin:
    m = re.match(r"round (\d+) .*\[(.*)\]: (\d+) tokens at (\d+) t/s; Read \{ (.*) \}", l)
    if m: T[int(m[3]), m[2]].append((int(m[1]), int(m[3]) / float(m[4]) * 1e3, m[5]))
    elif "rror" in l or "panick" in l: print(l.strip())
f = lambda s, k: float(re.search(r"\b%s: ([\d.]+)" % k, s)[1])
for (n, s), v in sorted(T.items()):
    w = [x for x in v if x[0] > 0] or v
    a = lambda k: sum(f(x[2], k) for x in w) / len(w)
    print(f"{n:5} tokens  {s:34} {sum(x[1] for x in w) / len(w):7.0f} ms (first round {v[0][1]:.0f}); copied {a('copied'):.0f}, CPU {a('cpu'):.0f}, waited for the CPU {a('cpu_wait') * 1e3:.0f} ms")
