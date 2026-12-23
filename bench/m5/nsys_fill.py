"""T095: prompt kernels whose launch cannot fill the card. Blocks per SM and warps per SM of every launch shape, by time.
usage: nsys_fill.py <sqlite> [SMs of the card, 72] [blocks per SM below which a launch is listed, 3]"""
import sqlite3, sys
c = sqlite3.connect(sys.argv[1]); SM = int(sys.argv[2]) if len(sys.argv) > 2 else 72; LIM = float(sys.argv[3]) if len(sys.argv) > 3 else 3
rows = c.execute("""select s.value, gridX * gridY * gridZ, gridX, gridY, blockX * blockY * blockZ, count(*), sum(k.end - k.start) / 1e6
    from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName = s.id where k.deviceId = 0 group by 1, 3, 4, 5""").fetchall()
tot = sum(r[6] for r in rows); low = [r for r in rows if r[1] < LIM * SM]
print(f"card 0: {tot:.0f} ms of kernels, {100 * sum(r[6] for r in low) / tot:.0f}% in launches under {LIM:g} blocks per SM ({SM} SMs)")
print(f"{'kernel':24} {'grid':>11} {'threads':>7} {'blk/SM':>7} {'warps/SM':>8} {'n':>6} {'mean us':>8} {'ms':>7} {'share':>6}")
for n, b, gx, gy, th, k, ms in sorted(low, key=lambda r: -r[6]):
    if ms / tot > 0.002: print(f"{n:24} {gx:5d} x{gy:4d} {th:7d} {b / SM:7.2f} {b * th / 32 / SM:8.1f} {k:6d} {1e3 * ms / k:8.1f} {ms:7.1f} {100 * ms / tot:5.1f}%")
