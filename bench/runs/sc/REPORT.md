# P5000: seamless branch results

```
2026-12-16 03:59:33 UTC
commit: 7be35babc6be10095351ec02a56d19b339f1c45a
engine: e12ea07b171e52a9  reference: 0b8ceba
index, name, clocks.current.sm [MHz], clocks.current.memory [MHz], power.limit [W], temperature.gpu, memory.free [MiB], pcie.link.gen.current, pcie.link.width.current
0, Quadro P5000, 139 MHz, 405 MHz, 180.00 W, 34, 16264 MiB, 1, 16
1, Quadro P5000, 139 MHz, 405 MHz, 180.00 W, 40, 16264 MiB, 1, 16
```

## Check
```
.ff 256 t 1 grid 0: three launches 63.0 us, fused 65.9 us (+4.6%)
ff 256 t 2 grid 0: three launches 84.0 us, fused 91.3 us (+8.7%)
ff 256 t 4 grid 0: three launches 131.9 us, fused 149.9 us (+13.7%)
ff 256 t 6 grid 0: three launches 187.4 us, fused 206.8 us (+10.4%)
Traceback (most recent call last):
  File "/mnt/StorageMedia/dev/stratarustus-seamless/bench/serve/ids_ab.py", line 87, in <module>
    main()
  File "/mnt/StorageMedia/dev/stratarustus-seamless/bench/serve/ids_ab.py", line 71, in main
    R[tag] = run(exe, a.trunk, a.ple, a.ctx, a.keys if tag == "new" else "", f"{a.out}/{tag}.log")
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/mnt/StorageMedia/dev/stratarustus-seamless/bench/serve/ids_ab.py", line 54, in run
    r[f"{mode}/{name}"] = gen(ids, n, k)
                          ^^^^^^^^^^^^^^
  File "/mnt/StorageMedia/dev/stratarustus-seamless/bench/serve/ids_ab.py", line 41, in gen
    raise RuntimeError(line.strip())
RuntimeError: ERR forward: verify windows need the packed planar mixers (WM_Q8_PLANES=1, WM_GDN_PACK / WM_ATTN_PACK on)
```
