# V1: pictures in `strata-wm --serve`

Qwen4-35B-A3B reads pictures through upstream's own path at the pin (`UPSTREAM.lock`, 3f72fa2):

```
image (JPEG/PNG/...) ─► serve/server.py (upstream frontend: decode, hash cache, chat template, <|image_pad|> runs)
                     ─► strata-vision (upstream terminal/tools/vision, own Qwen tower + mmproj-BF16.gguf, CUDA)
                     ─► SVE1 file  ─► GENI line ─► strata-wm --serve --vision (this repo)
```

Nothing upstream is patched. The engine part is small and lives in three places:

| Where | What |
|---|---|
| `crates/strata-wm/src/vision.rs` | the model adapter: pad id (GGUF `qwen4exp.ple.image_token_id`, else 248056), SVE1 reader, mtmd's M-RoPE layout, picture keys for prefix reuse, upstream's error messages |
| `crates/strata-wm/src/serve.rs` | `GENI <max_new> [keys img_keys=HEX,..] <file> <ids>`, `--vision`, `images=1` in INFO, prefix reuse and checkpoints that compare pictures by key |
| `crates/wm-engine` (`ImgRows`, `set_mrope`) | picture rows replace the pad embeddings while the prompt is staged (and feed the MTP drafter's next-token input); one device M-RoPE table per card |
| `crates/wm-cuda` (`MropeTable`; attn_decode.cu, qsa.cu) | the two rotary sites read `(t, h, w)` from the table, pair i → stream i % 3 (IMROPE, sections 11/11/10); null table = the cell, exactly as before |

Positions follow upstream `generate.cpp` (GENI): text at `p`, a picture at `p` takes `t = p, h = p + y, w = p + x` for row `y·nx + x`, the text after it continues at `p + max(nx, ny)`; decode cells continue from there. Only the angle reads the table: KV rows, paging and the causal limit stay cell indices. PLE needs nothing: picture cells keep the pad id, which the n-gram hash reads (as upstream).

## Run it

Files (outside Git): the projector `mmproj-BF16.gguf` from `unsloth/Qwen4-35B-A3B-GGUF` at 85a51187 (902,822,144 B, sha256 db3ccef7…a70e; upstream `qwen4_family.py`), and the reader:

```sh
cmake -S upstream/strata/terminal/tools/vision -B <dir>/build -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="61;75" -DSTRATA_PORTABLE=OFF -DSTRATA_ISA_FLOOR=none
cmake --build <dir>/build --target strata-vision
python3 upstream/strata/terminal/tools/vision/own/check_floor_isa.py <dir>/build/bin/strata-vision --floor none
```

Add a `vision` section to the run config; the server then adds `--vision` to the engine's arguments:

```json
"vision": {"exe": ".../strata-vision", "mmproj": ".../mmproj-BF16.gguf", "model": ".../trunk40-UD-Q6_K_XL.gguf",
           "gpu": true, "cuda_device": 1, "max_tokens": 1024, "elastic": true, "elastic_idle_s": 300}
```

`elastic`: the reader starts with the first picture (1.8 s) and stops after `elastic_idle_s` without one, so its ~1.2 GB leave the card for the KV. The engine has no `VRAM` command (no `vram_elastic` in INFO), so the server just starts it. `cuda_device` pins the reader to one card; `"gpu": false` runs it on the CPU (no VRAM, ~6 s per 256-token picture on the X5690s).

API (OpenAI; Anthropic image blocks work the same):

```sh
curl -s localhost:8080/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$(base64 -w0 photo.png)"'"}},
    {"type": "text", "text": "What is in this picture?"}]}], "max_tokens": 200}'
```

Pictures in `tool` messages are read too: chatus sends MCP image results that way (`stratachatus` `src/api/media.rs`), so ikuri's `vision_frame` tool gives the model the webcam frame whenever it calls it.

## Validation (`bench/runs/v1-vision-20261212`, RTX 6000 host)

- **Text unchanged, bitwise:** `bench/serve/vision_text_ab.py` (production 0da87d9 vs this build started with `--vision`): 475 protocol lines (T, LP, RESUME, DONE) identical over 5 greedy logprob prompts, a seeded sampled one and a prefix-reuse turn.
- **Acceptance:** `bench/serve/vision_test.py` against the production frontend at 147,456 context: 10/10 (quadrant colours in their places, exact OCR, two people, a live C615 frame, two pictures in one message, multi-turn with the picture re-sent: RESUME 267 of 290, a same-size picture swapped in: reuse cut at the picture and the new total read, a changed picture, text after pictures).
- **MTP:** the same 10 answers with drafts on and with `WM_VISION_MTP=0` (no drafts for picture requests): identical.
- **Against upstream:** the frontend's own GENI lines and SVE files replayed into upstream's GGUF engine (`strata --serve --vision`, built at the pin for sm_75): 7 of 10 token-identical (quadrants, OCR, every multi-turn and swap turn, text); the 3 free-form descriptions agree on content and differ in wording from a near-tie on (upstream's int8 prompt kernels are not our arithmetic).
- **Reader:** upstream's program, so its embeddings are upstream's; GPU vs CPU reader per-row cosine ≥ 0.9988. GPU: 36 ms for 256 picture tokens, 0.36 s for a 1080p frame (1,008 tokens).
- Unit tests: `cargo test -p strata-wm` (positions, upstream error messages, key-based reuse, SVE parsing).

## Limits

- One sequence at a time, as for text. A picture costs up to `max_tokens` (1,024) prompt tokens; a 1080p frame ~1,000.
- The webcam's MJPG frames have no Huffman tables; stb_image (the reader) needs them. ikuri's `/frame` inserts the standard tables (lossless); any other MJPG source must do the same or the reader sees noise.
- Picture requests need the chunked prefill (the default); `WM_ACT=x2|f32` or `WM_PREFILL=window` turn pictures off (`images=0`).
- The drafter reads the picture rows as next-token inputs; drafts stay verified, so output is exact either way (`WM_VISION_MTP=0` is the explicit greedy fallback).
- No video, no picture output. The reader is a separate process; it does not yield VRAM to the engine while it runs (elastic stop after idle does).
