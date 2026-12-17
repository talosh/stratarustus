#!/bin/bash
# PP-0: fresh baseline of the production binary (p5k-s2 db3b305, sha 4186337c) on 2x P5000.
#  speed: src-8k / src-32k (MTP + greedy, 400 new, 2 interleaved reps), src-96k resident (MTP, production setting)
#  numerics: kl_ctx.sh arms prod / win / x2 / x3 / act32 (/ exact where missing) at 2K, 8K, 32K, prose-24k, json-24k
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
FX=/mnt/StorageMedia/agent/stratarustus-ctx
export BIN=target/p5k-db3b305/strata-wm
R=bench/runs/pp0
REPS=2 bench/ctx/sweep.sh $R/speed 400 mtp,greedy $FX/src-8k.tokens $FX/src-32k.tokens
bench/ctx/sweep.sh $R/speed-96k 400 mtp $FX/src-96k.tokens -- WM_KV_STORAGE=resident
KL=/mnt/StorageMedia/agent/pp-kl
CONFIGS="prod win x2 x3 act32 exact" bench/qual/kl_ctx.sh $KL $R/kl-raw.txt 256 $FX/src-2k.tokens $FX/src-8k.tokens $FX/src-32k.tokens $FX/prose-24k.tokens $FX/json-24k.tokens
echo done > $R/DONE
