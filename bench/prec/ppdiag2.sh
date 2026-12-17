#!/bin/bash
# PP-3d2: matched path comparison for the x2f KL gap. One binary (prec2), WM_PREFILL_CHUNK=1024 for every arm.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env; export MD TK GPU_LOCK
FX=/mnt/StorageMedia/agent/stratarustus-ctx
export BIN=target/prec2/release/strata-wm C=WM_PREFILL_CHUNK=1024
export CFG_d1x2f="$C WM_ACT=x2f" CFG_d2rows="$C WM_ACT=x2f WM_PREFILL_GR=rows" CFG_d3nofuse="$C WM_ACT=x2f WM_GR_FUSE=0" \
  CFG_d4rowsnf="$C WM_ACT=x2f WM_PREFILL_GR=rows WM_GR_FUSE=0" CFG_d5x2filt="$C WM_ACT=x2 WM_X2_ONLY=attn,gdn,shexp,gr,ple,head" \
  CFG_d6x2fwin="WM_ACT=x2f WM_PREFILL=window" CFG_d6x2win="WM_ACT=x2 WM_PREFILL=window" CFG_d7act32="$C WM_ACT=f32"
CONFIGS="d1x2f d2rows d3nofuse d4rowsnf d5x2filt d6x2fwin d6x2win d7act32" bench/qual/kl_ctx.sh /mnt/StorageMedia/agent/pp-kl bench/runs/pp3/kl-diag2.txt 256 $FX/src-2k.tokens $FX/src-8k.tokens
echo done > bench/runs/pp3/DIAG2_DONE
