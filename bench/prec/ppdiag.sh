#!/bin/bash
# PP-3d: why x2f's KL (2K 1.02e-2) is above adaptive x2's (x2c 4.5e-3): one variable per arm, src-2k + src-8k.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env; export MD TK GPU_LOCK
FX=/mnt/StorageMedia/agent/stratarustus-ctx
export BIN=target/prec/release/strata-wm
export CFG_x2filt="WM_ACT=x2 WM_X2_ONLY=attn,gdn,shexp,gr,ple,head" CFG_x2fwin="WM_ACT=x2f WM_PREFILL=window" CFG_x2fmtp="WM_ACT=x2f WM_MTP_X2=1"
CONFIGS="x2filt x2fwin x2fmtp" bench/qual/kl_ctx.sh /mnt/StorageMedia/agent/pp-kl bench/runs/pp3/kl-diag.txt 256 $FX/src-2k.tokens
