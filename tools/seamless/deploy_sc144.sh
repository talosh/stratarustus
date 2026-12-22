#!/bin/bash
# Deploy the SC144 changes into the q6-rc2 production install as profile rc2-144k (owner-directed, 2026-12-20).
#   tools/seamless/deploy_sc144.sh install   back up, install engine + seamless.py + upstream patch 0003 + rc2-144k config
#   tools/seamless/deploy_sc144.sh rollback  restore every file from its .bak-before-sc144 copy
# Starting the profile is separate: `sudo llama-ctl use rc2-144k` (rollback: `sudo llama-ctl use rc2-96k`).
# PACE=1 in the environment also exports STRATA_SEAMLESS_PACE=1 STRATA_SEAMLESS_PACE_MIN=0.25 in run-rc2.sh.
set -euo pipefail
P=/home/agent/stratarustus-q6-rc2
R=$(cd "$(dirname "$0")/../.." && pwd)
BAK=bak-before-sc144
ENGINE=${ENGINE:-$R/target/release/strata-wm}
CONFIG=${CONFIG:?CONFIG: the rc2-144k run config to install}
files=(bin/strata-wm terminal/serve/seamless.py terminal/serve/seamless_memory.md terminal/serve/server.py run-rc2.sh VERSION)

case "${1:-}" in
install)
    for f in "${files[@]}"; do [ -e "$P/$f.$BAK" ] || cp -p "$P/$f" "$P/$f.$BAK"; done
    install -m 755 "$ENGINE" "$P/bin/strata-wm"
    install -m 644 "$R/tools/seamless/server/seamless.py" "$P/terminal/serve/seamless.py"
    # the memory prompt is read from beside seamless.py (T052: it must be installed with it)
    install -m 644 "$R/tools/seamless/server/seamless_memory.md" "$P/terminal/serve/seamless_memory.md"
    if ! grep -q "sampling_thinking" "$P/terminal/serve/server.py"; then
        (cd "$P/terminal" && patch -p2 --no-backup-if-mismatch < "$R/patches/upstream/0003-serve-sampling-thinking.patch")
    fi
    # SC144-14: the strata_base protocol (409 for an unknown base, the hook in the chat handler, /health seamless_base)
    if ! grep -q "strata_base_lost" "$P/terminal/serve/server.py"; then
        (cd "$P/terminal" && patch -p1 --no-backup-if-mismatch < "$R/tools/seamless/server/server-seamless-base.patch")
    fi
    install -m 644 "$CONFIG" "$P/serve/strata-rc2-144k.json"
    sed -i 's/(96k | 112k | 128k; default 96k)/(96k | 112k | 128k | 144k; default 96k)/; s/(choices: 96k 112k 128k)/(choices: 96k 112k 128k 144k)/' "$P/run-rc2.sh"
    if [ "${PACE:-0}" = 1 ] && ! grep -q STRATA_SEAMLESS_PACE "$P/run-rc2.sh"; then
        sed -i 's/^export STRATA_SEAMLESS_PREWARM=1$/export STRATA_SEAMLESS_PREWARM=1 STRATA_SEAMLESS_PACE=1 STRATA_SEAMLESS_PACE_MIN=0.25/' "$P/run-rc2.sh"
    fi
    echo "q6-rc2 + seamless-144k $(git -C "$R" rev-parse --short HEAD); engine sha256 $(sha256sum "$P/bin/strata-wm" | cut -d' ' -f1); seamless.py $(sha256sum "$P/terminal/serve/seamless.py" | cut -c1-16); upstream patch 0003 (sampling_thinking); profile rc2-144k (serve/strata-rc2-144k.json). Rollback: tools/seamless/deploy_sc144.sh rollback, then llama-ctl use rc2-96k." > "$P/VERSION"
    sha256sum "$P/bin/strata-wm" "$P/terminal/serve/seamless.py" "$P/terminal/serve/seamless_memory.md" "$P/terminal/serve/server.py" "$P/serve/strata-rc2-144k.json"
    ;;
rollback)
    for f in "${files[@]}"; do [ -e "$P/$f.$BAK" ] && cp -p "$P/$f.$BAK" "$P/$f"; done
    echo "restored; the rc2-144k config stays (inactive)"
    ;;
*) echo "usage: $0 install|rollback" >&2; exit 2 ;;
esac
