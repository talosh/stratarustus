#!/bin/bash
# Deploy this checkout into the P5000 production install (q6-rc2, profile rc2-144k): engine, Python server files, Rust server.
#   CONFIG=<rc2-144k run config> tools/seamless/deploy_sc144.sh install   back up what runs now (.$BAK copies), install; RUST=0: without the Rust server
#   tools/seamless/deploy_sc144.sh rollback                               restore those copies
# Starting is separate: `sudo llama-ctl use rc2-144k`, after install and after rollback. Steps and checks: docs/prompts/p5000-unified.md.
# PACE=1 in the environment also exports STRATA_SEAMLESS_PACE=1 STRATA_SEAMLESS_PACE_MIN=0.25 in run-rc2.sh.
set -euo pipefail
P=${STRATA_PROD:-/home/agent/stratarustus-q6-rc2}
R=$(cd "$(dirname "$0")/../.." && pwd)
BAK=${BAK:-bak-before-unified}
ENGINE=${ENGINE:-$R/target/release/strata-wm}
files=(bin/strata-wm terminal/serve/seamless.py terminal/serve/seamless_memory.md terminal/serve/server.py run-rc2.sh VERSION serve/strata-rc2-144k.json)

case "${1:-}" in
install)
    CONFIG=${CONFIG:?CONFIG: the rc2-144k run config to install}
    [ "$(objdump -d "$ENGINE" | grep -cE '\sv[a-z0-9]+\s+.*%[xyz]mm')" = 0 ] || { echo "$ENGINE has AVX instructions: refused" >&2; exit 2; }
    if [ "${RUST:-1}" = 1 ]; then       # the Rust server must take this config: known before any file changes
        api=${STRATA_API_BUILD:-$R/crates/strata-api/target/release/strata-api}
        (cd "$P/terminal" && "$api" --check-config "$(readlink -f "$CONFIG")" > /dev/null) || { echo "the Rust server refuses $CONFIG: nothing installed (RUST=0 installs without it)" >&2; exit 2; }
    fi
    # SC144-14: the strata_base protocol for the Python server. Its last hunk is for /v1/feed: left out where the server has no such route
    # (this install). Tried before any file changes: a patch that does not apply would leave the install half done.
    base=$(mktemp); trap 'rm -f "$base"' EXIT
    cp "$R/tools/seamless/server/server-seamless-base.patch" "$base"
    grep -q 'feed: text only' "$P/terminal/serve/server.py" || awk '/^@@/{h++} {l[NR]=$0; n[NR]=h} END{for(i=1;i<=NR;i++) if(n[i]<h) print l[i]}' "$R/tools/seamless/server/server-seamless-base.patch" > "$base"
    if ! grep -q "strata_base_lost" "$P/terminal/serve/server.py"; then
        (cd "$P/terminal" && patch -p1 --dry-run < "$base" > /dev/null) || { echo "server-seamless-base.patch does not apply to $P/terminal/serve/server.py: nothing installed" >&2; exit 2; }
    fi
    for f in "${files[@]}"; do [ -e "$P/$f.$BAK" ] || [ ! -e "$P/$f" ] || cp -p "$P/$f" "$P/$f.$BAK"; done
    install -m 755 "$ENGINE" "$P/bin/strata-wm"
    install -m 644 "$R/tools/seamless/server/seamless.py" "$P/terminal/serve/seamless.py"
    # the memory prompt is read from beside seamless.py (T052: it must be installed with it)
    install -m 644 "$R/tools/seamless/server/seamless_memory.md" "$P/terminal/serve/seamless_memory.md"
    if ! grep -q "sampling_thinking" "$P/terminal/serve/server.py"; then
        (cd "$P/terminal" && patch -p2 --no-backup-if-mismatch < "$R/patches/upstream/0003-serve-sampling-thinking.patch")
    fi
    # SC144-14: 409 for an unknown base, the hook in the chat handler, /health seamless_base
    if ! grep -q "strata_base_lost" "$P/terminal/serve/server.py"; then
        (cd "$P/terminal" && patch -p1 --no-backup-if-mismatch < "$base")
    fi
    [ "$(readlink -f "$CONFIG")" = "$(readlink -f "$P/serve/strata-rc2-144k.json")" ] || install -m 644 "$CONFIG" "$P/serve/strata-rc2-144k.json"
    sed -i 's/(96k | 112k | 128k; default 96k)/(96k | 112k | 128k | 144k; default 96k)/; s/(choices: 96k 112k 128k)/(choices: 96k 112k 128k 144k)/' "$P/run-rc2.sh"
    if [ "${PACE:-0}" = 1 ] && ! grep -q STRATA_SEAMLESS_PACE "$P/run-rc2.sh"; then
        sed -i 's/^export STRATA_SEAMLESS_PREWARM=1$/export STRATA_SEAMLESS_PREWARM=1 STRATA_SEAMLESS_PACE=1 STRATA_SEAMLESS_PACE_MIN=0.25/' "$P/run-rc2.sh"
    fi
    if [ "${RUST:-1}" = 1 ]; then
        STRATA_PROD=$P "$R/tools/serve/cutover.sh" install
        STRATA_PROD=$P "$R/tools/serve/cutover.sh" enable
    fi
    echo "q6-rc2 + seamless-144k $(git -C "$R" rev-parse --short HEAD); engine sha256 $(sha256sum "$P/bin/strata-wm" | cut -d' ' -f1); seamless.py $(sha256sum "$P/terminal/serve/seamless.py" | cut -c1-16); upstream patch 0003 (sampling_thinking); profile rc2-144k (serve/strata-rc2-144k.json). Rollback: tools/seamless/deploy_sc144.sh rollback, then llama-ctl use rc2-144k." > "$P/VERSION"
    sha256sum "$P/bin/strata-wm" "$P/terminal/serve/seamless.py" "$P/terminal/serve/seamless_memory.md" "$P/terminal/serve/server.py" "$P/serve/strata-rc2-144k.json"
    ;;
rollback)
    STRATA_PROD=$P "$R/tools/serve/cutover.sh" uninstall
    for f in "${files[@]}"; do [ -e "$P/$f.$BAK" ] && cp -p "$P/$f.$BAK" "$P/$f"; done
    echo "restored; now: llama-ctl use rc2-144k"
    ;;
*) echo "usage: $0 install|rollback" >&2; exit 2 ;;
esac
