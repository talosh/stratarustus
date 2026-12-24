#!/bin/bash
# Engine and server of production replaced by this worktree's builds: update.sh install|undo|rules-back <tag>
# The launcher's compaction settings at 144k are set as well ($SET). Files only, never the service: production must be off (llama-ctl use off). The replaced files are kept as *.bak-before-<tag>.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); P=${STRATA_PROD:-/home/agent/stratarustus-q6-rc2}; T=${2:?a tag}; CFG=$P/serve/strata-rc2-144k.json
E=$R/target/rtx/release/strata-wm; A=$R/crates/strata-api/target/release/strata-api; cd "$R"
FILES="bin/strata-wm bin/strata-api VERSION terminal/serve/seamless.py terminal/serve/seamless_memory.md run-rc2.sh serve/strata-rc2-144k.json"
V2=terminal/serve/seamless_memory_v2.md   # new here: nothing to keep a copy of
# compaction settings at 144k: SC144-10's marks (UR5K-7's later start did not hold), UR5K-8's memories
SET="STRATA_SEAMLESS_START=65536 STRATA_SEAMLESS_RETAIN=12288 STRATA_SEAMLESS_PROMPT_FILE=$P/$V2 STRATA_SEAMLESS_MASK=1500 STRATA_SEAMLESS_MASK_KEEP=3 STRATA_SEAMLESS_PIN=1 STRATA_SEAMLESS_CURATE_EVERY=5"
pgrep -f "^$P/bin/strata-(wm|api)" > /dev/null && { echo "production is running: llama-ctl use off first"; exit 1; }
case "$1" in
install)
    for f in "$E" "$A"; do [ "$(objdump -d "$f" | grep -cE '\sv[a-z0-9]+\s+.*%[xyz]mm' || true)" = 0 ] || { echo "AVX in $f"; exit 1; }; done
    /usr/local/cuda-12.9/bin/cuobjdump --list-elf "$E" | grep sm_75 > /dev/null || { echo "no sm_75 kernels in $E"; exit 1; }
    (cd "$P/terminal" && "$A" --check-config "$CFG" > /dev/null) || { echo "the server refuses the config"; exit 1; }
    for f in $FILES; do
        [ -e "$P/$f.bak-before-$T" ] && { echo "the tag $T is taken"; exit 1; }; done
    for f in $FILES; do cp -p "$P/$f" "$P/$f.bak-before-$T"; done
    [ "$(grep -c '^if \[ "$ctx" = 144k \]; then export STRATA_SEAMLESS_START=.*; fi$' "$P/run-rc2.sh")" = 1 ] || { echo "run-rc2.sh is not as expected"; exit 1; }
    put() { install -m "$1" "$2" "$3.new"; mv "$3.new" "$3"; }
    put 755 "$E" "$P/bin/strata-wm"; put 755 "$A" "$P/bin/strata-api"
    sed "s|^if \[ \"\$ctx\" = 144k \]; then export STRATA_SEAMLESS_START=.*|if [ \"\$ctx\" = 144k ]; then export $SET; fi|" "$P/run-rc2.sh.bak-before-$T" > "$P/run-rc2.sh.tmp"; sh -n "$P/run-rc2.sh.tmp"; put 755 "$P/run-rc2.sh.tmp" "$P/run-rc2.sh"; rm "$P/run-rc2.sh.tmp"
    # UR5K-6: the RTX 6000s' stop rule for drafts (T110) gains nothing here and changes the texts: off
    python3 - "$CFG" <<'PY'
import json, os, sys
p = sys.argv[1]; c = json.load(open(p)); c["env"]["WM_MTP_RULE"] = "0"
json.dump(c, open(p + ".new", "w"), indent=1, ensure_ascii=False); os.chmod(p + ".new", os.stat(p).st_mode & 0o777); os.replace(p + ".new", p)
PY
    put 644 tools/seamless/server/seamless_memory_v2.md "$P/$V2"
    put 644 tools/seamless/server/seamless.py "$P/terminal/serve/seamless.py"; put 644 tools/seamless/server/seamless_memory.md "$P/terminal/serve/seamless_memory.md"
    echo "q6-rc2 + seamless-144k for two RTX 5000: $(git rev-parse --short HEAD); engine sha256 $(sha256sum "$E" | cut -c1-64), server $(sha256sum "$A" | cut -c1-64). Before: *.bak-before-$T; the P5000 version: *.p5000." > "$P/VERSION"
    echo "installed $(git rev-parse --short HEAD): engine $(sha256sum "$P/bin/strata-wm" | cut -c1-16) server $(sha256sum "$P/bin/strata-api" | cut -c1-16)" ;;
rules-back)
    # UR5K-7 did not hold in production: server, launcher and seamless.py of before <tag>, the engine and its settings stay
    B="bin/strata-api run-rc2.sh terminal/serve/seamless.py terminal/serve/seamless_memory.md"
    for f in $B; do [ -e "$P/$f.bak-before-$T" ] || { echo "no $f.bak-before-$T: nothing changed"; exit 1; }; done
    for f in $B; do cp -p "$P/$f.bak-before-$T" "$P/$f.new"; mv "$P/$f.new" "$P/$f"; done
    echo "compaction rules of before $T: server $(sha256sum "$P/bin/strata-api" | cut -c1-16); engine kept $(sha256sum "$P/bin/strata-wm" | cut -c1-16)" | tee -a "$P/VERSION" ;;
undo)
    for f in $FILES; do case $f in run-rc2.sh|serve/*) continue;; esac; [ -e "$P/$f.bak-before-$T" ] || { echo "no $f.bak-before-$T: nothing changed"; exit 1; }; done
    for f in $FILES; do [ -e "$P/$f.bak-before-$T" ] || continue; cp -p "$P/$f.bak-before-$T" "$P/$f.new"; mv "$P/$f.new" "$P/$f"; done
    echo "back to before $T" ;;
esac
