#!/bin/bash
# Engine and server of production replaced by this worktree's builds, settings unchanged: update.sh install|undo <tag>
# Files only, never the service: production must be off (llama-ctl use off). The replaced files are kept as *.bak-before-<tag>.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); P=${STRATA_PROD:-/home/agent/stratarustus-q6-rc2}; T=${2:?a tag}; CFG=$P/serve/strata-rc2-144k.json
E=$R/target/rtx/release/strata-wm; A=$R/crates/strata-api/target/release/strata-api; cd "$R"
pgrep -f "^$P/bin/strata-(wm|api)" > /dev/null && { echo "production is running: llama-ctl use off first"; exit 1; }
case "$1" in
install)
    for f in "$E" "$A"; do [ "$(objdump -d "$f" | grep -cE '\sv[a-z0-9]+\s+.*%[xyz]mm' || true)" = 0 ] || { echo "AVX in $f"; exit 1; }; done
    /usr/local/cuda-12.9/bin/cuobjdump --list-elf "$E" | grep sm_75 > /dev/null || { echo "no sm_75 kernels in $E"; exit 1; }
    (cd "$P/terminal" && "$A" --check-config "$CFG" > /dev/null) || { echo "the server refuses the config"; exit 1; }
    for f in bin/strata-wm bin/strata-api VERSION terminal/serve/seamless.py terminal/serve/seamless_memory.md; do
        [ -e "$P/$f.bak-before-$T" ] && { echo "the tag $T is taken"; exit 1; }; done
    for f in bin/strata-wm bin/strata-api VERSION terminal/serve/seamless.py terminal/serve/seamless_memory.md; do cp -p "$P/$f" "$P/$f.bak-before-$T"; done
    put() { install -m "$1" "$2" "$3.new"; mv "$3.new" "$3"; }
    put 755 "$E" "$P/bin/strata-wm"; put 755 "$A" "$P/bin/strata-api"
    put 644 tools/seamless/server/seamless.py "$P/terminal/serve/seamless.py"; put 644 tools/seamless/server/seamless_memory.md "$P/terminal/serve/seamless_memory.md"
    echo "q6-rc2 + seamless-144k for two RTX 5000: $(git rev-parse --short HEAD); engine sha256 $(sha256sum "$E" | cut -c1-64), server $(sha256sum "$A" | cut -c1-64). Before: *.bak-before-$T; the P5000 version: *.p5000." > "$P/VERSION"
    echo "installed $(git rev-parse --short HEAD): engine $(sha256sum "$P/bin/strata-wm" | cut -c1-16) server $(sha256sum "$P/bin/strata-api" | cut -c1-16)" ;;
undo)
    for f in bin/strata-wm bin/strata-api VERSION terminal/serve/seamless.py terminal/serve/seamless_memory.md; do [ -e "$P/$f.bak-before-$T" ] || { echo "no $f.bak-before-$T: nothing changed"; exit 1; }; done
    for f in bin/strata-wm bin/strata-api VERSION terminal/serve/seamless.py terminal/serve/seamless_memory.md; do cp -p "$P/$f.bak-before-$T" "$P/$f.new"; mv "$P/$f.new" "$P/$f"; done
    echo "back to before $T" ;;
esac
