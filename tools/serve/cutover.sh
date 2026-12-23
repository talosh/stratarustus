#!/bin/bash
# The Rust server in place of serve/server.py in an installation, reversibly: cutover.sh <install|enable|disable|uninstall|status> [--dry-run]
#
#   install    copies the release strata-api to <install>/bin and adds ONE switch to the launcher, right before its last line (the `exec ... serve/server.py`):
#              when <install>/use-rust exists, the same line runs with strata-api, on the same config file, port, lock and environment.
#              The unit, llama-ctl and the profiles do not change. A copy of the launcher is kept (<launcher>.python).
#   enable     touch <install>/use-rust    disable    rm it (both: for the next start of the unit)
#   uninstall  the launcher as it was, without strata-api
#   status     what is installed and which server the next start would run
#
#   STRATA_PROD      the installation: /nvme/stratarustus-prod (RTX, bin/run.sh), /home/agent/stratarustus-q6-rc2 (P5000, run-rc2.sh)
#   STRATA_API_BUILD the binary to install (default: this checkout's release build)
#
# This changes the service's start-up: run it only with the owner's say-so (AGENTS.md rule 5). It never stops or starts anything itself.
set -euo pipefail
P=${STRATA_PROD:-/nvme/stratarustus-prod}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BIN=${STRATA_API_BUILD:-$REPO/crates/strata-api/target/release/strata-api}
MARK="# strata-api switch (tools/serve/cutover.sh)"
DRY=0; [ "${2:-}" = "--dry-run" ] && DRY=1
do_() { if [ "$DRY" = 1 ]; then echo "  would: $*"; else "$@"; fi; }
L=""; for f in "$P/bin/run.sh" "$P/run-rc2.sh"; do [ -f "$f" ] && L=$f && break; done
[ -n "$L" ] || { echo "no launcher (bin/run.sh or run-rc2.sh) in $P" >&2; exit 2; }
installed() { [ -x "$P/bin/strata-api" ] && grep -qF "$MARK" "$L"; }

# prints the launcher with the switch
switched() {
    python3 - "$L" "$P" "$MARK" <<'PY'
import re, sys
path, prod, mark = sys.argv[1:]
text = open(path).read()
# the last command, with its continued lines: [exec] [flock ...] <python> serve/server.py --engine strata <options>
m = re.search(r'(?m)^exec (?P<lock>(?:.*\\\n)*.*?)(?P<python>\S+) serve/server\.py --engine strata (?P<options>.*)\n\s*\Z', text)
if not m:
    sys.exit(f"{path} does not end in 'exec ... serve/server.py --engine strata ...': not changed")
new = (f'{mark}\nif [ -e "{prod}/use-rust" ] && [ -x "{prod}/bin/strata-api" ]; then\n'
       f'    export STRATA_API_PYTHON={m["python"]}      # reads the picture formats the server itself does not\n'
       f'    exec {m["lock"]}"{prod}/bin/strata-api" {m["options"]}\nfi\n')
sys.stdout.write(text[:m.start()] + new + text[m.start():])
PY
}

case "${1:-}" in
install)
    [ -x "$BIN" ] || { echo "no release build at $BIN (in crates/strata-api: RUSTFLAGS=\"-C target-cpu=westmere\" cargo build --release)" >&2; exit 2; }
    if [ "$(objdump -d "$BIN" | grep -cE '\sv[a-z0-9]+\s+.*%[xyz]mm')" != 0 ]; then
        echo "the binary has AVX instructions: refused (AGENTS.md rule 9)" >&2; exit 2
    fi
    if grep -qF "$MARK" "$L"; then
        echo "$L already has the switch"
    else
        new=$(mktemp); trap 'rm -f "$new"' EXIT
        switched > "$new"
        bash -n "$new"
        if [ "$DRY" = 1 ]; then
            diff "$L" "$new" || true
        else
            cp -p "$L" "$L.python"
            cat "$new" > "$L"                         # keeps the file's owner and mode
        fi
    fi
    # by rename: a running server keeps its own file
    do_ install -m 0755 "$BIN" "$P/bin/strata-api.new"
    do_ mv "$P/bin/strata-api.new" "$P/bin/strata-api"
    echo "installed $(sha256sum "$BIN" | cut -c1-16). Next: cutover.sh enable, then restart the unit with llama-ctl"
    ;;
enable)
    installed || { echo "not installed: cutover.sh install first" >&2; exit 2; }
    do_ touch "$P/use-rust"
    echo "enabled: the next start of the unit runs the Rust server"
    ;;
disable)
    do_ rm -f "$P/use-rust"
    echo "disabled: the next start of the unit runs the Python server"
    ;;
uninstall)
    do_ rm -f "$P/use-rust"
    if [ -e "$L.python" ]; then do_ cp -p "$L.python" "$L"; do_ rm -f "$L.python"; fi
    do_ rm -f "$P/bin/strata-api"
    echo "uninstalled: $L is the Python-only original"
    ;;
status)
    echo "launcher:    $L ($(grep -qF "$MARK" "$L" && echo "has the switch" || echo "no switch"))"
    echo "strata-api:  $([ -x "$P/bin/strata-api" ] && sha256sum "$P/bin/strata-api" | cut -c1-16 || echo "not installed")"
    echo "next start:  $(installed && [ -e "$P/use-rust" ] && echo Rust || echo Python)"
    ;;
*)
    sed -n '2,14s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac
