#!/bin/bash
# The Rust front end in production, reversibly: cutover.sh <install|enable|disable|uninstall|status> [--dry-run]
#
#   install    copies the release strata-api and run-rust.sh into $P/bin, and adds ONE hook to $P/bin/run.sh (a copy is kept as run.sh.python):
#              when the file $P/use-rust exists, run.sh executes run-rust.sh with the same argument. The unit, llama-ctl and the profiles do not change.
#   enable     touch $P/use-rust    (then: llama-ctl use 144k q6)
#   disable    rm $P/use-rust       (then: llama-ctl use 144k q6) = back to the Python server
#   uninstall  restores run.sh from run.sh.python and removes the two copied files
#   status     what is installed and which server the next start would run
#
# This changes the service's start-up: run it only with the owner's say-so (AGENTS.md rule 5). It never stops or starts anything itself.
set -euo pipefail
P=${STRATA_PROD:-/nvme/stratarustus-prod}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
BIN=${STRATA_API_BUILD:-$REPO/crates/strata-api/target/release/strata-api}
DRY=0
[ "${2:-}" = "--dry-run" ] && DRY=1
do_() { if [ "$DRY" = 1 ]; then echo "  would: $*"; else "$@"; fi; }
MARK="# strata-api switch (tools/serve/cutover.sh)"
case "${1:-}" in
install)
    [ -x "$BIN" ] || { echo "no release build at $BIN (cargo build --release in crates/strata-api, RUSTFLAGS=\"-C target-cpu=westmere\")" >&2; exit 2; }
    [ -f "$P/bin/run.sh" ] || { echo "no $P/bin/run.sh" >&2; exit 2; }
    if objdump -d "$BIN" | grep -qE '\b(vmov|vadd|vmul|vpxor|vpand|vpor|vzeroupper|vbroadcast|vfmadd|vperm|vpshuf|vpcmp|vpadd|vpsub|vxor)[a-z0-9]*\b'; then
        echo "the binary has AVX instructions: refused (AGENTS.md rule 9)" >&2; exit 2
    fi
    do_ install -m 0755 "$BIN" "$P/bin/strata-api"
    do_ install -m 0755 "$HERE/run-rust.sh" "$P/bin/run-rust.sh"
    if grep -qF "$MARK" "$P/bin/run.sh"; then
        echo "run.sh already has the switch"
    else
        [ -e "$P/bin/run.sh.python" ] || do_ cp -p "$P/bin/run.sh" "$P/bin/run.sh.python"
        if [ "$DRY" = 1 ]; then
            echo "  would: add the hook after 'set -euo pipefail' in $P/bin/run.sh"
        else
            python3 - "$P/bin/run.sh" "$MARK" <<'PY'
import sys
path, mark = sys.argv[1], sys.argv[2]
text = open(path).read()
anchor = "set -euo pipefail\n"
hook = (f"{mark}\n"
        "if [ -e \"${STRATA_PROD:-/nvme/stratarustus-prod}/use-rust\" ] && [ -x \"${STRATA_PROD:-/nvme/stratarustus-prod}/bin/run-rust.sh\" ] \\\n"
        "        && [ -x \"${STRATA_PROD:-/nvme/stratarustus-prod}/bin/strata-api\" ]; then\n"
        "    exec \"${STRATA_PROD:-/nvme/stratarustus-prod}/bin/run-rust.sh\" \"$@\"\n"
        "fi\n")
assert anchor in text, "run.sh has no 'set -euo pipefail' line"
open(path, "w").write(text.replace(anchor, anchor + hook, 1))
PY
        fi
    fi
    echo "installed. Next: cutover.sh enable; llama-ctl use 144k q6"
    ;;
enable)
    [ -x "$P/bin/strata-api" ] && grep -qF "$MARK" "$P/bin/run.sh" || { echo "not installed: run cutover.sh install first" >&2; exit 2; }
    do_ touch "$P/use-rust"
    echo "enabled: the next start of the unit runs the Rust server (llama-ctl use 144k q6)"
    ;;
disable)
    do_ rm -f "$P/use-rust"
    echo "disabled: the next start of the unit runs the Python server (llama-ctl use 144k q6)"
    ;;
uninstall)
    do_ rm -f "$P/use-rust"
    if [ -e "$P/bin/run.sh.python" ]; then do_ cp -p "$P/bin/run.sh.python" "$P/bin/run.sh"; fi
    do_ rm -f "$P/bin/run-rust.sh" "$P/bin/strata-api"
    echo "uninstalled (run.sh is the Python-only original)"
    ;;
status)
    printf 'strata-api:    %s\n' "$([ -x "$P/bin/strata-api" ] && echo installed || echo "not installed")"
    printf 'run-rust.sh:   %s\n' "$([ -x "$P/bin/run-rust.sh" ] && echo installed || echo "not installed")"
    printf 'run.sh switch: %s\n' "$(grep -qF "$MARK" "$P/bin/run.sh" && echo present || echo absent)"
    printf 'next start:    %s\n' "$([ -e "$P/use-rust" ] && echo "Rust (use-rust exists)" || echo "Python")"
    ;;
*)
    sed -n 2,12p "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
