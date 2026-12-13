#!/bin/bash
# OpenAI-compatible API on our engine: upstream terminal/serve/server.py (tokenizer, Qwen4 chat template, thinking,
# tool calls, streaming) driving `strata-wm --serve` over the Strata line protocol (crates/strata-wm/src/serve.rs).
#
#   tools/serve.sh start [--mock]   start the server (and, without --mock, the engine under the GPU lock); waits for /health
#   tools/serve.sh stop             stop it (the server sends QUIT to the engine; the GPU lock is released)
#   tools/serve.sh status           pid, /health, /v1/models
#   tools/serve.sh run CMD ...      start, run CMD (SERVE_URL set), stop - the GPU is held only for CMD
#
# Host specifics live OUTSIDE Git, in $STRATA_WM_SERVE_DIR/serve.env (sourced; see config/serve/serve.env.template):
#   EXE MODEL_DIR TOKENIZER PY UPSTREAM_TERMINAL GPU_LOCK PORT HOST EMBED_MODEL
# The run config is rendered from config/serve/strata-wm-q6.json.template into $STRATA_WM_SERVE_DIR/strata-wm-q6.json.
# The server runs with HOME / XDG_CONFIG_HOME inside $STRATA_WM_SERVE_DIR, so it writes no state anywhere else
# (no shared profiles, no leftover-engine sweep: STRATA_KEEP_LEFTOVERS=1, no page-cache drop: STRATA_OOMD_ROOM=0).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
D=${STRATA_WM_SERVE_DIR:?set STRATA_WM_SERVE_DIR to the (non-Git) serve directory holding serve.env}
[ -f "$D/serve.env" ] || { echo "missing $D/serve.env (copy config/serve/serve.env.template)" >&2; exit 2; }
EXE=${STRATA_WM_EXE:-$REPO/target/release/strata-wm}   # RC2: STRATA_WM_EXE selects another binary
UPSTREAM_TERMINAL=$REPO/upstream/strata/terminal
PORT=8097
HOST=127.0.0.1
MAX_CONTEXT=262144   # Q6F: the production candidate's ceiling (KV promotion sizes to occupancy, C10)
EMBED_PORT=8098      # the in-process embedding service (EM6); never the production 8095
READY_S=900
# shellcheck disable=SC1091
. "$D/serve.env"
: "${MODEL_DIR:?}" "${TOKENIZER:?}" "${PY:?}" "${GPU_LOCK:?}"
[ "$HOST" = 127.0.0.1 ] || { echo "the unauthenticated staging API requires HOST=127.0.0.1" >&2; exit 2; }
PIDF=$D/server.pid
URL=http://$HOST:$PORT
mkdir -p "$D/logs" "$D/home/.config"

render() {
    "$PY" - "$REPO/config/serve/strata-wm-q6.json.template" "$D" "$EXE" "$MODEL_DIR" "$TOKENIZER" "$PORT" "$MAX_CONTEXT" "$EMBED_PORT" "${EMBED_MODEL:-}" <<'PY'
import json
from pathlib import Path
import sys

template, workdir, engine, model, tokenizer, port, max_context, embed_port, embed_model = sys.argv[1:]
config = json.loads(Path(template).read_text())
config.update(exe=engine, cwd=workdir, tokenizer=tokenizer,
              log=str(Path(workdir) / "logs/engine.log"), port=int(port))
config["args"] = [arg.replace("@MODEL_DIR@", model).replace("@MAX_CONTEXT@", max_context).replace("@EMBED_PORT@", embed_port)
                  for arg in config["args"]]
if embed_model:   # the embedding model (EM6); without it the engine logs "[embed] not started" and serves no embeddings
    config["args"][0:0] = ["--embed-model", embed_model]
Path(workdir, "strata-wm-q6.json").write_text(json.dumps(config, indent=2) + "\n")
PY
}

alive() {
    [ -f "$PIDF" ] || return 1
    local pid stat
    pid=$(cat "$PIDF")
    [[ "$pid" =~ ^[1-9][0-9]*$ ]] || return 1
    stat=$(ps -o stat= -p "$pid") || return 1
    [[ "$stat" != Z* ]]
}

start() {
    local mock=0
    [ "${1:-}" = "--mock" ] && mock=1
    if alive; then echo "already running (pid $(cat "$PIDF"))" >&2; exit 1; fi
    rm -f "$PIDF"
    if ss -ltn "sport = :$PORT" | grep -q LISTEN; then echo "port $PORT is taken" >&2; exit 1; fi
    render
    local slog=$D/logs/server.log
    echo "[serve.sh] $(date '+%F %T') start mock=$mock" >> "$slog"
    local env=(env HOME="$D/home" XDG_CONFIG_HOME="$D/home/.config" STRATA_KEEP_LEFTOVERS=1 STRATA_OOMD_ROOM=0
               PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1)
    local cmd=("$PY" serve/server.py --host "$HOST" --port "$PORT" --no-api-key)
    local lock=()
    if [ $mock = 1 ]; then
        cmd+=(--engine mock --tokenizer "$TOKENIZER")
    else
        [ -x "$EXE" ] || { echo "no engine at $EXE (cargo build --release -p strata-wm)" >&2; exit 2; }
        cmd+=(--engine strata --config "$D/strata-wm-q6.json")
        lock=(flock --nonblock --no-fork "$GPU_LOCK")
    fi
    (cd "$UPSTREAM_TERMINAL" && exec setsid --wait "${env[@]}" "${lock[@]}" bash -c '
        set -e
        mock=$1
        shift
        echo "$$" > "$0"
        if [[ "$mock" == 0 ]]; then
            apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
            ctl=$(llama-ctl status)
            if [[ -n "$apps" ]] || ! grep -Eq "^selected:[[:space:]]+off\b" <<< "$ctl"; then
                echo "GPU busy or production on" >&2
                exit 1
            fi
        fi
        exec "$@"
    ' "$PIDF" "$mock" "${cmd[@]}" >> "$slog" 2>&1 < /dev/null) &
    local launch=$!
    local t0=$SECONDS
    while [ $((SECONDS - t0)) -lt "$READY_S" ]; do
        if alive && curl -sf -m 2 "$URL/health" | grep -Eq '"loaded":[[:space:]]*true'; then
            echo "[serve.sh] ready: $URL (pid $(cat "$PIDF"), $((SECONDS - t0)) s)"; return 0
        fi
        if ! kill -0 "$launch" 2>/dev/null; then echo "server exited; see $slog" >&2; tail -20 "$slog" >&2; rm -f "$PIDF"; exit 1; fi
        sleep 1
    done
    echo "not ready after $READY_S s; see $slog" >&2
    stop
    exit 1
}

stop() {
    if ! alive; then rm -f "$PIDF"; echo "[serve.sh] not running"; return 0; fi
    local pid; pid=$(cat "$PIDF")
    kill -TERM "$pid"
    for _ in $(seq 1 60); do alive || break; sleep 1; done
    if alive; then echo "[serve.sh] still up after 60 s: SIGKILL" >&2; kill -KILL "$pid"; fi
    rm -f "$PIDF"
    echo "[serve.sh] stopped"
}

case "${1:-}" in
    start) shift; start "$@" ;;
    stop) stop ;;
    status)
        if alive; then echo "pid $(cat "$PIDF")"; else echo "not running"; fi
        curl -s -m 3 "$URL/health" || true; echo
        curl -s -m 3 "$URL/v1/models" || true; echo ;;
    run)
        shift
        mock=()
        [ "${1:-}" = "--mock" ] && { mock=(--mock); shift; }
        start "${mock[@]}"
        trap stop EXIT
        rc=0
        SERVE_URL=$URL "$@" || rc=$?
        exit $rc ;;
    render) render; echo "$D/strata-wm-q6.json" ;;
    *) sed -n '2,13p' "$0"; exit 2 ;;
esac
