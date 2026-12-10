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
#   EXE MODEL_DIR TOKENIZER PY UPSTREAM_TERMINAL GPU_LOCK PORT HOST
# The run config is rendered from config/serve/strata-wm-q6.json.template into $STRATA_WM_SERVE_DIR/strata-wm-q6.json.
# The server runs with HOME / XDG_CONFIG_HOME inside $STRATA_WM_SERVE_DIR, so it writes no state anywhere else
# (no shared profiles, no leftover-engine sweep: STRATA_KEEP_LEFTOVERS=1, no page-cache drop: STRATA_OOMD_ROOM=0).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
D=${STRATA_WM_SERVE_DIR:?set STRATA_WM_SERVE_DIR to the (non-Git) serve directory holding serve.env}
[ -f "$D/serve.env" ] || { echo "missing $D/serve.env (copy config/serve/serve.env.template)" >&2; exit 2; }
EXE=$REPO/target/release/strata-wm
UPSTREAM_TERMINAL=$REPO/upstream/strata/terminal
PORT=8097
HOST=127.0.0.1
READY_S=900
# shellcheck disable=SC1091
. "$D/serve.env"
: "${MODEL_DIR:?}" "${TOKENIZER:?}" "${PY:?}" "${GPU_LOCK:?}"
PIDF=$D/server.pid
URL=http://$HOST:$PORT
mkdir -p "$D/logs" "$D/home/.config"

render() {
    sed -e "s#@EXE@#$EXE#g" -e "s#@MODEL_DIR@#$MODEL_DIR#g" -e "s#@TOKENIZER@#$TOKENIZER#g" -e "s#@SERVE_DIR@#$D#g" \
        -e "s#\"port\": 8097#\"port\": $PORT#" "$REPO/config/serve/strata-wm-q6.json.template" > "$D/strata-wm-q6.json"
}

alive() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

start() {
    local mock=0
    [ "${1:-}" = "--mock" ] && mock=1
    if alive; then echo "already running (pid $(cat "$PIDF"))" >&2; exit 1; fi
    if ss -ltn "sport = :$PORT" | grep -q LISTEN; then echo "port $PORT is taken" >&2; exit 1; fi
    render
    local slog=$D/logs/server.log
    echo "[serve.sh] $(date '+%F %T') start mock=$mock" >> "$slog"
    local env=(env HOME="$D/home" XDG_CONFIG_HOME="$D/home/.config" STRATA_KEEP_LEFTOVERS=1 STRATA_OOMD_ROOM=0
               PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1)
    local cmd=("$PY" serve/server.py --host "$HOST" --port "$PORT" --no-api-key)
    if [ $mock = 1 ]; then
        cmd+=(--engine mock --tokenizer "$TOKENIZER")
        (cd "$UPSTREAM_TERMINAL" && exec setsid "${env[@]}" sh -c 'echo $$ > "$0"; exec "$@"' "$PIDF" "${cmd[@]}" >> "$slog" 2>&1 < /dev/null) &
    else
        [ -x "$EXE" ] || { echo "no engine at $EXE (cargo build --release -p strata-wm)" >&2; exit 2; }
        cmd+=(--engine strata --config "$D/strata-wm-q6.json")
        # the GPU lock is held for the server's whole life (the engine holds VRAM from start to stop)
        (cd "$UPSTREAM_TERMINAL" && exec setsid "${env[@]}" flock -w "$READY_S" "$GPU_LOCK" \
            sh -c 'echo $$ > "$0"; exec "$@"' "$PIDF" "${cmd[@]}" >> "$slog" 2>&1 < /dev/null) &
    fi
    local t0=$SECONDS
    while [ $((SECONDS - t0)) -lt "$READY_S" ]; do
        if curl -sf -m 2 "$URL/health" > /dev/null 2>&1 && [ -f "$PIDF" ]; then
            # /health answers before the engine is READY on some paths: wait for the model to be loaded too
            if curl -sf -m 5 "$URL/v1/models" | grep -q '"loaded"'; then
                echo "[serve.sh] ready: $URL (pid $(cat "$PIDF"), $((SECONDS - t0)) s)"; return 0
            fi
        fi
        if [ -f "$PIDF" ] && ! alive; then echo "server exited; see $slog" >&2; tail -20 "$slog" >&2; exit 1; fi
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
    for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    if kill -0 "$pid" 2>/dev/null; then echo "[serve.sh] still up after 60 s: SIGKILL" >&2; kill -KILL "$pid"; fi
    # the engine must not outlive its server (it would keep the VRAM)
    for _ in $(seq 1 30); do pgrep -f "^$EXE --serve" > /dev/null || break; sleep 1; done
    if pgrep -f "^$EXE --serve" > /dev/null; then echo "[serve.sh] engine still running: SIGTERM" >&2; pkill -TERM -f "^$EXE --serve" || true; fi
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
        rc=0
        SERVE_URL=$URL "$@" || rc=$?
        stop
        exit $rc ;;
    render) render; echo "$D/strata-wm-q6.json" ;;
    *) sed -n '2,13p' "$0"; exit 2 ;;
esac
