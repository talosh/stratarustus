#!/usr/bin/env bash
# Manage the reference upstream Strata checkout (gitignored) at upstream/strata.
#
#   tools/upstream.sh sync     clone if missing, check out the commit in UPSTREAM.lock,
#                              apply patches/upstream/*.patch (idempotent)
#   tools/upstream.sh build    build both reference engines for this box (no AVX, sm_61, CUDA 12.9):
#                                upstream/build/gguf/strata          GGUF trunk path (Unsloth UD-Q*_K_XL)
#                                upstream/build/host/strata-q4-lite  .strata pack host (Ultra/Balanced/Compact)
#   tools/upstream.sh status   pinned vs checked-out commit, patch state, newest upstream tag
#   tools/upstream.sh update [ref]
#                              fetch, show what changed in the paths we track between the pin and
#                              <ref> (default: newest tag), and test whether our patches still apply.
#                              Does NOT move the pin: edit UPSTREAM.lock and commit it yourself.
#   tools/upstream.sh diff     our local changes on top of the pin (should equal patches/upstream)
#   tools/upstream.sh venv     Python env for the reference server (upstream/.venv; offline/reference use only)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC="$ROOT/upstream/strata"
BUILD="$ROOT/upstream/build"
LOCK="$ROOT/UPSTREAM.lock"
PATCHES="$ROOT/patches/upstream"
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.9}
# upstream paths whose changes matter to this project (shown by `update`)
TRACKED=(engine/src/q4lite engine/src/quant engine/src/kernels engine/src/spec engine/CMakeLists.txt
         docs/QWEN4_35B.md docs/OLDER_GPUS.md docs/SOURCE_INSTALL.md docs/QUANTS.md docs/DETAILS.md AGENTS.md)

die() { echo "upstream.sh: $*" >&2; exit 1; }
lock() { awk -F= -v k="$1" '$1==k{print $2}' "$LOCK"; }

URL=$(lock url); COMMIT=$(lock commit); TAG=$(lock tag)
[ -n "$URL" ] && [ -n "$COMMIT" ] || die "UPSTREAM.lock needs url= and commit="

patches_applied() { # rc 0 if every patch is already applied (reverse-applies cleanly)
    local p
    for p in "$PATCHES"/*.patch; do
        [ -e "$p" ] || continue
        git -C "$SRC" apply --reverse --check "$p" 2>/dev/null || return 1
    done
}

cmd_sync() {
    [ -d "$SRC/.git" ] || git clone "$URL" "$SRC"
    local head
    head=$(git -C "$SRC" rev-parse HEAD)
    if [ "$head" != "$COMMIT" ]; then
        [ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ] \
            || die "upstream/strata has local changes and is not at the pin; inspect it (tools/upstream.sh diff) before syncing"
        git -C "$SRC" fetch --tags origin
        git -C "$SRC" checkout --quiet --detach "$COMMIT"
    fi
    if patches_applied; then
        echo "patches already applied"
    else
        local p
        for p in "$PATCHES"/*.patch; do
            [ -e "$p" ] || continue
            git -C "$SRC" apply --reverse --check "$p" 2>/dev/null && continue   # this one is in
            git -C "$SRC" apply "$p" || die "patch failed: $(basename "$p")"
            echo "applied $(basename "$p")"
        done
    fi
    echo "upstream/strata at $(git -C "$SRC" describe --tags --always) ($COMMIT)"
}

ninja_bin() { # ninja from PATH, else a private venv under upstream/ (gitignored)
    command -v ninja && return 0
    [ -x "$ROOT/upstream/.venv/bin/ninja" ] || {
        python3 -m venv "$ROOT/upstream/.venv" >&2 && "$ROOT/upstream/.venv/bin/pip" -q install ninja >&2
    }
    echo "$ROOT/upstream/.venv/bin/ninja"
}

cmd_build() {
    cmd_sync
    local ninja
    ninja=$(ninja_bin)
    export PATH="$(dirname "$ninja"):$CUDA_HOME/bin:$PATH"
    # GGUF trunk engine (strata), q4_lite geometry. ISA_FLOOR=none: the X5680 has no AVX2/FMA/F16C.
    cmake -G Ninja -S "$SRC/engine" -B "$BUILD/gguf" \
        -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
        -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON \
        -DSTRATA_PORTABLE=OFF -DSTRATA_ISA_FLOOR=none -DSTRATA_GEOMETRY=q4_lite \
        -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"
    cmake --build "$BUILD/gguf" --target strata
    # .strata pack host (strata-q4-lite): needs patch 0001 for Q4LITE_ISA_FLOOR_NONE
    cmake -G Ninja -S "$SRC/engine/src/q4lite" -B "$BUILD/host" \
        -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DQ4LITE_CUDA_ARCH=61 \
        -DQ4LITE_ISA_FLOOR_NONE=ON -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"
    cmake --build "$BUILD/host" --target strata-q4-lite
    ls -la "$BUILD/gguf/strata" "$BUILD/host/strata-q4-lite"
}

cmd_status() {
    [ -d "$SRC/.git" ] || die "not cloned: run tools/upstream.sh sync"
    echo "pinned:      $TAG $COMMIT"
    echo "checked out: $(git -C "$SRC" describe --tags --always) $(git -C "$SRC" rev-parse HEAD)"
    if patches_applied; then echo "patches:     all applied"; else echo "patches:     NOT applied (run sync)"; fi
    echo "newest tag (local refs; run update to fetch): $(git -C "$SRC" tag --sort=-v:refname | head -1)"
}

cmd_update() {
    [ -d "$SRC/.git" ] || die "not cloned: run tools/upstream.sh sync"
    git -C "$SRC" fetch --tags origin
    local ref=${1:-$(git -C "$SRC" tag --sort=-v:refname | head -1)}
    echo "== pin $TAG ($COMMIT) -> $ref ($(git -C "$SRC" rev-parse "$ref^{commit}"))"
    git -C "$SRC" log --oneline "$COMMIT..$ref" -- "${TRACKED[@]}" | head -50
    echo "== diffstat of tracked paths"
    git -C "$SRC" diff --stat "$COMMIT" "$ref" -- "${TRACKED[@]}" | tail -25
    echo "== do our patches apply to $ref?"
    local tmp p ok=1
    tmp=$(mktemp -d)
    git -C "$SRC" worktree add --quiet --detach "$tmp/wt" "$ref"
    for p in "$PATCHES"/*.patch; do
        [ -e "$p" ] || continue
        if git -C "$tmp/wt" apply --check "$p" 2>/dev/null; then echo "  ok    $(basename "$p")"
        else echo "  FAIL  $(basename "$p")"; ok=0; fi
    done
    git -C "$SRC" worktree remove --force "$tmp/wt"; rm -rf "$tmp"
    [ "$ok" = 1 ] && echo "To move the pin: set commit=/tag= in UPSTREAM.lock, run sync + build, rerun the accuracy tests and the baseline, commit."
}

cmd_venv() { # Python env for the reference server (upstream terminal/requirements.txt), in upstream/.venv
    [ -x "$ROOT/upstream/.venv/bin/python" ] || python3 -m venv "$ROOT/upstream/.venv"
    "$ROOT/upstream/.venv/bin/pip" -q install -r "$SRC/terminal/requirements.txt" ninja
    echo "upstream/.venv ready: $("$ROOT/upstream/.venv/bin/python" --version)"
}

cmd_diff() { git -C "$SRC" diff "$COMMIT"; }

case "${1:-}" in
    sync)   cmd_sync ;;
    build)  cmd_build ;;
    status) cmd_status ;;
    update) cmd_update "${2:-}" ;;
    diff)   cmd_diff ;;
    venv)   cmd_venv ;;
    *) sed -n '2,15p' "$0"; exit 2 ;;
esac
