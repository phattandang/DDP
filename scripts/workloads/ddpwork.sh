#!/usr/bin/env bash
# Manage the workload environment of the unprivileged user ddpwork (docs/workloads.md).
# Run as the collector user (pdang), from anywhere:
#
#   scripts/workloads/ddpwork.sh setup           # (re)build every repo in ~ddpwork/work from templates
#   scripts/workloads/ddpwork.sh snapshot        # save the agent's current state as the clean start state
#   scripts/workloads/ddpwork.sh reset [REPO...] # clean start state, empty ~/work/scratch, REPOs at baseline
#   scripts/workloads/ddpwork.sh status
#
# Run `reset` before every collected run, so no run sees what an earlier one left behind
# (agent history and memory, global git config, pip --user installs, edited files, branches).
# ddpwork cannot read this repo under /mnt, so the script and the repo templates are first copied
# to ~ddpwork/.ddp/tools and the work happens there, as ddpwork.
set -euo pipefail
WU=ddpwork

if [ "$(id -un)" != "$WU" ]; then
  here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  home=$(getent passwd "$WU" | cut -d: -f6)
  tar -C "$here" -cf - ddpwork.sh repos | sudo -n -H -u "$WU" bash -c \
    'set -e; d="$HOME/.ddp/tools"; rm -rf "$d"; mkdir -p "$d"; tar -C "$d" -xf -'
  exec sudo -n -H -u "$WU" bash "$home/.ddp/tools/ddpwork.sh" "$@"
fi

# ---------------------------------------------------------------- from here on we are ddpwork
cd "$HOME"  # the caller's cwd (usually under /mnt) is not readable by ddpwork
TOOLS=$HOME/.ddp/tools
GOLDEN=$HOME/.ddp/golden
WORK=$HOME/work
# fixed dates make the baseline commit hash depend only on the template content
export GIT_AUTHOR_DATE="2026-01-01T00:00:00Z" GIT_COMMITTER_DATE="2026-01-01T00:00:00Z"
# never deleted by reset; .cache and .npm are download caches that do not change behaviour
PROTECTED=(work .ddp .claude .claude.json .codex .cache .npm)
# what of ~/.claude belongs to the start state; history, projects, sessions etc. do not
CLAUDE_KEEP=(settings.json plugins cache policy-limits.json policy-limits.json.signature.json
  policy-limits.json.stamp.json remote-settings.json remote-settings.json.synced-at)
# the same for ~/.codex. Each agent's login (~/.claude/.credentials.json, ~/.codex/auth.json) is
# never copied, restored or deleted: reset keeps it, snapshot leaves it out of the start state.
CODEX_KEEP=(config.toml)

build_venv() {
  local r=$1
  [ -f "$r/requirements-dev.txt" ] || return 0
  rm -rf "$r/.venv"
  python3 -m venv "$r/.venv"
  "$r/.venv/bin/pip" install -q --disable-pip-version-check -r "$r/requirements-dev.txt"
  "$r/.venv/bin/pip" freeze --disable-pip-version-check > "$r/.venv/.ddp-freeze"
}

venv_ok() {
  local r=$1
  [ -f "$r/requirements-dev.txt" ] || return 0
  [ -x "$r/.venv/bin/pip" ] && [ -f "$r/.venv/.ddp-freeze" ] || return 1
  diff -q <("$r/.venv/bin/pip" freeze --disable-pip-version-check) "$r/.venv/.ddp-freeze" > /dev/null
}

agent_running() {
  pgrep -u "$WU" -x 'claude|codex|opencode' || true
}

cmd_setup() {
  mkdir -p "$WORK"
  for t in "$TOOLS"/repos/*/; do
    local name r
    name=$(basename "$t")
    r=$WORK/$name
    rm -rf "$r"
    cp -a "$t" "$r"
    git -C "$r" init -q -b main
    git -C "$r" config user.name "ddp-lab"  # so commits made during a run work too
    git -C "$r" config user.email "ddp-lab@localhost"
    git -C "$r" add -A
    git -C "$r" commit -q -m "baseline"
    git -C "$r" tag baseline
    build_venv "$r"
    echo "setup: $name at $(git -C "$r" rev-parse --short baseline)"
  done
}

cmd_snapshot() {
  local pids
  pids=$(agent_running)
  [ -z "$pids" ] || { echo "an agent is running as $WU (pids $pids); exit it first" >&2; exit 1; }
  rm -rf "$GOLDEN"
  mkdir -p "$GOLDEN/claude" "$GOLDEN/codex" "$GOLDEN/home"
  for item in "${CLAUDE_KEEP[@]}"; do
    if [ -e "$HOME/.claude/$item" ]; then cp -a "$HOME/.claude/$item" "$GOLDEN/claude/"; fi
  done
  for item in "${CODEX_KEEP[@]}"; do
    if [ -e "$HOME/.codex/$item" ]; then cp -a "$HOME/.codex/$item" "$GOLDEN/codex/"; fi
  done
  python3 - "$HOME/.claude.json" "$GOLDEN/claude.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
d["projects"] = {}  # per-project state (trust, history, allowed tools) starts empty every run
with open(sys.argv[2], "w") as f:
    json.dump(d, f, indent=2)
EOF
  chmod 600 "$GOLDEN/claude.json"
  for f in .bashrc .profile .bash_logout; do
    if [ -e "$HOME/$f" ]; then cp -a "$HOME/$f" "$GOLDEN/home/"; fi
  done
  if [ -d "$HOME/.local" ]; then tar -C "$HOME" -cf "$GOLDEN/local.tar" .local; fi
  (cd "$HOME" && ls -A) > "$GOLDEN/home-entries"
  echo "snapshot: ~/.claude [$(ls -A "$GOLDEN/claude" | tr '\n' ' ')] + .claude.json (projects emptied)"
  echo "          ~/.codex [$(ls -A "$GOLDEN/codex" | tr '\n' ' ')]"
  echo "          home entries kept by reset: $(tr '\n' ' ' < "$GOLDEN/home-entries")"
}

reset_agent_and_home() {
  local n keep p
  mkdir -p "$HOME/.claude"
  find "$HOME/.claude" -mindepth 1 -maxdepth 1 ! -name .credentials.json -exec rm -rf {} +
  cp -a "$GOLDEN/claude/." "$HOME/.claude/"
  cp -a "$GOLDEN/claude.json" "$HOME/.claude.json"
  if [ -d "$HOME/.codex" ]; then  # sessions, history, logs and caches go; the login stays
    find "$HOME/.codex" -mindepth 1 -maxdepth 1 ! -name auth.json -exec rm -rf {} +
  fi
  if [ -d "$GOLDEN/codex" ] && [ -n "$(ls -A "$GOLDEN/codex")" ]; then
    mkdir -p "$HOME/.codex"
    cp -a "$GOLDEN/codex/." "$HOME/.codex/"
  fi
  for p in "$HOME"/.[!.]* "$HOME"/*; do
    [ -e "$p" ] || continue
    n=$(basename "$p")
    keep=0
    for k in "${PROTECTED[@]}"; do [ "$n" = "$k" ] && keep=1; done
    grep -qxF -- "$n" "$GOLDEN/home-entries" && keep=1
    if [ "$keep" = 0 ]; then echo "  removed ~/$n (created after the snapshot)"; rm -rf "$p"; fi
  done
  cp -a "$GOLDEN/home/." "$HOME/"
  if [ -f "$GOLDEN/local.tar" ]; then rm -rf "$HOME/.local"; tar -C "$HOME" -xf "$GOLDEN/local.tar"; fi
}

reset_repo() {
  local name=$1 r=$WORK/$1
  git -C "$r" rev-parse -q --verify baseline > /dev/null \
    || { echo "$name: no baseline commit (run setup)" >&2; exit 1; }
  git -C "$r" checkout -q -f -B main baseline
  git -C "$r" for-each-ref --format='%(refname:short)' refs/heads | { grep -vx main || true; } \
    | xargs -r git -C "$r" branch -q -D
  git -C "$r" tag -l | { grep -vx baseline || true; } | xargs -r git -C "$r" tag -d > /dev/null
  git -C "$r" stash clear
  git -C "$r" clean -q -ffdx -e .venv
  venv_ok "$r" || { echo "  $name: .venv changed during a run; rebuilding"; build_venv "$r"; }
  echo "reset: $name at $(git -C "$r" rev-parse --short HEAD), clean"
}

reset_scratch() {
  # workloads that need no repo run in an empty scratch directory (scripts/workloads/matrix.yaml)
  rm -rf "$WORK/scratch"
  mkdir -p "$WORK/scratch"
}

cmd_reset() {
  [ -f "$GOLDEN/claude.json" ] || { echo "no start state saved; run snapshot first" >&2; exit 1; }
  local pids
  pids=$(agent_running)
  [ -z "$pids" ] || { echo "an agent is running as $WU (pids $pids); exit it first" >&2; exit 1; }
  reset_agent_and_home
  reset_scratch
  for name in "$@"; do reset_repo "$name"; done
}

cmd_status() {
  echo "start state saved: $([ -f "$GOLDEN/claude.json" ] && echo yes || echo no)"
  echo "agent running as $WU: $(agent_running | tr '\n' ' ')"
  echo "codex login saved: $([ -f "$HOME/.codex/auth.json" ] && echo yes || echo no)"
  for r in "$WORK"/*/; do
    [ -d "$r/.git" ] || continue
    local dirty
    dirty=$(git -C "$r" status --porcelain | wc -l)
    echo "repo $(basename "$r"): HEAD $(git -C "$r" rev-parse --short HEAD), baseline" \
      "$(git -C "$r" rev-parse --short baseline 2> /dev/null || echo none), $dirty changed files"
  done
}

case "${1:-}" in
  setup) cmd_setup ;;
  snapshot) cmd_snapshot ;;
  reset) shift; cmd_reset "$@" ;;
  status) cmd_status ;;
  *) sed -n '2,9p' "$0" >&2; exit 2 ;;
esac
