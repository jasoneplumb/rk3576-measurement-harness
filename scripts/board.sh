#!/bin/sh
# Bench-host access to the board (issue #118). The address, the board-side
# checkout and the busy pattern come from configs/board.env; an environment
# variable of the same name overrides each one.
#
#   up             exit 0 if the board answers ping and a batch-mode ssh
#   wait [s]       block until `up` succeeds (default 300 s); exit 1 on timeout
#   busy           exit 0 if another job holds the board (prints it), 1 if idle,
#                  2 if the board could not be asked
#   sync <ref>     bundle <ref> + scp + detached checkout in $BOARD_DIR, then
#                  verify the board's HEAD is that commit with a clean tracked
#                  tree. Refused while `busy` or while the board's tracked tree
#                  is dirty; BOARD_FORCE=1 skips only the busy refusal.
#   run <cmd...>   run <cmd> in $BOARD_DIR on the board; exit status is <cmd>'s
#
# `busy` is the shared-board rule: run it before any measured session. It sends
# the pattern on ssh's stdin, so no checker's own command line matches it, and
# drops kernel threads (`[blkcg_punt_bio]` matches cg_). A session already
# running on the board makes every ssh, this script's included, a perturbation:
# none of these subcommands belongs inside a measured window.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CONF=${BOARD_CONFIG:-$ROOT/configs/board.env}
[ -f "$CONF" ] || { echo "board.sh: config $CONF missing" >&2; exit 2; }
conf() { sed -n "s/^$1=//p" "$CONF" | tail -n 1; }
BOARD=${BOARD:-$(conf BOARD)}
BOARD_DIR=${BOARD_DIR:-$(conf BOARD_DIR)}
BOARD_BUSY_PATTERN=${BOARD_BUSY_PATTERN:-$(conf BOARD_BUSY_PATTERN)}
BOARD_WAIT_INTERVAL=${BOARD_WAIT_INTERVAL:-5}
[ -n "$BOARD" ] && [ -n "$BOARD_DIR" ] && [ -n "$BOARD_BUSY_PATTERN" ] \
  || { echo "board.sh: BOARD, BOARD_DIR and BOARD_BUSY_PATTERN must be set (in $CONF)" >&2; exit 2; }
HOST=${BOARD#*@}

die() { echo "board.sh: $*" >&2; exit "${2:-1}"; }
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=5"
# shellcheck disable=SC2086  # SSH_OPTS is two options, split on purpose
bssh() { ssh $SSH_OPTS "$BOARD" "$@"; }

up() {
  case $(uname -s) in
    Darwin) ping -c 1 -t 2 "$HOST" > /dev/null 2>&1 ;;
    *) ping -c 1 -W 2 "$HOST" > /dev/null 2>&1 ;;
  esac || return 1
  bssh true > /dev/null 2>&1
}

wait_up() {    # $1: timeout in seconds
  case $1 in ''|*[!0-9]*) die "wait: timeout must be whole seconds, got '$1'" 2 ;; esac
  start=$(date +%s)
  while :; do
    if up; then echo "$BOARD up after $(( $(date +%s) - start )) s"; return 0; fi
    [ $(( $(date +%s) - start )) -ge "$1" ] && die "$BOARD not up after $1 s"
    sleep "$BOARD_WAIT_INTERVAL"
  done
}

busy() {
  # shellcheck disable=SC2016  # expanded on the board
  printf '%s\n' "$BOARD_BUSY_PATTERN" | bssh 'IFS= read -r p
m=$(pgrep -af -- "$p" | grep -Ev "^[0-9]+ \[[^]]*\]$")
[ -n "$m" ] || exit 1
printf "%s\n" "$m"'
  rc=$?
  case $rc in
    0) echo "$BOARD busy (pattern: $BOARD_BUSY_PATTERN)" >&2; return 0 ;;
    1) return 1 ;;
    *) echo "board.sh: busy check on $BOARD failed (ssh exit $rc)" >&2; return 2 ;;
  esac
}

sync_ref() {   # $1: any local commit-ish
  sha=$(git rev-parse --verify --quiet "$1^{commit}") || die "sync: '$1' is not a commit here" 2
  if [ "${BOARD_FORCE:-0}" != 1 ]; then
    busy; rc=$?
    [ $rc = 0 ] && die "sync refused: the board is busy (BOARD_FORCE=1 to override)"
    [ $rc = 1 ] || exit 2
  fi
  tmpref=refs/board-sync/$$
  bundle=$(mktemp "${TMPDIR:-/tmp}/board-sync.XXXXXX") || die "sync: mktemp failed" 2
  trap 'git update-ref -d "$tmpref" 2>/dev/null; rm -f "$bundle"' EXIT
  trap 'exit 130' INT TERM
  git update-ref "$tmpref" "$sha" || die "sync: could not create $tmpref" 2
  git bundle create -q "$bundle" "$tmpref" || die "sync: git bundle failed" 2
  remote=/tmp/rk3576-board-sync-$sha.bundle
  # shellcheck disable=SC2086
  scp -q $SSH_OPTS "$bundle" "$BOARD:$remote" || die "sync: scp to $BOARD failed"
  bssh "cd $BOARD_DIR || exit 3
if [ -n \"\$(git status --porcelain --untracked-files=no)\" ]; then
  echo 'board tracked tree is dirty:' >&2; git status --short --untracked-files=no >&2; rm -f $remote; exit 4
fi
git fetch -q $remote $tmpref && git checkout -q --detach $sha; rc=\$?
rm -f $remote; exit \$rc" || die "sync: board-side fetch/checkout in $BOARD_DIR failed"
  # Verified by a separate read, not by the checkout's exit status.
  got=$(bssh "cd $BOARD_DIR && git rev-parse HEAD && git status --porcelain --untracked-files=no") \
    || die "sync: could not read the board's HEAD"
  [ "$got" = "$sha" ] || die "sync: board reports '$got', expected $sha with a clean tracked tree"
  echo "$BOARD:$BOARD_DIR at $sha (tracked tree clean)"
}

[ $# -ge 1 ] || set -- help
cmd=$1; shift
case $cmd in
  up) [ $# = 0 ] || die "usage: board.sh up" 2
      if up; then echo "$BOARD up"; else die "$BOARD not up"; fi ;;
  wait) [ $# -le 1 ] || die "usage: board.sh wait [timeout_s]" 2
        wait_up "${1:-300}" ;;
  busy) [ $# = 0 ] || die "usage: board.sh busy" 2
        busy ;;
  sync) [ $# = 1 ] || die "usage: board.sh sync <ref>" 2
        sync_ref "$1" ;;
  run) [ $# -ge 1 ] || die "usage: board.sh run <cmd...>" 2
       bssh "cd $BOARD_DIR && $*" ;;
  help|-h|--help) sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' ;;
  *) die "unknown subcommand '$cmd' (up, wait, busy, sync, run)" 2 ;;
esac
