#!/usr/bin/env bash
# Copies this working tree (build/ and the untracked files included) to a new
# development machine, to the same absolute path; see docs/dev_environment.md.
#   migrate_to_host.sh user@newhost            (dry run)
#   migrate_to_host.sh user@newhost --go [DIR ...]
# Extra DIRs (other working trees) go to the same absolute paths. Nothing is
# deleted on either side.
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: $0 user@newhost [--go] [DIR ...]" >&2; exit 2; }
host=$1; shift
dry=(--dry-run)
if [ "${1:-}" = --go ]; then dry=(); shift; fi
repo=$(cd "$(dirname "$0")/../.." && pwd)
if pgrep -af 'iree-compile|ninja|sa_sim_server|vivado' | grep -v "$0"; then
  echo "error: the jobs above are running; stop them first" >&2
  exit 1
fi
for d in "$repo" "$@"; do
  d=$(realpath "$d")
  echo "== $d -> $host:$d"
  [ ${#dry[@]} -gt 0 ] || ssh "$host" "mkdir -p '$(dirname "$d")'"
  rsync -aHAX --info=stats1,progress2 "${dry[@]}" "$d" "$host:$(dirname "$d")/"
done
