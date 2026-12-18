#!/usr/bin/env bash
# Same cgroup mechanism as the existing formal wrapper, using this plan's RAM.
set -euo pipefail
[[ $# -ge 2 ]] || { echo 'usage: guest_rebuttal_scope.sh PLAN COMMAND...' >&2; exit 2; }
plan=$1
shift
[[ "$(pwd -P)" == /opt/atsolver && "$(uname -s)" == Linux ]]
[[ "$(stat -fc '%T' /sys/fs/cgroup)" == cgroup2fs ]]
mountpoint -q /results
[[ -z "${ATSOLVER_NATIVE_CGROUP_PARENT:-}" ]] || { echo 'Refusing nested scope' >&2; exit 2; }
.venv/bin/python scripts/rebuttal_delivery.py scope-check "$plan"
uid=$(id -u)
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$uid}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}
state=$(systemctl --user is-system-running 2>/dev/null || true)
case "$state" in running|degraded) ;; *) echo 'User systemd is unavailable' >&2; exit 2 ;; esac
for controller in memory pids; do
  grep -qw "$controller" "/sys/fs/cgroup/user.slice/user-${uid}.slice/user@${uid}.service/cgroup.controllers"
done
exec bash scripts/with_native_cgroup.sh "$@"
