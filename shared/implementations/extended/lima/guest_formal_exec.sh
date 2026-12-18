#!/usr/bin/env bash
# Guest-side entry point for formal commands inside the Lima instance.
#
# Verifies everything scripts/with_native_cgroup.sh assumes about the guest,
# then execs that unchanged wrapper so the command runs in a fresh delegated
# cgroup-v2 scope with the hash-bound resource launcher.  The host wrapper
# always starts this script with cwd /opt/atsolver.
set -euo pipefail

usage() {
  printf '%s\n' "usage: bash lima/guest_formal_exec.sh [--smoke] COMMAND [ARGS...]" >&2
  exit 2
}

smoke=0
if [[ "${1:-}" == "--smoke" ]]; then
  smoke=1
  shift
fi
[[ "$#" -ge 1 ]] || usage

fail() { printf '%s\n' "$*" >&2; exit 2; }

code_root=/opt/atsolver
[[ "$(pwd -P)" == "$code_root" ]] \
  || fail "formal commands must run from $code_root, not $(pwd -P); use lima/lima_formal.sh formal"
[[ "$(uname -s)" == "Linux" ]] || fail "formal ATSolver execution requires Linux with cgroup v2"
[[ "$(stat -fc '%T' /sys/fs/cgroup 2>/dev/null || true)" == "cgroup2fs" ]] \
  || fail "cgroup v2 is not mounted at /sys/fs/cgroup"
mountpoint -q /results || fail "/results is not a mounted host directory; create the instance with lima/lima_formal.sh create"
[[ -w /results ]] || fail "/results is not writable"
[[ -z "${ATSOLVER_NATIVE_CGROUP_PARENT:-}" ]] \
  || fail "ATSOLVER_NATIVE_CGROUP_PARENT is already set; refusing to nest or reuse a scope"

launcher="$code_root/.native-deps/install/autopcg/bin/autopcg-native-resource-launcher"
[[ -x "$launcher" ]] || fail "resource launcher is missing at $launcher; run lima/lima_formal.sh bootstrap first"
[[ -x "$code_root/.venv/bin/python" ]] || fail "$code_root/.venv/bin/python is missing; run lima/lima_formal.sh bootstrap first"

# limactl shell arrives through sshd + PAM, so the per-user systemd manager is
# normally running; export the bus variables anyway so systemd-run --user can
# reach it from a non-login context.
uid=$(id -u)
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$uid}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
state=$(systemctl --user is-system-running 2>/dev/null || true)
case "$state" in
  running|degraded) ;;
  *) fail "the per-user systemd manager is not available (state: ${state:-unknown}); check 'loginctl enable-linger' and log in again" ;;
esac
user_service="/sys/fs/cgroup/user.slice/user-${uid}.slice/user@${uid}.service"
for controller in memory pids; do
  grep -qw "$controller" "$user_service/cgroup.controllers" 2>/dev/null \
    || fail "cgroup controller '$controller' is not delegated to $user_service"
done

# scripts/with_native_cgroup.sh puts no memory cap on the scope itself; as in
# the Docker image, the guest's RAM is the ceiling.  A guest that cannot hold
# the largest action contract would OOM before the contract limit is reached.
mem_total_bytes=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) * 1024 ))
largest_contract=8589934592
if (( mem_total_bytes <= largest_contract )); then
  if (( smoke )); then
    printf 'warning: guest MemTotal %s bytes does not exceed the 8 GiB action contract; smoke plans only\n' \
      "$mem_total_bytes" >&2
  else
    fail "guest MemTotal $mem_total_bytes bytes must exceed $largest_contract for the full study; recreate the instance with more memory (ATSOLVER_LIMA_MEMORY_GIB) or pass --smoke"
  fi
fi

exec bash "$code_root/scripts/with_native_cgroup.sh" "$@"
