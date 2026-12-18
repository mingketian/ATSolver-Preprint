#!/usr/bin/env bash
# Guest-side report for `lima/lima_formal.sh status`.
set -uo pipefail

code_root=/opt/atsolver
uid=$(id -u)
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$uid}"
mem_total_bytes=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) * 1024 ))
launcher="$code_root/.native-deps/install/autopcg/bin/autopcg-native-resource-launcher"

printf 'guest kernel   : %s %s\n' "$(uname -r)" "$(uname -m)"
printf 'source commit  : %s\n' "$(cat "$code_root/LIMA_SOURCE_COMMIT" 2>/dev/null || echo not-bootstrapped)"
printf 'guest MemTotal : %s bytes (the full study needs more than 8589934592)\n' "$mem_total_bytes"
if [[ -x "$launcher" ]]; then
  printf 'launcher       : %s\n' "$launcher"
else
  printf 'launcher       : missing (run lima/lima_formal.sh bootstrap)\n'
fi
printf 'user manager   : %s\n' "$(systemctl --user is-system-running 2>/dev/null || echo unavailable)"
printf 'controllers    : %s\n' \
  "$(cat "/sys/fs/cgroup/user.slice/user-${uid}.slice/user@${uid}.service/cgroup.controllers" 2>/dev/null || echo unavailable)"
if mountpoint -q /results; then
  printf 'results mount  : /results\n'
else
  printf 'results mount  : missing\n'
fi
