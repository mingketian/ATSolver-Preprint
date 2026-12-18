#!/usr/bin/env bash
# Host-side entry point for the ATSolver formal environment on Lima
# (https://lima-vm.io).  It replaces docker/run_local_formal.sh.
#
# Nothing here needs administrator rights: Lima lives in ~/.lima, its vz
# driver and virtiofs mounts are unprivileged, and the guest's per-user systemd
# delegates the cgroup-v2 controllers that scripts/with_native_cgroup.sh needs.
#
# Provider keys are never handled by this script.  The secure runners prompt
# for a key inside the guest with terminal echo disabled, so no key crosses the
# host boundary on a command line.  Lima's environment-propagation option for
# `limactl shell` is deliberately not used: it prefixes `env NAME=VALUE` to the
# remote command, which exposes the value in process listings on both sides.
#
# Written for the bash 3.2 that macOS ships.
set -euo pipefail

lima_version=${ATSOLVER_LIMA_VERSION:-2.2.0}
instance=${ATSOLVER_LIMA_INSTANCE:-atsolver-formal}
results_root=${ATSOLVER_LIMA_RESULTS_ROOT:-$HOME/atsolver-lima/results}
memory_gib_default=12
cpus=${ATSOLVER_LIMA_CPUS:-4}
disk_gib=${ATSOLVER_LIMA_DISK:-60}

lima_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
source_root=$(cd "$lima_dir/.." && pwd -P)
template="$lima_dir/atsolver-formal.yaml"
guest_code_root=/opt/atsolver
guest_source_root=/mnt/atsolver-src

if [[ -n "${LIMACTL:-}" ]]; then
  limactl=$LIMACTL
elif command -v limactl >/dev/null 2>&1; then
  limactl=$(command -v limactl)
else
  limactl="$HOME/.local/bin/limactl"
fi

usage() {
  cat >&2 <<'USAGE'
usage: lima/lima_formal.sh <command> [options]

  install-lima             download Lima into ~/.local (no administrator rights needed)
  create                   create and start the instance from lima/atsolver-formal.yaml
  start | stop | destroy   manage the instance
  status                   instance status plus guest checks (memory, launcher, user manager)
  bootstrap [flags]        sync the checkout into the guest, build, fetch inputs, test
                           flags: --skip-tests --skip-native --sync-matrix-cache
  sync                     only re-sync the checkout (then re-run bootstrap and prepare-study)
  shell                    interactive shell in /opt/atsolver (use tmux for long runs)
  run -- CMD...            run CMD in /opt/atsolver without a formal scope (tests, prepare-study)
  formal [--smoke] -- CMD  run CMD in /opt/atsolver inside a fresh delegated cgroup-v2 scope

environment:
  ATSOLVER_LIMA_INSTANCE      instance name (atsolver-formal)
  ATSOLVER_LIMA_RESULTS_ROOT  host directory mounted writable at /results (~/atsolver-lima/results)
  ATSOLVER_LIMA_MEMORY_GIB    guest memory in GiB (12, lowered automatically on small hosts)
  ATSOLVER_LIMA_CPUS          guest CPUs (4)
  ATSOLVER_LIMA_DISK          guest disk in GiB (60)
  LIMACTL                     limactl executable (PATH, else ~/.local/bin/limactl)
USAGE
  exit 2
}

fail() {
  printf '%s\n' "$*" >&2
  exit 2
}

require_limactl() {
  if [[ ! -x "$limactl" ]]; then
    fail "limactl is not installed; run 'lima/lima_formal.sh install-lima' (no administrator rights needed) and add ~/.local/bin to PATH"
  fi
}

require_macos_version() {
  [[ "$(uname -s)" == "Darwin" ]] || return 0
  local version major minor
  version=$(sw_vers -productVersion)
  major=${version%%.*}
  minor=${version#*.}
  minor=${minor%%.*}
  if (( major < 13 || (major == 13 && minor < 5) )); then
    fail "macOS $version is too old: Lima's unprivileged vz driver needs macOS 13.5 or later"
  fi
}

host_memory_gib() {
  case "$(uname -s)" in
    Darwin) echo $(( $(sysctl -n hw.memsize) / 1073741824 )) ;;
    Linux) echo $(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1048576 )) ;;
    *) echo 0 ;;
  esac
}

instance_status() {
  "$limactl" list --format '{{.Status}}' "$instance" 2>/dev/null || true
}

require_running() {
  require_limactl
  local status
  status=$(instance_status)
  if [[ "$status" != "Running" ]]; then
    fail "instance '$instance' is not running (status: ${status:-absent}); run 'lima/lima_formal.sh create' or 'lima/lima_formal.sh start'"
  fi
}

# guest WORKDIR [COMMAND...]: run inside the guest.  limactl shell allocates a
# terminal when stdout is one, so hidden key prompts inside the guest work.
guest() {
  local workdir=$1
  shift
  "$limactl" shell --workdir "$workdir" "$instance" "$@"
}

# The mount exposes run_ATSolver only, so the guest cannot see .git; the host
# records the commit for it.
source_commit_args() {
  local commit state
  commit=$(git -C "$source_root" rev-parse HEAD 2>/dev/null || true)
  [[ -n "$commit" ]] || return 0
  state=clean
  if [[ -n "$(git -C "$source_root" status --porcelain 2>/dev/null)" ]]; then
    state=dirty
  fi
  printf '%s\n' "--source-commit=$commit" "--source-state=$state"
}

require_bootstrapped() {
  if ! guest "$guest_code_root" test -x lima/guest_formal_exec.sh 2>/dev/null; then
    fail "the guest has not been bootstrapped; run 'lima/lima_formal.sh bootstrap' first"
  fi
}

cmd_install_lima() {
  require_macos_version
  local os arch tarball base_url prefix expected observed entry
  os=$(uname -s)
  arch=$(uname -m)
  case "$os" in
    Darwin|Linux) ;;
    *) fail "unsupported host OS: $os" ;;
  esac
  tarball="lima-${lima_version}-${os}-${arch}.tar.gz"
  base_url="https://github.com/lima-vm/lima/releases/download/v${lima_version}"
  prefix="$HOME/.local"
  # Global on purpose: the EXIT trap runs after this function has returned,
  # when a `local` would already be unset under `set -u`.
  install_tmp=$(mktemp -d)
  trap 'rm -rf "${install_tmp:-}"' EXIT

  printf 'downloading %s/%s\n' "$base_url" "$tarball"
  curl -fsSL -o "$install_tmp/$tarball" "$base_url/$tarball"
  curl -fsSL -o "$install_tmp/SHA256SUMS" "$base_url/SHA256SUMS"
  expected=$(awk -v name="$tarball" '$2 == name || $2 == "*" name {print $1}' "$install_tmp/SHA256SUMS")
  [[ -n "$expected" ]] || fail "SHA256SUMS does not list $tarball"
  if command -v sha256sum >/dev/null 2>&1; then
    observed=$(sha256sum "$install_tmp/$tarball" | cut -d' ' -f1)
  else
    observed=$(shasum -a 256 "$install_tmp/$tarball" | cut -d' ' -f1)
  fi
  [[ "$observed" == "$expected" ]] || fail "checksum mismatch for $tarball"

  mkdir -p "$prefix"
  tar -xzf "$install_tmp/$tarball" -C "$prefix"
  if [[ "$os" == "Darwin" ]]; then
    # Gatekeeper propagates the archive's quarantine flag to extracted files.
    # Removing it from exactly the extracted paths needs no administrator rights.
    tar -tzf "$install_tmp/$tarball" | while IFS= read -r entry; do
      xattr -d com.apple.quarantine "$prefix/$entry" 2>/dev/null || true
    done
  fi
  "$prefix/bin/limactl" --version
  cat <<DONE

Lima ${lima_version} is installed under $prefix without administrator rights.
Add it to your PATH, for example:
  echo 'export PATH="\$HOME/.local/bin:\$PATH"' >> ~/.zshrc && exec zsh
Then: lima/lima_formal.sh create
DONE
}

cmd_create() {
  require_limactl
  require_macos_version
  [[ -f "$template" ]] || fail "template is missing: $template"
  if [[ ! -f "$source_root/pyproject.toml" || ! -d "$source_root/src/agentic_solver" ]]; then
    fail "$source_root is not the run_ATSolver checkout"
  fi
  mkdir -p "$results_root"
  results_root=$(cd "$results_root" && pwd -P)
  [[ -w "$results_root" ]] || fail "results root is not writable: $results_root"
  case "$results_root/" in
    "$source_root"/*) fail "results root must not be inside the checkout: $results_root" ;;
  esac
  local status
  status=$(instance_status)
  if [[ -n "$status" ]]; then
    fail "instance '$instance' already exists (status: $status); use 'start', or 'destroy' first"
  fi

  local host_gib vm_gib
  host_gib=$(host_memory_gib)
  vm_gib=${ATSOLVER_LIMA_MEMORY_GIB:-$memory_gib_default}
  [[ "$vm_gib" =~ ^[0-9]+$ ]] || fail "ATSOLVER_LIMA_MEMORY_GIB must be a whole number of GiB"
  if [[ -z "${ATSOLVER_LIMA_MEMORY_GIB:-}" ]] && (( host_gib > 0 && host_gib < 18 )); then
    # Leave the host operating system about 6 GiB; never go below 4 GiB.
    vm_gib=$(( host_gib - 6 ))
    if (( vm_gib < 4 )); then
      vm_gib=4
    fi
  fi
  printf 'host memory %s GiB -> guest memory %s GiB, %s CPUs, %s GiB disk\n' \
    "$host_gib" "$vm_gib" "$cpus" "$disk_gib"
  if (( vm_gib < 10 )); then
    printf 'warning: guest memory %sGiB is below 10 GiB; the 8 GiB action contracts cannot run, only --smoke formal runs are permitted\n' \
      "$vm_gib" >&2
  fi

  local -a args
  args=(start --tty=false --name "$instance"
    --param "SourceRoot=$source_root"
    --param "ResultsRoot=$results_root"
    --memory "$vm_gib" --cpus "$cpus" --disk "$disk_gib")
  if [[ "$(uname -s)" == "Darwin" ]]; then
    # vz never emulates a foreign architecture, so the guest is always native.
    args+=(--vm-type vz --mount-type virtiofs)
  fi
  args+=("$template")
  printf 'source  (read-only) -> /mnt/atsolver-src : %s\n' "$source_root"
  printf 'results (writable)  -> /results          : %s\n' "$results_root"
  "$limactl" "${args[@]}"
  printf '\ninstance %s is running.  Next: lima/lima_formal.sh bootstrap\n' "$instance"
}

cmd_status() {
  require_limactl
  local status
  status=$(instance_status)
  printf 'instance       : %s\n' "$instance"
  printf 'status         : %s\n' "${status:-absent}"
  printf 'results root   : %s\n' "$results_root"
  [[ "$status" == "Running" ]] || return 0
  guest "$guest_source_root" bash lima/guest_status.sh
}

command_name=${1:-}
[[ -n "$command_name" ]] || usage
shift

case "$command_name" in
  install-lima)
    cmd_install_lima
    ;;
  create)
    cmd_create
    ;;
  start)
    require_limactl
    "$limactl" start "$instance"
    ;;
  stop)
    require_limactl
    "$limactl" stop "$instance"
    ;;
  destroy)
    require_limactl
    "$limactl" delete --force "$instance"
    ;;
  status)
    cmd_status
    ;;
  bootstrap)
    require_running
    # shellcheck disable=SC2046
    guest "$guest_source_root" bash lima/guest_bootstrap.sh $(source_commit_args) "$@"
    ;;
  sync)
    require_running
    # shellcheck disable=SC2046
    guest "$guest_source_root" bash lima/guest_bootstrap.sh $(source_commit_args) --sync-only
    ;;
  shell)
    require_running
    guest "$guest_code_root"
    ;;
  run)
    if [[ "${1:-}" == "--" ]]; then
      shift
    fi
    [[ "$#" -ge 1 ]] || usage
    require_running
    guest "$guest_code_root" "$@"
    ;;
  formal)
    smoke_flag=""
    if [[ "${1:-}" == "--smoke" ]]; then
      smoke_flag="--smoke"
      shift
    fi
    if [[ "${1:-}" == "--" ]]; then
      shift
    fi
    [[ "$#" -ge 1 ]] || usage
    require_running
    require_bootstrapped
    if [[ -n "$smoke_flag" ]]; then
      guest "$guest_code_root" bash lima/guest_formal_exec.sh --smoke "$@"
    else
      guest "$guest_code_root" bash lima/guest_formal_exec.sh "$@"
    fi
    ;;
  *)
    usage
    ;;
esac
