#!/usr/bin/env bash
set -euo pipefail
[[ "$(uname -s)" == Linux ]] || exit 2
mountpoint -q /results || { echo 'Results mount required' >&2; exit 2; }
mountpoint -q /mnt/atsolver-src || { echo 'Source mount required' >&2; exit 2; }
cd /opt/atsolver
[[ -x .venv/bin/python ]] || { echo 'Run bootstrap first' >&2; exit 2; }
exec .venv/bin/python scripts/rebuttal_delivery_all.py "$@"
