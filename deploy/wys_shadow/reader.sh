#!/usr/bin/env bash
# Invoked only by the pinned read-only launcher.
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export PYTHONPATH="$here/runtime-shadow${PYTHONPATH:+:$PYTHONPATH}"
exec "${WYS_PYTHON:?}" -B "$here/check.py" "$@"
