#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
bootstrap=${PYTHON_BOOTSTRAP:-python3}
python_bin=${PYTHON_BIN:-.venv/bin/python}

if [[ "$python_bin" == .venv/bin/python && ! -x "$python_bin" ]]; then
  "$bootstrap" -m venv --without-pip .venv
fi
if ! "$python_bin" -m pip --version >/dev/null 2>&1; then
  if ! "$python_bin" -m ensurepip --upgrade; then
    temporary=$(mktemp)
    trap 'rm -f -- "$temporary"' EXIT
    curl -fsSL --retry 3 --connect-timeout 15 https://bootstrap.pypa.io/get-pip.py -o "$temporary"
    "$python_bin" "$temporary"
  fi
fi
"$python_bin" -m pip install -r requirements.txt
"$python_bin" -m scripts.fetch_model "$@"
