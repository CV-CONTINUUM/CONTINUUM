#!/bin/bash
set -e
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export YOLO_AUTOINSTALL=false
export YOLO_OFFLINE=true
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if [ ! -x .venv/bin/python ]; then
  found=""
  for py in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v "$py" >/dev/null && "$py" -c 'import sys;assert (3,10)<=sys.version_info[:2]<=(3,13)' 2>/dev/null; then
      found="$py"; break
    fi
  done
  if [ -z "$found" ]; then
    echo "Install Python 3.12 from python.org, then reopen this launcher."
    exit 1
  fi
  "$found" -m venv .venv
fi
if ! cmp -s requirements.txt .venv/installed; then
  echo "Setting up CONTINUUM. Keep this window open and stay online for installation."
  .venv/bin/python -m pip install -r requirements.txt
  cp requirements.txt .venv/installed
fi
echo "Starting local inference. The first launch can take a minute."
exec .venv/bin/python server.py
