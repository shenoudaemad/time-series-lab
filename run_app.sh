#!/usr/bin/env bash
# One-command launcher (macOS / Linux): creates a virtualenv, installs deps, starts the app.
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
python app.py
