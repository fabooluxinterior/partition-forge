#!/bin/sh
set -e
cd "$(dirname "$0")"
[ -f .venv/ready.txt ] || { python3 -m venv .venv; .venv/bin/pip install -r requirements.txt; echo ok > .venv/ready.txt; }
exec .venv/bin/python backend/run.py "$@"
