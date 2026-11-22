#!/bin/bash

cd "$(dirname "$0")" || exit 1

echo "Starting SMAC on http://127.0.0.1:8000"
echo "Press Ctrl+C to stop."
echo

./.venv/bin/uvicorn app:app --reload --host 127.0.0.1 --port 8000

echo
echo "SMAC stopped."
read -rp "Press Enter to close..."