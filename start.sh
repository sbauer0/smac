#!/usr/bin/env bash

# Always run from the project directory, regardless of the directory from
# which this script (or the desktop launcher) was invoked.
SCRIPT_PATH="$(readlink -f -- "${BASH_SOURCE[0]}")" || exit 1
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$SCRIPT_PATH")" && pwd -P)" || exit 1
cd -- "$SCRIPT_DIR" || exit 1

PYTHON="$SCRIPT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "SMAC's Python environment was not found at:"
    echo "  $PYTHON"
    echo
    echo "Create it with:"
    echo "  python3 -m venv \"$SCRIPT_DIR/.venv\""
    echo "  \"$SCRIPT_DIR/.venv/bin/python\" -m pip install -r \"$SCRIPT_DIR/requirements.txt\""
    echo
    read -rp "Press Enter to close..." || true
    exit 1
fi

echo "Starting SMAC on http://127.0.0.1:8000"
echo "Press Ctrl+C to stop."
echo

# Console scripts inside a virtual environment contain an absolute shebang and
# stop working when the project is moved. Calling the module with the venv's
# Python keeps the launcher relocatable.
"$PYTHON" -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
status=$?

echo
echo "SMAC stopped."
read -rp "Press Enter to close..." || true
exit "$status"
