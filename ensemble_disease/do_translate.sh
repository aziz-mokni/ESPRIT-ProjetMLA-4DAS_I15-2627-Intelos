#!/bin/bash
# Translation script using Python to avoid shell escaping issues
# Uses a pre-written Python script file

VENV_PY="/c/Users/nour/ESPRIT-ProjetMLA-4DAS_I15-2627-Intelos/ensemble_disease/.venv/Scripts/python.exe"
SCRIPT="/c/Users/nour/ESPRIT-ProjetMLA-4DAS_I15-2627-Intelos/ensemble_disease/translate_nb2.py"

echo "Running translation..."
"$VENV_PY" "$SCRIPT"
echo "Done. Exit: $?"
