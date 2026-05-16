#!/usr/bin/env bash
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR" || exit 1
bash ./scripts/run_all.sh
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo ""
    echo "Pipeline exited with code $EXIT_CODE."
    echo "Logs are in: $SCRIPT_DIR/logs"
    read -r -p "Press Enter to close..."
fi
exit $EXIT_CODE
