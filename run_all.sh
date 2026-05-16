#!/usr/bin/env bash
# Wrapper — delegates to scripts/run_all.sh (keeps one-command UX from project root).
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
exec bash "$SCRIPT_DIR/scripts/run_all.sh" "$@"
