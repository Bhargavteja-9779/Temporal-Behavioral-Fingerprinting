#!/usr/bin/env bash
# =====================================================================
# Temporal Behavioral Fingerprinting — Main launcher (macOS / Apple Silicon)
# =====================================================================
# Run from the project root:  bash scripts/run_all.sh
# =====================================================================

set -u

if [ -t 1 ]; then
    C_RESET=$'\033[0m'; C_BOLD=$'\033[1m'
    C_GREEN=$'\033[32m'; C_YELLOW=$'\033[33m'
    C_RED=$'\033[31m'; C_CYAN=$'\033[36m'; C_DIM=$'\033[2m'
else
    C_RESET=""; C_BOLD=""; C_GREEN=""; C_YELLOW=""; C_RED=""; C_CYAN=""; C_DIM=""
fi

ts() { date "+%Y-%m-%d %H:%M:%S"; }
log_info()  { echo "${C_DIM}[$(ts)]${C_RESET} ${C_CYAN}INFO${C_RESET}  $*"; }
log_ok()    { echo "${C_DIM}[$(ts)]${C_RESET} ${C_GREEN}OK${C_RESET}    $*"; }
log_warn()  { echo "${C_DIM}[$(ts)]${C_RESET} ${C_YELLOW}WARN${C_RESET}  $*"; }
log_err()   { echo "${C_DIM}[$(ts)]${C_RESET} ${C_RED}ERROR${C_RESET} $*"; }

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_ROOT" || { log_err "Cannot cd to $PROJECT_ROOT"; exit 1; }

export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"

mkdir -p logs checkpoints outputs/results outputs/figures datasets
LOG_FILE="logs/run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo ""
echo "${C_BOLD}============================================================${C_RESET}"
echo "${C_BOLD} Temporal Behavioral Fingerprinting — Pipeline Launcher    ${C_RESET}"
echo "${C_BOLD}============================================================${C_RESET}"
log_info "Project root: $PROJECT_ROOT"
log_info "Log file: $LOG_FILE"

PYTHON_BIN=""
for candidate in python3.11 python3.10 python3.12 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
        PYTHON_BIN="$candidate"
        break
    fi
done

if [ -z "$PYTHON_BIN" ]; then
    log_err "No python3 found. Install Python 3.10+."
    exit 1
fi
log_ok "Using interpreter: $($PYTHON_BIN --version 2>&1)"

VENV_DIR=".venv"
if [ ! -d "$VENV_DIR" ]; then
    log_info "Creating virtual environment at $VENV_DIR ..."
    "$PYTHON_BIN" -m venv "$VENV_DIR" || { log_err "Failed to create venv."; exit 1; }
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
log_ok "Activated venv. Python: $(python --version 2>&1)"

REQ_HASH_FILE="$VENV_DIR/.req_hash"
CURRENT_HASH=$(shasum -a 256 requirements.txt | awk '{print $1}')
if [ -f "$REQ_HASH_FILE" ] && [ "$(cat "$REQ_HASH_FILE")" = "$CURRENT_HASH" ]; then
    log_info "requirements.txt unchanged; skipping pip install."
else
    max_attempts=5; attempt=1; delay=10
    while [ $attempt -le $max_attempts ]; do
        log_info "pip install attempt $attempt/$max_attempts ..."
        if python -m pip install --upgrade pip wheel setuptools >/dev/null 2>&1 \
           && python -m pip install -r requirements.txt; then
            echo "$CURRENT_HASH" > "$REQ_HASH_FILE"
            log_ok "Dependencies installed."
            break
        fi
        log_warn "pip failed. Retrying in ${delay}s..."
        sleep $delay
        delay=$((delay * 2))
        attempt=$((attempt + 1))
    done
    if [ $attempt -gt $max_attempts ]; then
        log_err "pip install failed."
        exit 1
    fi
fi

log_info "Verifying PyTorch / MPS availability ..."
python - <<'PY' || { log_err "Environment verification failed."; exit 1; }
import sys
import torch
print(f"  torch         : {torch.__version__}")
print(f"  mps available : {torch.backends.mps.is_available()}")
import numpy, pandas, sklearn, yaml
print(f"  numpy         : {numpy.__version__}")
print(f"  pandas        : {pandas.__version__}")
print(f"  sklearn       : {sklearn.__version__}")
PY
log_ok "Environment verified."

CONFIG="configs/config.yaml"
MAX_OUTER_RETRIES=3
outer_attempt=1
PIPELINE_OK=0
while [ $outer_attempt -le $MAX_OUTER_RETRIES ]; do
    log_info "Pipeline attempt $outer_attempt/$MAX_OUTER_RETRIES ..."
    if python src/train_pipeline.py --config "$CONFIG" --resume; then
        PIPELINE_OK=1
        break
    fi
    log_warn "Pipeline exited with code $? on attempt $outer_attempt."
    [ $outer_attempt -lt $MAX_OUTER_RETRIES ] && sleep 30
    outer_attempt=$((outer_attempt + 1))
done

if [ $PIPELINE_OK -ne 1 ]; then
    log_err "Pipeline failed after $MAX_OUTER_RETRIES attempts."
    exit 2
fi
log_ok "Pipeline finished successfully."

log_info "Generating final report and paper.md ..."
python src/generate_report.py --config "$CONFIG" && log_ok "Reports generated." \
    || log_warn "Report generation reported a non-zero exit."

echo ""
echo "${C_BOLD}============================================================${C_RESET}"
echo "${C_GREEN} Pipeline complete.${C_RESET}"
echo "  - Results : ${C_BOLD}$PROJECT_ROOT/outputs/results${C_RESET}"
echo "  - Figures : ${C_BOLD}$PROJECT_ROOT/outputs/figures${C_RESET}"
echo "  - Paper   : ${C_BOLD}$PROJECT_ROOT/paper.md${C_RESET}"
echo "  - Logs    : ${C_BOLD}$LOG_FILE${C_RESET}"
echo "${C_BOLD}============================================================${C_RESET}"
exit 0
