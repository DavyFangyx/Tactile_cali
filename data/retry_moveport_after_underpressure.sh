#!/usr/bin/env bash
set -uo pipefail
ROOT="${TAUCH_CALI_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOG="${UNDERPRESSURE_LOG:-$ROOT/data/underpressure/download.log}"
SCRIPT="$ROOT/data/download_moveport.sh"
echo "orchestrator: waiting for UnderPressure download to end..."
while ! grep -q 'UnderPressure download end' "$LOG" 2>/dev/null; do sleep 20; done
echo "orchestrator: UnderPressure done at $(date -u +%FT%TZ); starting MovePort retry..."
bash "$SCRIPT"
echo "orchestrator: MovePort retry finished at $(date -u +%FT%TZ)"
