#!/usr/bin/env bash
# Download the 20 UnderPressure archives (10 insoles + 10 mocap-mvnx).
# Source: https://files.inria.fr/UnderPressure/
# Optional proxy: export HTTPS_PROXY=http://127.0.0.1:10809
set -euo pipefail
ROOT="${TAUCH_CALI_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PROXY="${HTTPS_PROXY:-${HTTP_PROXY:-}}"
BASE="${UNDERPRESSURE_BASE:-https://files.inria.fr/UnderPressure}"
DEST="${UNDERPRESSURE_DEST:-$ROOT/data/underpressure/raw}"
LOG="${UNDERPRESSURE_LOG:-$ROOT/data/underpressure/download.log}"
MAXJOBS="${MAXJOBS:-6}"
mkdir -p "$DEST" "$(dirname "$LOG")"
CURL_OPTS=(-sS -L -C - --retry 100 --retry-delay 3 --retry-all-errors --speed-limit 1024 --speed-time 120)
[ -n "$PROXY" ] && CURL_OPTS+=(-x "$PROXY")
export BASE DEST LOG CURL_OPTS_STR="${CURL_OPTS[*]}"

# key:expected_bytes (from files.inria.fr Content-Length)
SIZES="
S1-insoles:14137446
S2-insoles:14728183
S3-insoles:15659548
S4-insoles:12832903
S5-insoles:14729519
S6-insoles:13708985
S7-insoles:14734330
S8-insoles:15040499
S9-insoles:14258367
S10-insoles:13504469
S1-mocap-mvnx:272741742
S2-mocap-mvnx:282930798
S3-mocap-mvnx:339308991
S4-mocap-mvnx:278218606
S5-mocap-mvnx:281195103
S6-mocap-mvnx:271861190
S7-mocap-mvnx:295559257
S8-mocap-mvnx:293404514
S9-mocap-mvnx:300686220
S10-mocap-mvnx:267163298
"

echo "=== UnderPressure download start $(date -u +%FT%TZ) parallel=$MAXJOBS proxy=${PROXY:-none} ===" >> "$LOG"
echo "$SIZES" | tr -s ' ' '\n' | grep -v '^$' | xargs -P "$MAXJOBS" -n 1 bash -c '
  pair="$1"; key="${pair%%:*}"; exp="${pair##*:}"
  out="$DEST/${key}.rar"
  actual=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$actual" -eq "$exp" ]; then
    echo "$(date -u +%FT%TZ) SKIP $key (already complete $actual)" >> "$LOG"; exit 0
  fi
  curl ${CURL_OPTS_STR} -o "$out" "$BASE/${key}.rar"
  rc=$?
  actual=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$actual" -eq "$exp" ]; then
    echo "$(date -u +%FT%TZ) OK $key $actual/$exp" >> "$LOG"
  else
    echo "$(date -u +%FT%TZ) FAIL $key rc=$rc actual=$actual exp=$exp" >> "$LOG"; exit 1
  fi
' _
echo "=== UnderPressure download end $(date -u +%FT%TZ) ===" >> "$LOG"
