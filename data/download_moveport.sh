#!/usr/bin/env bash
# Download the 25 subject archives (+ readme) of the MovePort dataset.
# Source: https://doi.org/10.6084/m9.figshare.25202183.v1
# Optional proxy: export HTTPS_PROXY=http://127.0.0.1:10809
set -euo pipefail
ROOT="${TAUCH_CALI_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PROXY="${HTTPS_PROXY:-${HTTP_PROXY:-}}"
DEST="${MOVEPORT_DEST:-$ROOT/data/moveport/raw}"
LIST="${MOVEPORT_LIST:-$ROOT/data/moveport/files.list}"
LOG="${MOVEPORT_LOG:-$ROOT/data/moveport/download.log}"
MAXJOBS="${MAXJOBS:-3}"
mkdir -p "$DEST" "$(dirname "$LOG")"
CURL_OPTS=(-sSLf -C - --retry 100 --retry-delay 3 --retry-all-errors --speed-limit 1024 --speed-time 120)
[ -n "$PROXY" ] && CURL_OPTS+=(-x "$PROXY")
export DEST LOG CURL_OPTS_STR="${CURL_OPTS[*]}"

echo "=== MovePort download start $(date -u +%FT%TZ) parallel=$MAXJOBS proxy=${PROXY:-none} ===" >> "$LOG"
# fields: name|size|md5|url
cat "$LIST" | xargs -P "$MAXJOBS" -n 1 bash -c '
  rec="$1"
  name="${rec%%|*}"; rest="${rec#*|}"
  size="${rest%%|*}"; rest="${rest#*|}"
  md5="${rest%%|*}"; url="${rest#*|}"
  out="$DEST/$name"
  if [ -f "$out" ]; then
    actual=$(stat -c %s "$out"); got=$(md5sum "$out" | cut -d" " -f1)
    if [ "$actual" -eq "$size" ] && [ "$got" = "$md5" ]; then
      echo "$(date -u +%FT%TZ) SKIP $name (complete, md5 ok)" >> "$LOG"; exit 0
    fi
  fi
  curl ${CURL_OPTS_STR} -o "$out" "$url"
  rc=$?
  actual=$(stat -c %s "$out" 2>/dev/null || echo 0)
  got=$(md5sum "$out" 2>/dev/null | cut -d" " -f1)
  if [ "$actual" -eq "$size" ] && [ "$got" = "$md5" ]; then
    echo "$(date -u +%FT%TZ) OK $name $actual/$size md5=$got" >> "$LOG"
  else
    echo "$(date -u +%FT%TZ) FAIL $name rc=$rc actual=$actual/$size md5=$got/$md5" >> "$LOG"
    exit 1
  fi
' _
echo "=== MovePort download end $(date -u +%FT%TZ) ===" >> "$LOG"
