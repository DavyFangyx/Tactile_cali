#!/usr/bin/env bash
# Extract data/underpressure/raw/*.rar into data/underpressure/extracted/<subject>-{insoles,mocap-mvnx}/
set -euo pipefail
ROOT="${TAUCH_CALI_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RAW="${UNDERPRESSURE_RAW:-$ROOT/data/underpressure/raw}"
OUT="${UNDERPRESSURE_EXTRACTED:-$ROOT/data/underpressure/extracted}"
mkdir -p "$OUT"
shopt -s nullglob
rars=("$RAW"/*.rar)
if [ ${#rars[@]} -eq 0 ]; then echo "No rar files in $RAW; run data/download_underpressure.sh first." >&2; exit 1; fi
for r in "${rars[@]}"; do
  echo "extracting $(basename "$r")"
  if command -v unrar >/dev/null 2>&1; then
    unrar x -o+ -inul "$r" "$OUT/"
  elif command -v 7z >/dev/null 2>&1; then
    (cd "$OUT" && 7z x -y -bso0 "$r")
  else
    echo "Need unrar or 7z to extract .rar files." >&2; exit 1
  fi
done
n=$(find "$OUT" -mindepth 1 -maxdepth 1 -type d | wc -l)
echo "UnderPressure package directories: $n (expected 20)"
test "$n" -eq 20
