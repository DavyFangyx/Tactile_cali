#!/usr/bin/env bash
# Extract data/moveport/raw/*.zip into data/moveport/extracted/<subject>/...
set -euo pipefail
ROOT="${TAUCH_CALI_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RAW="${MOVEPORT_RAW:-$ROOT/data/moveport/raw}"
OUT="${MOVEPORT_EXTRACTED:-$ROOT/data/moveport/extracted}"
mkdir -p "$OUT"
shopt -s nullglob
zips=("$RAW"/*.zip)
if [ ${#zips[@]} -eq 0 ]; then echo "No zip files in $RAW; run data/download_moveport.sh first." >&2; exit 1; fi
for z in "${zips[@]}"; do
  echo "extracting $(basename "$z")"
  unzip -q -o "$z" -d "$OUT"
done
n=$(find "$OUT" -mindepth 1 -maxdepth 1 -type d | wc -l)
echo "MovePort subject directories: $n (expected 25)"
test "$n" -eq 25
