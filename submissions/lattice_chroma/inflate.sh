#!/usr/bin/env bash
# TC1 inflation with the row coder and online neural decoder from #158.
# bash inflate.sh <archive.zip | archive_dir | payload_file> <out_dir> [video_names]
# Writes 1200 x 874 x 1164 x 3 headerless uint8 RGB to <out_dir>/0.raw.
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <archive.zip|archive_dir|payload> <out_dir> [video_names]" >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCHIVE="$1"
OUT="$2"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

CCBIN="${CC:-cc}"
if ! command -v "$CCBIN" >/dev/null 2>&1; then echo "a C compiler is required (set CC)" >&2; exit 69; fi
if [[ -n "${TCM_BUILD_DIR:-}" ]]; then
  BUILD="$TCM_BUILD_DIR"
  mkdir -p "$BUILD"
else
  BUILD="$(mktemp -d)"
  trap 'rm -f "$BUILD/tcm_row.so"; rmdir "$BUILD"' EXIT
fi

flags=(-O3 -funroll-loops -std=c11 -ffp-contract=off -fPIC -shared)
if [[ "$(uname -m)" == x86_64 ]]; then
  MARCH=x86-64
  if grep -qw sse4_2 /proc/cpuinfo 2>/dev/null; then MARCH=x86-64-v2; fi
  if grep -qw avx2 /proc/cpuinfo 2>/dev/null && grep -qw fma /proc/cpuinfo && grep -qw bmi2 /proc/cpuinfo; then MARCH=x86-64-v3; fi
  flags+=("-march=$MARCH")
fi
"$CCBIN" "${flags[@]}" -o "$BUILD/tcm_row.so" "$HERE/tcm_row/tcm_row.c" -lm

export TCM_LIB="$BUILD/tcm_row.so"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"
time "$PY" -B "$HERE/inflate_e21.py" "$ARCHIVE" "$OUT"
size="$(wc -c < "$OUT/0.raw")"
if [[ "$size" -ne $((1200 * 874 * 1164 * 3)) ]]; then
  echo "Unexpected output size of $size bytes" >&2
  exit 1
fi
echo "[inflate] done: $OUT/0.raw $size B" >&2
