#!/usr/bin/env bash
# Quick check that everything runs: two generations of each example with small populations (a few minutes).
#   bash scripts/demo.sh            # WORKERS=8 bash scripts/demo.sh to use more processes
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
export WORKERS=${WORKERS:-4} GENS=2
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=runs/demo_${STAMP}/sym4 bash "$DIR/run_metamaterial.sh" sym4
OUT=runs/demo_${STAMP}/sym_rotate bash "$DIR/run_metamaterial.sh" sym_rotate
OUT=runs/demo_${STAMP}/thermo POP=100 bash "$DIR/run_thermo.sh"
echo "[demo] all three examples ran; outputs in runs/demo_${STAMP}/"
