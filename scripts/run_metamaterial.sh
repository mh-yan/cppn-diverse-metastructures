#!/usr/bin/env bash
# Metamaterial examples: CPPN unit cells under plane-group symmetry; maximizes the effective Young's modulus and
# minimizes Poisson's ratio (periodic homogenization). NEAT settings: configs/neat_metamaterial.ini.
#
#   bash scripts/run_metamaterial.sh sym4          # p4mm
#   bash scripts/run_metamaterial.sh sym_rotate    # p4 (body-fitted mmg2d meshes by default: MESHER, MESH_SHAPEX)
#   WORKERS=32 GENS=500 RANDOM_SEED=1 OUT=runs/my_run bash scripts/run_metamaterial.sh sym4
#
# Output in OUT (default runs/<mode>_<date>_<time>): the archive map_archive_meta.pkl (every 20 generations),
# fit.png (property space), map.png (behavior space), archive_log.txt and run.log.
set -euo pipefail
MODE=${1:-sym4}
source "$(dirname "$0")/_env.sh"
GENS=${GENS:-5000}
WORKERS=${WORKERS:-$(python -c "import os; print(os.cpu_count())")}
OUT=$(run_dir "$MODE")
cd "$OUT"
echo "[run] metamaterial $MODE: $WORKERS workers, $GENS generations, output $OUT"
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg \
  NUM_WORKERS=$WORKERS MAX_TASKS_PER_CHILD=50 CPPNMAP_GENERATIONS=$GENS ${RANDOM_SEED:+V2_SEED=$RANDOM_SEED} \
  python -u -m cppn_moqd "$MODE" 2>&1 | tee run.log
