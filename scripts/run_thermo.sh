#!/usr/bin/env bash
# Thermoelastic example: 2 x 1 domain, clamped walls, heated top edge, heat sink at the bottom, volume fraction 0.3;
# minimizes the structural and the thermal compliance. Random initial population, online multi-fidelity surrogate with
# 48 finite element verifications per generation, learned behavior descriptor. Settings: configs/thermoelastic.env,
# NEAT settings: configs/neat_thermoelastic.ini.
#
#   bash scripts/run_thermo.sh
#   WORKERS=32 GENS=500 POP=500 RANDOM_SEED=2 OUT=runs/my_run bash scripts/run_thermo.sh
#
# Output in OUT (default runs/thermo_<date>_<time>): the archive map_archive_meta.pkl (every 20 generations), the
# global front global_front.pkl, eval_log.txt (every feasible evaluation), the surrogate logs (sur_*), fit.png, map.png
# and run.log.
set -euo pipefail
source "$(dirname "$0")/_env.sh"
RANDOM_SEED=${RANDOM_SEED:-1}; GENS=${GENS:-3000}; POP=${POP:-500}
WORKERS=${WORKERS:-$(python -c "import os; print(os.cpu_count())")}
OUT=$(run_dir thermo)
cd "$OUT"
set -a
source "$ROOT/configs/thermoelastic.env"
set +a
export THERMO_POP=$POP CPPNMAP_GENERATIONS=$GENS NUM_WORKERS=$WORKERS V2_SEED=$RANDOM_SEED \
  SUR_POLICY_SPACE="$ROOT/cppn_moqd/surrogate/space_ref.npz" \
  SUR_POLICY_CENTROIDS="$ROOT/cppn_moqd/archive/centroids_400_dim2.dat" \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
echo "[run] thermoelastic: $WORKERS workers, $GENS generations, population $POP, seed $RANDOM_SEED, output $OUT"
python -u -m cppn_moqd thermo 2>&1 | tee run.log
