# Sourced by the other scripts: activates the conda environment made by scripts/setup.sh (name: $ENV_NAME, default
# cppn-moqd) unless it is already active, and puts the repository on PYTHONPATH so that python -m cppn_moqd works.
ENV_NAME=${ENV_NAME:-cppn-moqd}
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ "${CONDA_DEFAULT_ENV:-}" != "$ENV_NAME" ]; then
  if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found: install Miniconda or Miniforge, then run  bash scripts/setup.sh" >&2; exit 1
  fi
  source "$(conda info --base)/etc/profile.d/conda.sh"
  # conda activation hooks (e.g. of the compilers) read unset variables, so relax "set -u" around it
  set +u
  conda activate "$ENV_NAME" || { echo "environment $ENV_NAME missing: run  bash scripts/setup.sh" >&2; exit 1; }
  set -u
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# run directory: OUT (relative paths are taken from the repository root), default runs/<name>_<date>_<time>
run_dir() {
  local out=${OUT:-runs/$1_$(date +%Y%m%d_%H%M%S)}
  case "$out" in /*) ;; *) out="$ROOT/$out" ;; esac
  mkdir -p "$out"
  echo "$out"
}
