#!/usr/bin/env bash
# One-time setup (Linux): creates the conda environment "cppn-moqd" (the packages of environment.yml) and builds the
# mesher mmg2d (MMG 5.8.0) into bin/, where the code finds it. Re-running it skips what is already there.
#
#   bash scripts/setup.sh                 # ENV_NAME=other_name bash scripts/setup.sh for another environment name
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_NAME=${ENV_NAME:-cppn-moqd}
command -v conda >/dev/null 2>&1 || { echo "conda not found: install Miniconda or Miniforge first" >&2; exit 1; }
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "[setup] conda environment $ENV_NAME exists"
else
  echo "[setup] creating conda environment $ENV_NAME (FEniCS 2019.1, PyTorch 2.4 CPU, NEAT) ..."
  # conda-forge only, so that no Anaconda channel (and its terms-of-service prompt) is involved
  conda create -y -n "$ENV_NAME" --override-channels -c conda-forge \
        python=3.8 fenics=2019.1.0 numpy=1.24 c-compiler cmake make pip
fi
# conda activation hooks (e.g. of the compilers) read unset variables, so relax "set -u" around it
set +u; conda activate "$ENV_NAME"; set -u
echo "[setup] pip packages (PyTorch 2.4.1 CPU, NEAT, scikit-learn, ...)"
python -c "import torch" 2>/dev/null || pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.4.1+cpu
pip install -q -r "$ROOT/requirements.txt"

MMG="$ROOT/bin/mmg2d_O3"
if [ -x "$MMG" ]; then
  echo "[setup] mmg2d found: $MMG"
else
  echo "[setup] building mmg2d (MMG 5.8.0) ..."
  B="$ROOT/build/mmg"
  rm -rf "${B:?}" && mkdir -p "$B"
  URL=https://github.com/MmgTools/mmg/archive/refs/tags/v5.8.0.tar.gz
  for try in 1 2 3 4 5; do                  # downloads from GitHub sometimes break off; retry
    curl -fsSL "$URL" -o "$B/mmg.tar.gz" && gzip -t "$B/mmg.tar.gz" 2>/dev/null && break
    echo "[setup] download of mmg failed (attempt $try of 5), retrying ..."; rm -f "$B/mmg.tar.gz"; sleep 5
  done
  [ -f "$B/mmg.tar.gz" ] || { echo "[setup] could not download $URL; check the network and run setup.sh again"; exit 1; }
  tar xzf "$B/mmg.tar.gz" -C "$B" --strip-components=1
  cmake -S "$B" -B "$B/build" -DCMAKE_BUILD_TYPE=Release -DUSE_SCOTCH=OFF -DUSE_ELAS=OFF -DUSE_VTK=OFF \
        -DBUILD_TESTING=OFF > "$B/cmake.log"
  cmake --build "$B/build" --target mmg2d -j 4 > "$B/build.log"
  mkdir -p "$ROOT/bin" && cp "$B/build/bin/mmg2d_O3" "$MMG"
fi

python -c "import dolfin, torch, neat, sklearn; print('[setup] environment ok: dolfin', dolfin.__version__, '| torch', torch.__version__)"
PYTHONPATH="$ROOT" python -m cppn_moqd --help > /dev/null
"$MMG" -h > /dev/null 2>&1 || true
echo "[setup] done. Try:  bash scripts/demo.sh"
