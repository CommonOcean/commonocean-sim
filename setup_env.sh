#!/usr/bin/env bash
# Sets up the conda environment for commonocean-sim from environment.yml.
#
# Usage (from anywhere):
#   bash setup_env.sh          # asks before replacing an existing env
#   bash setup_env.sh -y       # replaces an existing env without asking
#
# The env name defaults to "commonoceansim"; override with ENV_NAME=<name>.
# See the comment at the top of environment.yml for why install.sh fails.

set -euo pipefail

ENV_NAME="${ENV_NAME:-commonoceansim}"
ASSUME_YES=false
[[ "${1:-}" == "-y" || "${1:-}" == "--yes" ]] && ASSUME_YES=true

BLUE="\033[0;34m"; RED="\033[0;31m"; GREEN="\033[0;32m"; NC="\033[0m"
info() { echo -e "${BLUE}==> ${1}${NC}"; }
fail() { echo -e "${RED}error: ${1}${NC}" >&2; exit 1; }

# Run from the repo root regardless of where the script was called from.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

# 1. conda must be available.
command -v conda >/dev/null 2>&1 || fail "conda not found. Install it first: https://docs.conda.io/projects/conda/en/latest/user-guide/install/linux.html"
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

[[ -f environment.yml ]] || fail "environment.yml not found in $REPO_DIR. Are you on the fix/conda-env-deps branch?"

# 2. The drivability checker is a git submodule; fetch it if missing.
if [[ ! -f install/commonocean-drivability-checker/setup.py ]]; then
  info "Fetching git submodules"
  git submodule update --init --recursive
fi

# 3. Remove an existing env with the same name (conda refuses to remove the active one).
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  if ! $ASSUME_YES; then
    read -r -p "Conda env '$ENV_NAME' already exists and will be deleted and recreated. Continue? [y/N] " reply
    [[ "$reply" =~ ^[Yy]$ ]] || fail "aborted, nothing was changed"
  fi
  while [[ "${CONDA_SHLVL:-0}" -gt 0 ]]; do conda deactivate; done
  info "Removing existing env '$ENV_NAME'"
  conda env remove -y -n "$ENV_NAME"
fi

# 4. Create the env (prebuilt numpy/scipy from conda-forge, plus pip deps).
info "Creating env '$ENV_NAME' from environment.yml (this takes a few minutes)"
conda env create -n "$ENV_NAME" -f environment.yml

# 5. Install the local packages. --no-deps skips the broken scipy<=1.7.2 pin.
conda activate "$ENV_NAME"
for pkg in install/commonocean-drivability-checker install/commonocean_rules src; do
  info "Installing $pkg"
  pip install --no-deps -e "$pkg"
done

# 6. Check that everything main.py needs imports.
info "Checking imports"
(cd src && python -c "
import numpy, scipy, shapely, cvxpy, pyglet, simple_pid, gurobipy
import commonocean, commonroad_dc, commonocean_dc, rules, vesselmodels
assert 'GUROBI' in cvxpy.installed_solvers(), 'cvxpy cannot see Gurobi'
import Pipeline.SimulationIO
print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| shapely', shapely.__version__, '| gurobipy', gurobipy.gurobi.version())
") || fail "import check failed, see the error above"

echo -e "${GREEN}
Setup complete. To run the simulator:

  conda activate $ENV_NAME
  cd $REPO_DIR/src
  python main.py
${NC}"
