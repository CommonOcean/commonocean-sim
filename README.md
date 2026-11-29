# CommonOcean-Sim

This repository includes the python package for a traffic simulator for the maritime motion planning of the [CommonOcean](https://commonocean.cps.cit.tum.de/) framework.


## Installation instructions

```
git clone git@github.com:CommonOcean/commonocean-sim.git
cd commonocean-sim
git submodule update --init --recursive
```

#### Prerequisites

- [Install conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/linux.html)
- If an environment named `commonoceansim` already exists (e.g. from an earlier install attempt), remove it first, otherwise `conda env create` will fail:

```
conda remove -n commonoceansim --all
```

#### Using the conda environment file (recommended)

`install.sh` can fail while building scipy from source (see the comment at the top of `environment.yml`). This route avoids that.

The easiest way is the setup script, which does all of the steps below, replaces an existing `commonoceansim` env (it asks first), and checks the install at the end:

```
bash setup_env.sh
```

Or run the steps by hand from the repository root:

```
conda env create -f environment.yml
conda activate commonoceansim
pip install --no-deps -e install/commonocean-drivability-checker
pip install --no-deps -e install/commonocean_rules
pip install --no-deps -e src
```

This also installs `gurobipy` (see the Gurobi note below), so no further steps are needed.

#### Using install.sh (known to fail)

> **Warning:** this route currently fails on many systems. `commonocean-drivability-checker` pins `scipy<=1.7.2` together with `numpy~=1.24.0`, which no prebuilt scipy package satisfies, so pip tries to compile an old scipy from source and the build fails. The script still prints "Installation script completed", but the drivability checker and `commonocean_sim` are not installed. Use the conda environment file above instead.

1. Create a new conda environment:

```
conda create -n commonoceansim python=3.10
```

2. Activate the conda environment: `conda activate commonoceansim`

3. Install through bash script:

        bash install.sh

4. Install Gurobi (see the note below):

```
pip install "gurobipy>=13.0"
```

#### Gurobi (required)

The MPC controller always uses the [Gurobi](https://www.gurobi.com/) solver (`solver=cp.GUROBI` in `src/Controller/ModelPredictiveController.py`). Without it, every MPC solve fails, the output shows `Downgrading control`, and the vessels travel 0 simulated seconds.

- `pip install gurobipy` comes with a restricted, non-production license that is sufficient for the default scenario. Older releases ship a license that has since expired: `gurobipy` 11.0.3 (previously recommended here) expired on 2025-11-24. Use `gurobipy>=13.0`.
- Larger problems or production use need a full Gurobi license (free academic licenses are available).

## Using the code

> Note that using the simulator is highly configurable, which is explained in the ITSC 2025 paper and in **Documentation.md**.


1. Activate the conda environment

```
conda activate commonoceansim
```

2. Traverse into `/src` and configure the `configuration.yaml`. This defines the behaviour of the simulator. In particular, if used in an environment with a desktop display, set `using_displayer` to `True`, otherwise set it to false as that would raise an error. 
    - In `Documentation.md` information about how the configuration work can be found. 

3. To run the simulation: Traverse/Stay in `/src` and then:

```
python main.py
```

Notes on running:

- With a desktop display, the plot windows that open at the end of a run keep `main.py` waiting until you close them.
- Results are written to `src/results/`. If output from an earlier run is already there, you are asked in the terminal whether to overwrite it. Answer the prompt, or delete or move the old files first.

## Documentation

We highly recommend any user to check out the documentation material: 

- The ``Documentation.md`` gives a **very brief overview** of the general code structure. Also, some notes on how to configure the simulator can be found there. 
- In the directory ``/tutorials``, a collection of jupyter tutorials gives you a **hands-on introduction on how to use the simulator**. This is of particular interest to any end-user.
- The ITSC 2025 paper, which explains the architecture and demonstrates use cases.

## Reproduction of ITSC 2025 paper experiments

The experiments are located in experiments/ITSC2025/.

- Fig2/run_fig2.py reproduces the scenario 1
- Fig3/run_fig3.py reproduces the scenarios 2-5
- Tab3/runtimeeval.py reproduces the runtime evaluation

## Authors of code project

Hanna Krasowski 
Stefan Schaerdinger

**If you use our traffic simulator for research, please consider citing our paper:**
```
@inproceedings{Krasowski-ITSC2025,
  author = {Krasowski, Hanna and Schärdinger, Stefan},
  title = {CommonOcean-Sim: A Traffic Simulation Environment for Unmanned Surface Vessels},
  year = {2025},
  booktitle = {Proc. of the IEEE Int. Conf. on Intelligent Transportation Systems (ITSC)},
}
```

