# CommonOcean-Sim

This repository includes the python package for a traffic simulator for the maritime motion planning of the [CommonOcean](https://commonocean.cps.cit.tum.de/) framework.


## Installation instructions

```
git clone git@github.com:CommonOcean/commonocean-sim.git
cd commonocean-sim
git submodule update --init --recursive
```

#### Using the conda environment file (recommended)

`install.sh` can fail while building scipy from source (see the comment at the top of `environment.yml`). This route avoids that:

```
conda env create -f environment.yml
conda activate commonoceansim
pip install --no-deps -e install/commonocean-drivability-checker
pip install --no-deps -e install/commonocean_rules
pip install --no-deps -e src
```

#### Using anaconda and install.sh:

1. [Install conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/linux.html)
2. Create a new conda environment:

```
conda create -n commonoceansim python=3.10
```

(to remove a conda environment: ```conda remove -n commonoceansim --all```)

3. Activate the conda environment: `conda activate commonoceansim`

4. Install through bash script:

        bash install.sh

5. (Optional but recommended) install [Gurobi](https://www.gurobi.com/) and gurobipy if Gurobi solver should be used

```
pip install gurobipy~=11.0.3
```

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

