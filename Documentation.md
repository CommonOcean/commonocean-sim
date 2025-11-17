# Code guide 

In the following section, we explain how to configure the simulator.   

For more detail, we refer to the notebook tutorials in `/tutorials`.

## General Usage

- To **start the simulator**, you execute `python main.py` found in the `/src` folder with the activated conda environment.   
- Refer to the first tutorial in `/tutorials` on **controlling the simulator** (e.g. what keys to press, once the simulator is started)

However, before starting the simulator, you have to configure the simulation behaviour with the `configuration.yaml` in the `/src` directory.   

In general there are two ways to use the simulator as a stand-alone:

1. Using a preconfigured `scenario` (for showcasing / testing)
2. Importing a `scenario` from the CommonOcean marine scenario format 
    - The CommonOcean marine `scenario` format is explained here: https://commonocean.cps.cit.tum.de/commonocean-io

The notebook tutorials in `/tutorials` and the following section explain both ways:  

## Configuring the simulation:

We will in the following refer to the dictionary entries found in the `configuration.yaml` under `/src`.   
Set these values accordingly to properly configure the simulator.

### Loading a scenario

> The simulator will **simulate a `scenario`**.   
> There are two ways to **import/load** a scenario:


**Configuration 1: Selecting a build-in scenario**

Set `use_imported_scenario: False` under `scenario_selection` so the simulator will only use internal build-in scenarios.

In the configuration yaml select a scenario with the attribute `handcrafted_scenario_id: <id>` under `scenario_selection`. 
A list of internal scenarios is given below in the next section. 

---

**List of scenarios**

| Scenario id | Short Description | Description |
|-------------| --- | --- |
| 1.          | Random Scenario | Scenario with random paths|
| 2.          | One vessel on straight Path | One vessel traveling on a diagonal path to the upper right |
| 3.          | Crossing Scenario | A collision scenario in which a vessel traverses upward, with another vessel encountering it to its right. Thus the upward traversing vessel has to avoid. |
| 4.          |  Head-on Scenario with variable angle | Head-on Scenario with a customizable collision angle. This angle has to be given in RAD (e.g. 0.2) |
| 5.          | Overtaking Scenario | Two vessels traveling up. The following vessel is faster, hence overtakes the leading slower vessel. |
| 7.          | Demo scenario. Time benchmarking |  Demo scenario for Time benchmarking |
| 8.          |  Headon Scenario with fixed angle | Headon Scenario similar to (4) with a fixed angle|
| 9.          | C shaped Controller tests | A vessel has to follow a C shaped path. This demonstrates the MPC controller |


Set the scenario id in the config file, for example, with:

```
    handcrafted_scenario_id: 2
```

**Configuration 2: Using an imported CommonOcean scenario file:**

Set `use_imported_scenario: True` and `scenario_filepath` to the path to be imported. The path in `scenario_filepath` should point to an XML file path. 

- The planning problem of the XML-encoded CommonOcean scenario is converted to a SurfaceVessel traveling from the start position to the goal
- The DynamicObstacle objects are taken as is. The SurfaceVessel(s) will react to any other SurfaceVessel or DynamicObstacle

### Additional simulation configuration

> There also exist other parameters for the simulator configuration.   
> These are explained below:  

---


**Additional parameters regarding scenario selection:**

The simulator can be used with a number of parameter sets for the vessel model. The parameter sets are taken from the CommonOcean vessel models repository [commonocean vesselmodels repository](https://gitlab.lrz.de/tum-cps/commonocean-vessel-models/-/tree/main/PYTHON/vesselmodels)

The parameter `vessel_type` can be selected if you import a scenario from XML. The following value for this parameter will determine what vessel parameter set will be used for the SIM-controlled vessels.

- `1` corresponds to the container ship model (https://gitlab.lrz.de/tum-cps/commonocean-vessel-models/-/blob/main/PYTHON/vesselmodels/parameters_vessel_1.py?ref_type=heads)
- `2` corresponds to the tanker (https://gitlab.lrz.de/tum-cps/commonocean-vessel-models/-/blob/main/PYTHON/vesselmodels/parameters_vessel_2.py?ref_type=heads)
- `3` corresponds to a model ship (https://gitlab.lrz.de/tum-cps/commonocean-vessel-models/-/blob/main/PYTHON/vesselmodels/parameters_vessel_3.py?ref_type=heads)


**General simulator:**

Under the `general_simulator` attribute, you can configure 

- the time step size $$ \Delta t $$ of the discrete simulation steps
- and if the collision avoidance or detection should be enabled
- The simulated scenario is also exported in a XML scenario format file. 
- if the real-time renderer is used (`using_displayer`)
- the simulation size dimensions for the real-time renderer

If the simulation should be plotted (`do_plotting`) and if these plots should also be stored (`write_plot_graphs_to_file`) and also where the plots are exported to (`export_to`).   
You can also select specific plots to be rendered with the `listofplots` parameters. This parameter takes a list (e.g. `listofplots: ["plot_mpc_loss_over_time", "plot_control_signal", "output_time_stats"]`) of string codes, each of which corresponds to a plot/console output to be generated at the end of the simulation.


**Controller:**

Under the `controller`, the MPC controller's behaviour is configured. The controller parameters is split into two group. The first handles general behaviour, like what the size of the prediction horizon is, its internal timestep, and the second handles the behaviour for the edge case detection

- The controller uses its own delta t (`mpc_dt`) for predicting its future state. 
    - This internal delta t can be larger than then system dt in order to predict a larger prediction horizon (length-wise). Note that one can also increase T (the prediction size meaning the number of timesteps, the MPC will predict in the future), but we found that this comes at a significant computation cost.
    -  If this mpc_dt is larger than the system dt, the controller will predict sequences of states which will be "farther apart" than the states that will actually happen. 
    - Say, the controller mpc_dt = 4*system-dt. Then, with a calculated MPC control- and state-sequence, the controller can use the first control-signal 4 times, which (ideally) brings the vessel to the first predicted MPC-state after 4 steps. Afterwards, the controller can use the second control-signal 4 times, which (ideally) brings the vessel to the second predicted MPC-state after another 4 steps. 
    - With this technique, we can approximate the future trajectory of a vessel at the cost of a "lower resolution". 

**Avoider**

Under the `colavoid` attribute, the collision avoider is configured. There are two sets of parameters. 

- First, parameters mentioned in the ISM paper which parameterise the placement of the avoidance waypoints and when certain avoidance phases trigger
- Second, wrappers, which handle the CommonOcean traffic rule calls, are parametrized





## The main python classes

A *scenario* consists of:

- at least one **planning problem** which defines from where to where the vessel has to be guided towards
- **obstacles** (static and moving ones) with which the guided vessel has to avoid collisions with.   

The core part of commonocean-sim is the class `Simulator` which most importantly controls the following attributes:

- ``self.models``
    - Each element in this list represents a guided vessel (a **planning problem**) and are guided by the simulators build-in vessel controller.
    - These are of type ``SurfaceVessel``
- ``self.dynamic_obstacles``
    - The *scenario* also defines **obstacles**. Those which are moving are *dynamic obstacles*. The simulator does not have control over how these object are controlled, as their movement is predefined by the *scenario*. 

The `Simulator` class works together tightly with other components of the simulator which are explained in the following.

- The vessels are steered by the simulators build-in controller. The controller aim is to reach their designated target while avoiding other vessels and dynamic obstacles. 
    - $\Rightarrow$ Hence we need a **controller** and a **collision avoider**
- A simulation run is mostly deterministic, meaning that two simulation runs with identical initial state lead to the same result. This is one of the motivations to accurately create a simulation instance. 
    - $\Rightarrow$ A **simulation factory** creates a simulation instance.
- The initial state of the simulation is defined by a configuration which is e.g. read in by file
    - $\Rightarrow$ An **IO class** is needed
- We should get information about the simulation run:
    - $\Rightarrow$ Classes for **plotting** and real-time **rendering**

 
Here a short description of the important classes:

#### SimulatorFactory:

As explained previously, the simulator has many variables. The `SimulatorFactory` simplifies the instantiation of said `Simulator` instances. 

The `SimulatorFactory` creates a simulator from a CommonOcean scenario. That scenario is either imported from a scenario file or we used a factory-internal preconfigured handcrafted scenario.
The factory creates a `Simulator` instance by calling the VesselFactory, PathGenerator and various other classes for generating objects for the Simulation.


#### Displayer

- Responsible for the simulation visualisation. Primarily based on pyglet which is a wrapper for OpenGL.

#### EventListener

- Is an abstract class for classes that are notified about a state-change in particular: Displayer, CollisionAvoider, CollisionDetector

#### SurfaceVessel

This class represents any kind of modelled surface vessel. It mainly contains:

- `DynamicObstacle`: modelling the current vessel dynamics such as the state (position, velocity, ...) and the shape (relevant for collision detection)
- The ``SurfaceVessel`` has a ``DynamicObstacle`` attribute to increase compatability with commonocean_io. 
- Model: using the `vessel_dynamics` class from commonocean_vessel_models to obtain parameters for different vessl types for point mass model (used with PID control) and yaw-constrained model (for MPC control) 
- Waypoints: representing the path of the vessel as an ordered collection of locations, or waypoints, in the environment

#### VesselFactory:

- Constructs vessels with predefined vessel parameters and its controller

#### PathGenerator:

- Constructs paths for vessels, currently as path is a discrete sequences of waypoints.

#### Controller

The controller of each SurfaceVessel receives the current model state together. From this, the controller then returns a control signal.

Currently, the `SurfaceVessel`s can use an MPC or PID controller.


#### Collision Avoidance:

- Manages the collision avoidance. This encompasses checking whether a collision is possible, delegating the actual collision avoidance to a specific avoider and rebuilding the vessels path.
- The `CollisionAvoidanceManager` manages the collision avoidance:
    - Keeps track of the avoidance phases of an avoidance maneuver
    - Calls (and wraps) the collision encounter detection through the commonocean-rules package
    - Inserts generates waypoints for collision avoidance into the original list of waypoints of a vessel


#### CollisionDetector:

- Detects whether a collision happened. In the event a collision does happen, user-defined functions are executed such as that the Displayer is notified.

#### SimulationIO:

- This class is responsible for importing/exporting scenarios. 

#### Plotter:

- This class plots exhibits of the simulation. These include for example the velocity of every vessel over time.


