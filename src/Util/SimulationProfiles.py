__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

import random
from typing import List, Tuple
from commonocean.scenario.obstacle import DynamicObstacle, StaticObstacle, ObstacleType
from commonocean.scenario.trajectory import Trajectory
from commonocean.prediction.prediction import TrajectoryPrediction
from commonocean.scenario.scenario import Scenario
from commonocean.scenario.state import YPState, YPStateSIM, PMStateSIM, PMState
from random import uniform
from commonroad.geometry.shape import Rectangle, Circle
from Environment.PathGenerator import PathGenerator
from Environment.SurfaceVessel import SurfaceVessel
from Environment.VesselFactory import PMMVesselFactory, SControlledYawCargoVesselFactory, SControlledYawParamVesselFactory


import numpy as np
from Util.Utilities import unzip

"""
Collection of pre-defined scenarios
"""

def initialize_waypoints(direction: int, step_size: int, waypoints: np.ndarray, init_pos: np.ndarray):
    """
    Method for quick initialization of the waypoints
    choice of direction allows for adding values along x and y axes

    :param direction: Integer, either 0, 1, 2, specifying direction
    :param step_size: Step size between generated waypoints
    :param waypoints: Reference for waypoints
    :param init_pos: First position of the waypoints

    """
    if direction == 0:  # values along the x-axes
        waypoints[0] = init_pos
        i = 1
        while i < len(waypoints):
            waypoints[i] = np.array([waypoints[i - 1][0] + step_size, waypoints[i - 1][1]])
            i += 1
        return waypoints
    if direction == 1:  # values along the y-axes
        waypoints[0] = init_pos
        i = 1
        while i < len(waypoints):
            waypoints[i] = np.array([waypoints[i - 1][0], waypoints[i - 1][1] + step_size])
            i += 1
        return waypoints
    if direction == 2:
        waypoints[0] = init_pos
        i = 1
        while i < len(waypoints):
            waypoints[i] = np.array([waypoints[i - 1][0] + step_size, waypoints[i - 1][1] + step_size])
            i += 1
        return waypoints
    else:
        raise ValueError("Wrong arguments for waypoint initialization")

def configure_busy(current_configuration: dict, scenario: Scenario = None)-> Tuple[
    List[SurfaceVessel], List[DynamicObstacle], List, dict]:
    """
    [12] A configuration method for the SimulatorFactory:
    Generates a scenario demonstrating an imminent collision in a head-on scenario.
    The method uses CargoVessel as a vessel type.
    ----
    Sets the class attribute self.models

    :param current_configuration: Configuration profile
    :param scenario: A scenario reference object
    """
    traffic_density = 6
    dt = current_configuration["general_simulator"]["dt"]
    models = np.zeros((traffic_density,), dtype=SurfaceVessel)

    normalshipfactory = SControlledYawParamVesselFactory(dt, current_configuration)  # cargo vessels are used
    normalshipfactory.scenario = scenario

    # ship 1
    ship1_waypoints = np.array([np.array([-1200, -400]),

                                np.array([200, 1200])
                                ])
    init_state_ship1 = YPStateSIM(position=ship1_waypoints[0],
                             velocity=4.2,
                             orientation=np.pi / 4,
                             time_step=0)
    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship1, ship1_waypoints, dt, paramid=1)
    # Add controllers to model
    models[0] = new_model

    # Ship POINT B
    ship1_waypoints = np.array([np.array([200, 1200]),
                                np.array([-1200, -400]),

                                ])
    init_state_ship1 = YPStateSIM(position=ship1_waypoints[0],
                             velocity=5.1,
                             orientation=1.25 * np.pi,
                             acceleration=0.000000000,
                             yaw_rate=0.0,
                             time_step=0)
    # Generate the actual model
    new_model_2 = normalshipfactory.get_vessel(init_state_ship1, ship1_waypoints, dt, paramid=1)
    # Add controllers to model
    models[1] = new_model_2

    ship1_waypoints = np.array([np.array([-2000, 400]),
                                np.array([800, -1400])
                                ])
    init_state_ship1 = YPStateSIM(position=ship1_waypoints[0],
                             velocity=4.5,
                             acceleration=0.000000000,
                             yaw_rate=0.0,
                             orientation=1.7 * np.pi,
                             time_step=0)
    # Generate the actual model
    new_model_3 = normalshipfactory.get_vessel(init_state_ship1, ship1_waypoints, dt, paramid=1)
    # Add controllers to model
    models[2] = new_model_3


    # Ship POINT D

    ship1_waypoints = np.array([np.array([800, -1400]),
                                np.array([-2000, 400])
                                ])
    init_state_ship1 = YPStateSIM(position=ship1_waypoints[0],
                             velocity=7,
                             acceleration=0.000000000,
                             yaw_rate=0.0,
                             orientation=0.7 * np.pi,
                             time_step=0)
    # Generate the actual model
    new_model_4 = normalshipfactory.get_vessel(init_state_ship1, ship1_waypoints, dt, paramid=1)
    # Add controllers to model
    models[3] = new_model_4

# Ship POINT E

    ship1_waypoints = np.array([np.array([-603, 1900]),
                                np.array([-2020, -354])
                                ])
    init_state_ship1 = YPStateSIM(position=ship1_waypoints[0],
                             velocity=5,
                               acceleration=0.000000000,
                               yaw_rate=0.0,
                             orientation=1.2 * np.pi,
                             time_step=0)
    # Generate the actual model
    new_model_5 = normalshipfactory.get_vessel(init_state_ship1, ship1_waypoints, dt, paramid=1)
    # Add controllers to model
    models[4] = new_model_5

    # Ship POINT F

    ship1_waypoints = np.array([np.array([-510, 488]),
                                np.array([-1618, 1957])
                                ])
    init_state_ship1 = YPStateSIM(position=ship1_waypoints[0],
                             velocity=6.2,
                               acceleration=0.000000000,
                               yaw_rate=0.0,
                             orientation=0.7 * np.pi,
                             time_step=0)
    # Generate the actual model
    new_model_6 = normalshipfactory.get_vessel(init_state_ship1, ship1_waypoints, dt, paramid=1)
    # Add controllers to model
    models[5] = new_model_6

    dynObsts = []
    runnerlist = []
    return models ,  dynObsts ,  runnerlist , current_configuration


def configurate_straight_line_with_PMM_PID_controlled(current_configuration: dict, scenario: Scenario = None)-> Tuple[
    List[SurfaceVessel], List[DynamicObstacle], List, dict]:
    """
    [11] A configuration method for the SimulatorFactory:
    Generates a scenario demonstrating a vessel driving on a straight line.
    Another vessel encountering the vessel from the left will perform an avoidance maneuver.
    
    The vessel traveling staight is a PMM model controlled by a PID controller
    The vessel avoiding is a Yaw Rate model controlled by an MPC
    
    The method uses CargoVessel as a vessel type for both vessels.
    ----
    Sets the class attribute self.models

    :param current_configuration: Configuration profile
    :param scenario: A scenario reference object
    """
    
    traffic_density = 2
    dt = current_configuration["general_simulator"]["dt"]
    models = np.zeros((traffic_density,), dtype=SurfaceVessel)

    normalshipfactory = PMMVesselFactory(dt, current_configuration)  # cargo vessels are used
    normalshipfactory.scenario = scenario
    
    # Ship 1:
    # Initial position
    init_state_ship1 = np.array([20, -900])
    ship1_waypoints = np.array([[20, -900],
                                [20, -500],
                                [20, -200],
                                [20, 200],
                                [20, 400],
                                [20, 600],
                                [20, 800],
                                [20, 900]
                                ])

    init_state_ship1 = PMStateSIM(position=init_state_ship1[0:2],
                             velocity=0.0,
                             acceleration=0.000000000,
                             acceleration_y=4.3,
                             time_step=0,
                             velocity_y=0)

    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship1, ship1_waypoints, dt, paramid=2)
    # Add controllers to model

    models[0] = new_model

    # Ship 2
    # Initial position
    
    othernormalshipfactory = SControlledYawParamVesselFactory(dt, current_configuration)  # cargo vessels are used
    othernormalshipfactory.scenario = scenario
    
    init_state_ship2 = np.array([-1100, 0])
    ship2_waypoints = np.array([[-1100, 0],
                                [-900, 0],
                                [-600, 0],
                                [-400, 0],
                                [-100, 0],
                                [100, 0],
                                [200, 0],
                                [400, 0],
                                [600, 0],
                                [800, 0],
                                [1100, 0]])

    init_state_ship2 = PMStateSIM(position=init_state_ship2[0:2],
                             velocity=4.3,
                             acceleration=0.000000000,
                             acceleration_y=0.000000,
                             time_step=0,
                             velocity_y=0)

    # Generate the actual model
    new_model = othernormalshipfactory.get_vessel(init_state_ship2, ship2_waypoints, dt, paramid=1)
    # Add controllers to model
    models[1] = new_model
    
    dynObsts = []
    runnerlist = []
    
    return models, dynObsts, runnerlist, current_configuration
    

def configurate_avoider_crossing_with_dynamic_obs(current_configuration: dict, scenario: Scenario = None) -> Tuple[
    List[SurfaceVessel], List[DynamicObstacle], List, dict]:
    """
    [10] A configuration method for the SimulatorFactory:
    Generates a scenario demonstrating an imminent collision in a head-on scenario.
    The method uses CargoVessel as a vessel type.
    ----
    Sets the class attribute self.models

    :param current_configuration: Configuration profile
    :param scenario: A scenario reference object
    """
    traffic_density = 2
    dt = current_configuration["general_simulator"]["dt"]
    models = np.zeros((traffic_density,), dtype=SurfaceVessel)

    normalshipfactory = SControlledYawParamVesselFactory(dt, current_configuration)  # cargo vessels are used
    normalshipfactory.scenario = scenario
    # Ship 1:
    # Initial position
    init_state_ship1 = np.array([-800, -800])
    ship1_waypoints = np.array([[-800, -800],
                                [-801, -600],
                                [-809, -400],
                                [-790, -100],
                                [-790, 300],
                                [-800, 400],
                                [-800, 600],
                                [-800, 800],
                                [-800, 900],
                                [-800, 1300]])

    init_state_ship1 = YPStateSIM(position=init_state_ship1[0:2],
                             velocity=4.3,
                               acceleration=0.000000000,
                               yaw_rate=0.0,
                             orientation=np.pi / 2,
                             time_step=0)

    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship1, ship1_waypoints, dt, paramid=2)
    # Add controllers to model

    models[0] = new_model

    # Ship 2
    # Initial position
    init_state_ship2 = np.array([100, 0])
    ship2_waypoints = np.array([[100, 0],
                                [0, 0],
                                [-200, 10],
                                [-400, 5],
                                [-800, 15],
                                [-1000, 25],
                                [-1200, 35],
                                [-1400, 95],
                                [-1600, 155],
                                [-1800, 195],
                                [-2000, 245]])

    init_state_ship2 = YPStateSIM(position=init_state_ship2[0:2],
                             velocity=5,
                               acceleration=0.000000000,
                               yaw_rate=0.0,
                             orientation=np.pi + 0.001,
                             time_step=0)

    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship2, ship2_waypoints, dt, paramid=1)
    # Add controllers to model
    models[1] = new_model

    dynObsts = []
    # add dynamic obstacle from (0,1000) t =0 -- orient, v =  -- (-800,500) t=150/170 -- orient, v = -- (-1700,1100) t=400
    dynamic_obstacle_initial_state = YPState(position=np.array([0, 1000]),
                                                  velocity=5,
                                                  orientation=3.1416 + 0.55,
                                                  time_step=0)

    # generate the states for the obstacle for time steps 1 to 100 by assuming constant velocity
    state_list = []
    orientation_k = 3.1416 + 0.55
    for i in range(1, 400):
        if i < 150:
            # compute new position
            new_position = np.array([dynamic_obstacle_initial_state.position[0] - i *5.3, dynamic_obstacle_initial_state.position[1] - i * 3.33])
            # create new state
            new_state = YPState(position=new_position, velocity=5 + ((random.random() * 0.1) -0.05), orientation=3.1416 + 0.55, time_step=i)
        elif 180 > i >= 150:
            # compute new position
            orientation_k = orientation_k - 0.0406
            movement = np.array([np.cos(orientation_k), np.sin(orientation_k)]) * (5 + ((random.random() * 0.2) - 0.1))
            new_position = np.array([state_list[-1].position[0], state_list[-1].position[1]]) + movement

            # create new state
            new_state = YPState(position=new_position, velocity=5 + ((random.random() * 0.2) - 0.1),
                                orientation=orientation_k, time_step=i)
        elif i >= 180:
            # compute new position
            new_position = np.array([state_list[-1].position[0] - 3.6, state_list[-1].position[1] + 2])
            # create new state
            new_state = YPState(position=new_position, velocity=5 + ((random.random() * 0.1) - 0.05),
                              orientation=3.1416 /2 + 0.9, time_step=i)
        # add new state to state_list|
        state_list.append(new_state)

    # create the trajectory of the obstacle, starting at time step 1
    dynamic_obstacle_trajectory = Trajectory(1, state_list)

    # create the prediction using the trajectory and the shape of the obstacle
    dynamic_obstacle_shape = Rectangle(width=60, length=170)
    dynamic_obstacle_prediction = TrajectoryPrediction(dynamic_obstacle_trajectory, dynamic_obstacle_shape)

    # generate the dynamic obstacle according to the specification
    dynamic_obstacle_id = 72
    dynamic_obstacle_type = ObstacleType.MOTORVESSEL
    dynamic_obstacle = DynamicObstacle(dynamic_obstacle_id,
                                       dynamic_obstacle_type,
                                       dynamic_obstacle_shape,
                                       dynamic_obstacle_initial_state,
                                       dynamic_obstacle_prediction)

    # add dynamic obstacle to the scenario
    dynObsts.append(dynamic_obstacle)

    runnerlist = []
    return models, dynObsts, runnerlist, current_configuration

def configurate_more_or_less_straight_line_spline(current_configuration: dict, scenario: Scenario = None):
    """
    [8] A configuration method for the SimulatorFactory:
    Generates a scenario consisting of a straight line.

    ----
    Sets the class attribute self.models
    
    :param current_configuration: Configuration profile
    :param scenario: A scenario referece object
    """
    dt = current_configuration["general_simulator"]["dt"]
    traffic_density = 1

    models = np.zeros((traffic_density,), dtype=SurfaceVessel)

    speedfactory = SControlledYawCargoVesselFactory(dt,current_configuration)
    speedfactory.scenario = scenario

    # Ship 1:
    wps = [[0,0],
            [50,101],
            [100,200],
            [150,300],
            [200,401],
            [258,500],
            [300,600],
            [310,700],
            [330,800]]
    ship1_waypoints = np.array(wps)
    init_state_ship1 = np.array([0,0])
    init_state_ship1 = YPStateSIM(position=init_state_ship1[0:2],
                                        velocity=0,
                                        acceleration=0.000000000,
                                        yaw_rate=0.0,
                                        orientation=1.0271992361144282, #2.4,
                                        time_step=0)
    # Initial waypoints
    
    # Generate the actual model
    new_model_1 = speedfactory.get_vessel(init_state_ship1, ship1_waypoints,  dt)
    #new_model_1.next_waypoint = ship1_waypoints[1]
    #new_model_1.passed_waypoint = ship1_waypoints[0]
    # Add controllers to model
    models[0] = new_model_1

    dynObsts = []
    runnerlist = []
    return models ,  dynObsts ,  runnerlist , current_configuration


def configurate_big_s_shaped(current_configuration: dict, scenario: Scenario = None ):
    """
    [8] A configuration method for the SimulatorFactory:
    Generates a scenario consisting of a straight line.

    ----
    Sets the class attribute self.models

    :param current_configuration: Configuration profile
    :param scenario: A scenario referece object
    """
    dt = current_configuration["general_simulator"]["dt"]
    traffic_density = 1

    models = np.zeros((traffic_density,), dtype=SurfaceVessel)

    speedfactory = SControlledYawCargoVesselFactory(dt,current_configuration)
    speedfactory.scenario = scenario

    # Ship 1:
    wps = [[0,0],
            [50,20],
            [2*100,2*50],
            [2*150,2*100],
            [2*170,2*230],
            [2*150,2*250],
            [4*90,4*270],
            [4*50,4*300],
            [4*-30, 4*310],
            [4*-50,4*399]]
    ship1_waypoints = np.array(wps)
    init_state_ship1 = np.array([0,0])
    init_state_ship1 = YPStateSIM(position=init_state_ship1[0:2],
                                        velocity=0,
                                        acceleration=0.000000000,
                                        yaw_rate=0.0,
                                        orientation=1.0271992361144282, #2.4,
                                        time_step=0)
    # Initial waypoints
    
    # Generate the actual model
    new_model_1 = speedfactory.get_vessel(init_state_ship1, ship1_waypoints,  dt)
    # Add controllers to model
    models[0] = new_model_1

    dynObsts = []
    runnerlist = []
    return models ,  dynObsts ,  runnerlist , current_configuration



def configurate_demo_4(current_configuration: dict, scenario: Scenario = None ) -> Tuple[List[SurfaceVessel] , List[DynamicObstacle], List, dict] :
    """
    Collision test

    ALSO TIME BENCHMARKING

    ----
    Sets the class attribute self.models

    :param current_configuration: Configuration profile
    :param scenario: A scenario referece object
    """
    traffic_density = 2
    # ---------

    dt = current_configuration["general_simulator"]["dt"]

    models = np.zeros((traffic_density,), dtype=SurfaceVessel)
    current_configuration["general_simulator"]["using_collision_avoider"] = True
    normalshipfactory = SControlledYawCargoVesselFactory(dt,current_configuration)
    normalshipfactory.scenario = scenario
    # Ship 1:
    ship1_waypoints = np.array([np.array([2*200,2*300]),
                                np.array([100,230]),
                                np.array([-49,125]),
                                np.array([-199,20]),
                                np.array([-300,50]),
                                np.array([-400,-120]),
                            ])
    
    init_state_ship1 = np.array([2*200,2*300])

    init_state_ship1 = YPStateSIM(position=init_state_ship1[0:2],
                                        velocity=0,
                                        acceleration=0.000000000,
                                        yaw_rate=0.0,
                                        orientation=np.pi*1.2,
                                        time_step=0)
    # Initial waypoints
    
    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship1, ship1_waypoints, dt)
    # Add controllers to model
    
    models[0] = new_model

    ship1_waypoints = np.array([np.array([-400,-50]),
                            np.array([-300,0]),
                            np.array([-200,50]),
                            np.array([-100,100]),
                            np.array([0,150]),
                            np.array([100,200]),
                            np.array([200,250]),
                            np.array([2*200,2*300])
                            ])
    init_state_ship1 = np.array([-400,-50])

    init_state_ship1 = YPStateSIM(position=init_state_ship1[0:2],
                                        velocity=0,
                                        acceleration=0.000000000,
                                        yaw_rate=0.0,
                                        orientation=0,
                                        time_step=0)
    # Initial waypoints
    
    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship1, ship1_waypoints, dt)
    # Add controllers to model
    
    models[1] = new_model


    runner = []

    def testing(sim):
        # time measuring inject
        import matplotlib.pyplot as plt
        print("Controllertime " + str(sim.controllertime))
        print("postprocessingtime " + str(sim.postprocessingtime))
        print("modelsteppingtime " + str(sim.modelsteppingtime))
        print("update_waypointtime " + str(sim.update_waypointtime))
        print("set_current_statetime " + str(sim.set_current_statetime))
        print("correct_statetime " + str(sim.correct_statetime))
        
    runner.append(testing)

    dynObsts = []
    return models ,  dynObsts ,  runner , current_configuration


def configurate_avoider_crossing(current_configuration: dict, scenario: Scenario = None )-> Tuple[List[SurfaceVessel] , List[DynamicObstacle], List, dict] :
    """
    [4] A configuration method for the SimulatorFactory:
    Generates a scenario demonstrating an imminent collision in a head-on scenario.
    The method uses CargoVessel as a vessel type.
    ----
    Sets the class attribute self.models

    :param current_configuration: Configuration profile
    :param scenario: A scenario referece object
    """

    traffic_density = 2
    dt = current_configuration["general_simulator"]["dt"]

    models = np.zeros((traffic_density,), dtype=SurfaceVessel)

    normalshipfactory = SControlledYawCargoVesselFactory(dt,current_configuration)  # cargo vessels are used
    normalshipfactory.scenario = scenario
    # Ship 1:
    # Initial position
    init_state_ship1 = np.array([-800, -800])
    ship1_waypoints = np.array([[-800, -800],
                                [-801, -600],
                                [-809, -400],
                                [-790, -100],
                                [-790, 300],
                                [-800, 400],
                                [-800, 600],
                                [-800, 800],
                                [-800, 900],
                                [-800, 1300]])

    init_state_ship1 = YPStateSIM(position=init_state_ship1[0:2],
                                        velocity=0,
                                        acceleration=0.000000000,
                                        yaw_rate=0.0,
                                        orientation=np.pi/2,
                                        time_step=0)
    
    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship1, ship1_waypoints, dt)
    # Add controllers to model
    
    models[0] = new_model

    # Ship 2
    # Initial position
    init_state_ship2 = np.array([100, 0])
    ship2_waypoints = np.array([[100, 0],
                                [0, 0],
                                [-200, 10],
                                [-400, 5],
                                [-800, 15],
                                [-1000,25],
                                [-1200,35],
                                [-1400,35],
                                [-1600,35],
                                [-1900,35],
                                [-2100,35]])

    init_state_ship2 = YPStateSIM(position=init_state_ship2[0:2],
                                        velocity=0,
                                        acceleration=0.000000000,
                                        yaw_rate=0.0,
                                        orientation=np.pi + 0.001,
                                        time_step=0)

    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship2, ship2_waypoints, dt)
    # Add controllers to model
    models[1] = new_model

    dynObsts = []
    runnerlist = []
    return models ,  dynObsts ,  runnerlist , current_configuration


def configurate_avoider_overtaking(current_configuration: dict, scenario: Scenario = None ) -> Tuple[List[SurfaceVessel] , List[DynamicObstacle], List, dict] :
    """
    [4] A configuration method for the SimulatorFactory:
    Generates a scenario demonstrating an imminent collision in a overtaking scenario.
    The method uses CargoVessel as a vessel type.
    ----
    Sets the class attribute self.models

    :param current_configuration: Configuration profile
    :param scenario: A scenario referece object
    """

    traffic_density = 2
    dt = current_configuration["general_simulator"]["dt"]
    models = np.zeros((traffic_density,), dtype=SurfaceVessel)

    normalshipfactory = SControlledYawParamVesselFactory(dt,current_configuration)  # cargo vessels are used
    normalshipfactory.scenario = scenario
    # Ship 1:
    # Initial position
    init_state_ship1 = np.array([0, 0])
    ship1_waypoints = np.array([[0,0],
                                [10, 100],
                                [13, 200],
                                [14, 300],
                                [19, 400],
                                [22, 600],
                                [22, 700],
                                [22, 800],
                                [22, 900],
                                [22, 1200],
                                [22, 1300]])

    init_state_ship1 = YPStateSIM(position=init_state_ship1[0:2],
                                        velocity=3,
                                        acceleration=0.000000000,
                                        yaw_rate=0.0,
                                        orientation=np.pi/2,
                                        time_step=0)
    
    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship1, ship1_waypoints, dt, paramid=2)
    # Add controllers to model
    
    models[0] = new_model

    # Ship 2
    # Initial position
    init_state_ship2 = np.array([-2, -1090])
    ship2_waypoints = np.array([[-2, -1090],
                                [-2, -490],
                                [-5, -100],
                                [1,300],
                                [-15, 600],
                                [15, 777],
                                [10,1000],
                                [-10,1230],
                                [20,1522],
                                [20,1922]])

    init_state_ship2 = YPStateSIM(position=init_state_ship2[0:2],
                                        velocity=7.5,
                                        acceleration=0.000000000,
                                        yaw_rate=0.0,
                                        orientation=np.pi/2 + 0.01,
                                        time_step=0)

    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship2, ship2_waypoints,dt, paramid=1)
    # Add controllers to model
    models[1] = new_model

    dynObsts = []
    runnerlist = []
    return models ,  dynObsts ,  runnerlist , current_configuration

def configurate_avoider_headon_test_cargo_diagonal(current_configuration: dict, scenario: Scenario = None ) -> Tuple[List[SurfaceVessel] , List[DynamicObstacle], List, dict] :
    """
    [4] A configuration method for the SimulatorFactory:
    Generates a scenario demonstrating an imminent collision in a head-on scenario.
    The method uses CargoVessel as a vessel type.
    ----
    Sets the class attribute self.models

    :param current_configuration: Configuration profile
    :param scenario: A scenario referece object
    """

    traffic_density = 2
    dt = current_configuration["general_simulator"]["dt"]

    models = np.zeros((traffic_density,), dtype=SurfaceVessel)

    normalshipfactory = SControlledYawCargoVesselFactory(dt,current_configuration)  # cargo vessels are used
    normalshipfactory.scenario = scenario
    # Ship 1:
    ship1_waypoints = np.zeros((18, 2))
    # Initial position
    init_state_ship1 = np.array([-800, -800])
    ship1_waypoints = initialize_waypoints(2, 100, ship1_waypoints, init_state_ship1)
    for i in range(len(ship1_waypoints)):
        ship1_waypoints[i][1] += i

    init_state_ship1 = YPStateSIM(position=init_state_ship1[0:2],
                                        velocity=7.0,
                                        acceleration=0.000000000,
                                        yaw_rate=0.0,
                                        orientation=np.pi/4,
                                        time_step=0)
    
    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship1, ship1_waypoints, dt)
    # Add controllers to model
    
    models[0] = new_model

    # Ship 2
    ship2_waypoints = np.zeros((15, 2))
    # Initial position
    init_state_ship2 = np.array([800, 800])
    ship2_waypoints = initialize_waypoints(2, -100, ship2_waypoints, init_state_ship2)

    init_state_ship2 = YPStateSIM(position=init_state_ship2[0:2],
                                        velocity=4.5,
                                        acceleration=0.000000000,
                                        yaw_rate=0.0,
                                        orientation=1.3*np.pi + 0.001,
                                        time_step=0)

    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship2, ship2_waypoints, dt)
    # Add controllers to model
    models[1] = new_model

    dynObsts = []
    runnerlist = []
    return models ,  dynObsts ,  runnerlist , current_configuration


def configurate_avoider_headon_variational_test_mpc_guided(current_configuration: dict, scenario: Scenario = None , headon_second_angle = 0.0) -> Tuple[List[SurfaceVessel] , List[DynamicObstacle], List, dict] :
    """
    [4] A configuration method for the SimulatorFactory:
    Generates a scenario demonstrating an imminent collision in a head-on scenario.
    The method uses CargoVessel as a vessel type.
    ----
    Sets the class attribute self.models

    :param headon_second_angle: The angle in float for the encounter angle. 0.0 means that the vessels collide exactly frontal.
    :param current_configuration: Configuration profile
    :param scenario: A scenario referece object
    """

    traffic_density = 2
    dt = current_configuration["general_simulator"]["dt"]

    angle = 0.0  # -0.6 #-0.8
    second_angle = headon_second_angle
    second_angle = 3.141 - second_angle # 0.05
    init_state_ship1 = np.array([-1000, 600])
    initial_position = init_state_ship1
    target_position = np.array([5000, 20])
    difference_vector = np.array(target_position - initial_position)

    constructed_center_point = (difference_vector / 2.0) + initial_position
    vector_to_end_point = target_position - constructed_center_point

    c, s = np.cos(angle), np.sin(angle)
    R = np.array(((c, -s), (s, c)))
    rotated_vector_to_end_point = np.matmul(R, vector_to_end_point)

    new_end_point = constructed_center_point + rotated_vector_to_end_point
    new_starting_point = constructed_center_point - rotated_vector_to_end_point
    difference_new_points = new_end_point - new_starting_point

    vecs = difference_new_points / 4.0
    waypoints_for_first_vessel = []
    for i in range(5):
        waypoints_for_first_vessel.append(new_starting_point + vecs * i)
    waypoints_for_first_vessel = np.array(waypoints_for_first_vessel)
    # scale(rotated_difference_vector, ) no need to scale it

    # ----------
    models = np.zeros((traffic_density,), dtype=SurfaceVessel)

    normalshipfactory = SControlledYawCargoVesselFactory(dt,current_configuration)  # cargo vessels are used
    normalshipfactory.scenario = scenario
    # Ship 1:  (will be substituted by the RL vessel)
    # Initial position
    init_state_ship1 = YPStateSIM(position=new_starting_point,
                                        velocity=0,
                                        acceleration=0.000000000,
                                        yaw_rate=0.0,
                                        orientation=np.pi + second_angle,
                                        time_step=0)
    
    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship1, waypoints_for_first_vessel,
                                                dt)
    models[0] = new_model

    # Ship 2 ------------------------

    # constructed_center_point[0] -= 200
    c, s = np.cos(second_angle), np.sin(second_angle)
    R = np.array(((c, -s), (s, c)))
    rotated_vector_to_end_point = np.matmul(R, vector_to_end_point)
    new_end_point = constructed_center_point + rotated_vector_to_end_point
    new_starting_point = constructed_center_point - rotated_vector_to_end_point
    difference_new_points = new_end_point - new_starting_point

    vecs = difference_new_points / 4.0
    waypoints_for_second_vessel = []
    for i in range(5):
        waypoints_for_second_vessel.append(new_starting_point + vecs * i)
    waypoints_for_second_vessel = np.array(waypoints_for_second_vessel)

    # Initial position
    init_state_ship2 = YPStateSIM(position=new_starting_point,
                                        velocity=0,
                                        acceleration=0.000000000,
                                        yaw_rate=0.0,
                                        orientation=np.pi + 0.001,
                                        time_step=0)

    # Generate the actual model
    new_model = normalshipfactory.get_vessel(init_state_ship2, waypoints_for_second_vessel, dt)
    # Add controllers to model
    models[1] = new_model

    dynObsts = []
    runnerlist = []
    return models ,  dynObsts ,  runnerlist , current_configuration



def configurate_random_scenario(current_configuration: dict, scenario: Scenario = None ) -> Tuple[List[SurfaceVessel] , List[DynamicObstacle], List, dict] :
    """
    A configuration method for the SimulatorFactory:
    [1] Generates random scenario with traffic_density vessels.
    The passed configuration dictionary may be changed: The width_m and height_m will be changed
    to meet the dimensions of the randomly generated scenario.


    :param current_configuration: Configuration profile
    :param scenario: A scenario referece object
    """
    
    dt = current_configuration["general_simulator"]["dt"]
    width_m = current_configuration["general_simulator"]["width_m"]
    height_m = current_configuration["general_simulator"]["height_m"]
    max_x = []
    max_y = []
    traffic_density = 1
    
    normalshipfactory = SControlledYawCargoVesselFactory(dt, current_configuration)
    normalshipfactory.scenario = scenario
    models = np.zeros((traffic_density,), dtype=SurfaceVessel)

    pathgen = PathGenerator(None, [], width_m, height_m)

    for i in range(traffic_density):  # Vessel positions and paths set up
        init_state = generate_random_init_state(height_m, width_m)
        
        waypoints = pathgen.generate_smooth_waypoints(init_state[0:2])  # Smooth waypoints generated
        unzipped_wps = unzip(waypoints)
        max_x.append(np.amax(np.absolute(np.array(unzipped_wps[0]).ravel())))
        max_y.append(np.amax(np.absolute(np.array(unzipped_wps[1]).ravel())))

        init_state = YPStateSIM(position=init_state[0:2], velocity=5, orientation=0.0, time_step=0, acceleration=0.0,yaw_rate=0.0)
        new_model = normalshipfactory.get_vessel(init_state, waypoints, dt)

        models[i] = new_model

    max_y, max_x = max(max_y), max(max_x)
    height_m = max_y * 2
    if max_y > max_x:
        width_m = height_m * 3 / 2  # uphold ratio
    else:
        width_m = max_x * 2
        height_m = width_m * 2 / 3  # uphold ratio
    # Buffer so waypoints are not on the scenario edge
    width_m += 60
    height_m += 40
    models = models

    current_configuration["general_simulator"]["height_m"] = height_m
    current_configuration["general_simulator"]["width_m"] = width_m

    dynObsts = []
    runnerlist = []
    return models ,  dynObsts ,  runnerlist , current_configuration

def generate_random_init_state(height_m: float, width_m: float) -> np.ndarray:
    """
    Returns a random initial state for some vessel    
    :return: Random initial state for some vessel
    """
    init_state = [uniform(-height_m * 9.0, height_m * 9.0),
                    uniform(-width_m * 9.0, width_m * 9.0), uniform(-np.pi, np.pi), 0, 0, 0]
    return np.array(init_state)


