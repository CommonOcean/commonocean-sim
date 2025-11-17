__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

import time as time_lib
from typing import List

import numpy as np
from Environment.SurfaceVessel import SurfaceVessel
from Simulator.EventListener import EventListener
from commonocean.scenario.obstacle import DynamicObstacle, StaticObstacle, Obstacle
import commonroad_dc.pycrcc as pycrcc
from commonocean_dc.collision.collision_detection.pycrcc_collision_dispatch import create_collision_object


def create_dc_object(vessel: SurfaceVessel):
    """
    Takes a SurfaceVessel as input and creates a pycrcc collision-object, which is then used for collision detection
    :param vessel: The vessel to be converted
    """
    return create_collision_object(vessel.dynamic_obstacle)


class CollisionDetector(EventListener):
    """
    This class is an EventListener.
    Class to detect any collisions in scenario between SurfaceVessel objects and Obstacles
    """

    def __init__(self, vehicles: List[SurfaceVessel], obstacles: List[Obstacle]):
        """
        Class constructor
        :param vehicles: Array of vehicles whose collisions are tracked
        :param obstacles: Array of static obstacles
        """
        super().__init__(vehicles)
        self.obstacles = obstacles   # Static obstacles: Collisions with SurfaceVessels will be checked
        assert obstacles == [] or \
               len(obstacles) == 0 or \
               (len(obstacles) > 0 and isinstance(obstacles[0], StaticObstacle)), \
            "Passed obstacles array should be StaticObstacle or []"
        #self.models = vehicles # Array of SurfaceVessels
        self.models = vehicles
        self.collision_occurred = False   # Flag if collision has occurred
        self.colliding_vehicles = []  # List of all vehicle names currently colliding with other vehicles
        self.colliding_veh_obst = []  # List of all vehicle names currently colliding with static obstacles
        self.displayer = None   # Displayer reference
        self.total_coldet_time = 0   # Benchmarking
        self.collision_methods = []   # Methods which are executed if a collision occurs
        self.dynamic_obstacles = []   # Dynamic obstacles against which the SurfaceVessels are also checked with.
        self.verbose = False
        self.sim = None

    def state_change(self, time: float):
        """
        Interface to simulator class that informs the CollisionDetector object of any change in models' states.
        In this implementation, checks if any collisions occurred between vessels
        or between some vessel and a static obstacle
        :param time: Simulation time   # TODO: time parameter might not be used in the future
        """
        start_time = time_lib.time_ns()
        self.collision_occurred = False
        self.colliding_vehicles = []
        self.colliding_veh_obst = []

        self.check_global_collision()
        self.total_coldet_time += (time_lib.time_ns() - start_time)

    def remove_vessel(self, vessel_id: int):
        """
        Remove vessel from the control of the CollisionDetector
        :param vessel_id: The vessel id of the vessel to be removed
        """
        for idx, model in enumerate(self.models):
            if model.id == vessel_id:
                import numpy as np
                new_models = np.concatenate((self.models[:idx], self.models[:idx+1]))
                self.models = new_models
                break

    def do_collision_actions(self, vehicle: SurfaceVessel, other_object):
        """
        Performs an action specified by the SimulatorFactory in case of a collision.

        :param vehicle: A SurfaceVessel object
        :param other_object: Another vessel/object. Type is either SurfaceVessel or DynamicObstacle or StaticObstacle
        """
        if self.displayer:
            if vehicle:
                self.displayer.vessel_collision(vehicle)
            if other_object:
                self.displayer.vessel_collision(other_object)
        for col_method in self.collision_methods:
            col_method(vehicle, other_object, self.sim)
        if self.verbose:
            print("SIM: Collision detected!")

    def check_global_collision(self):
        """
        Checks if any collision occurred
        """

        for vehicle in self.models:
            object_A = create_dc_object(vehicle)
            
            # checking other SurfaceVessels
            for other in self.models:
                if vehicle is not other:
                    notacceptdist = 1.1 * (vehicle.parameters.l/2 + other.parameters.l/2)
                    object_B = create_dc_object(other)
                    cc = pycrcc.CollisionChecker()
                    cc.add_collision_object(object_A)
                    if cc.collide(object_B) and np.linalg.norm(vehicle.position-other.position,2) < notacceptdist:
                        self.do_collision_actions(vehicle, other)

            # checking other StaticObstacles
            for obstacle in self.obstacles:
                object_B = create_collision_object(obstacle)
                cc = pycrcc.CollisionChecker()
                cc.add_collision_object(object_A)
                if cc.collide(object_B):
                    self.do_collision_actions(vehicle, None)

            # checking DynamicObstacles
            for obstacle in self.dynamic_obstacles:
                object_B = create_collision_object(obstacle)
                cc = pycrcc.CollisionChecker()
                cc.add_collision_object(object_A)
                if cc.collide(object_B):
                    self.do_collision_actions(vehicle, obstacle)


    def add_displayer_link(self, displayer: EventListener):
        """
        Adds a link to the displayer.
        This enables the CollisionDetector to communicate with the Displayer eventlistener,
        Otherwise data would first have to get relayed to the simulator and then back down to the Displayer eventlistener

        :param displayer: Reference to the displayer
        """
        self.displayer = displayer

    def equals(self, coldet):
        if isinstance(coldet, CollisionDetector):
            if self.collision_occurred == coldet.collision_occurred:
                return True
        return False
