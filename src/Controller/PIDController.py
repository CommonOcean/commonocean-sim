__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

import copy
import math
from typing import List

from Util.MPCEdgeCaseHandling import check_edge_cases
import numpy as np
from Util.mpc_stepper import generate_stepper_lambda
from Environment.SurfaceVessel import SurfaceVessel
from Controller.VesselController import VesselController
from Util.Geometry import minkowski_distance, project_onto_waypoints
from Util.Geometry import dist
from Util.Utilities import attr_deep_compare, issue_warning
from commonocean.scenario.state import State
from simple_pid import PID
from Util.GuidanceAlgorithms import LOSGuidance

class MinimalPIDController(VesselController):
    """
    Controller using a PIDs for cross track error to steer a vessel along a waypoint path.
    With this controller the vessel is accelerated up to its nominal speed.
    While and especially after that, the cross-track error is regulated with a PID.

    """

    def __init__(self, vessel: SurfaceVessel, dt):
        """
        Contructor for controller

        :param vessel: The SurfaceVessel
        :param dt: The timestep delta t of the simulation step
        """

        super().__init__(vessel)
        
        # Essentials:
        self.dt = dt        # used system dt
        self.sim = None     # reference to simulator instance
        self.stepped = 0    # counter for control calls

        self.pid_for_y = PID(0.001, 0, 0)
        self.pid_for_y.sample_time = 0
        self.pid_for_y.setpoint = 0.0
        self.pid_for_x = PID(0.001, 0, 0)
        self.pid_for_x.sample_time = 0
        self.pid_for_x.setpoint = 0
        self.pid_for_y_speed = PID(1,1,1)
        self.pid_for_y_speed.setpoint = vessel.parameters.v_max * 0.7
        
        self.cross_track_error = []
        self.signal_tracker = []

        self.guidance_reference = LOSGuidance(vessel, 200)
        
        
        self.params = {
            "pid_for_y": {  # alongtrack
                "Kp": 0.5 * 0.6,
                "Ki": 0,
                "Kd": 5.5
            },
            "pid_for_x": {  # cross track
                "Kp": 0.03,
                "Ki": 0.001,
                "Kd": 1.5
            },
            "pid_for_y_speed": {
                "Kp": 1.0,
                "Ki": 0.5,
                "Kd": 0.5
            }
        }
        self.set_pid_configuration(self.params)

    def initialise(self):
        pass
    
    def set_pid_configuration(self, params):
        self.pid_for_y.Kd = params["pid_for_y"]["Kd"]
        self.pid_for_y.Ki = params["pid_for_y"]["Ki"]
        self.pid_for_y.Kp = params["pid_for_y"]["Kp"]

        self.pid_for_x.Kp = params["pid_for_x"]["Kp"]
        self.pid_for_x.Ki = params["pid_for_x"]["Ki"]
        self.pid_for_x.Kd = params["pid_for_x"]["Kd"]
        self.pid_for_y.output_limits = (-.2, .2)
        self.pid_for_x.output_limits = (-1, 1)
        
        max_acc = self.controlled_vessel.parameters.a_max
        self.pid_for_y.output_limits = (-max_acc*1.5, max_acc*1.5)
        self.pid_for_x.output_limits = (-max_acc * 1, max_acc * 1)

    def update_after_waypoint(self):
        pass

    def reset_pid(self):
        self.pid_for_y.reset()
        self.pid_for_x._integral = 0
        
    def track_control_data(self, output: np.ndarray):
        """
        Tracks the control signal and cross-error over time.

        :param output: Signal to track
        """

        # Tracking (the absolute value of the) control signal

        self.signal_tracker.append(np.copy(output))

        # Point PR orthogonal (closest) on the waypoint path
        projected_current_position , _ =  project_onto_waypoints(self.controlled_vessel.position,
                                                            self.controlled_vessel.waypoints[self.controlled_vessel.next_waypoint_index-1], 
                                                            self.controlled_vessel.next_waypoint,
                                                            None)
        # Distance of point PR to the current position of the vessel = Cross error distance of the vessel to its reference path
        cross_distance = dist(projected_current_position, self.controlled_vessel.position)

        self.cross_track_error.append(cross_distance)

    def control_input(self, target_state: np.array, current_state: State):
        """
        Control with integrating desired heading
        :param current_state: The state the vessel is currently
        :param target_state: The target position
        :return: An acceleration control signal
        """
        scale = lambda v, f: (v / np.linalg.norm(v)) * f

        position_error, current_heading, waypoint_vec = \
            self.guidance_reference.calculate_general_desired_heading_without_LA_with_vec(target_state)

        self.pid_for_x.setpoint = 0
        acc_x = self.pid_for_x(position_error[1], dt=self.dt)

        vel_along_path = np.dot(scale(waypoint_vec, 1), self.controlled_vessel.get_global_velocity_vector())
        difference = np.abs(vel_along_path - self.controlled_vessel.parameters.v_max)

        # We calculate the difference between the maximum velocity and the current along-track velocity
        if difference > 0.4*self.controlled_vessel.parameters.v_max:
            # The difference is more than 40%
            # We allocate 80% of the acceleration to the along-track signal and the remaining part to the
            # PID output of the cross-track acceleration
            max_acc = self.controlled_vessel.parameters.a_max
            if position_error[0] < 0:
                acc_y = 0.8 * max_acc
            else:
                acc_y = -0.8 * max_acc
            acc_y_p = math.pow(acc_y,2)
            acc_x_p = math.pow(acc_x,2)
            powersum = acc_x_p + acc_y_p
            total = math.sqrt(powersum)
            if total > max_acc:
                remaining_acc = math.sqrt(math.pow(max_acc,2) - acc_y_p)
                acc_x = remaining_acc if acc_x > 0 else -remaining_acc
            else:
                pass

        elif difference > 0.2*self.controlled_vessel.parameters.v_max:
            # The difference is less then 40%. 20% of signal output is allocated along-track acceleration
            max_acc = self.controlled_vessel.parameters.a_max
            if position_error[0] < 0:
                acc_y = 0.2 * max_acc
            else:
                acc_y = -0.2 * max_acc
            acc_y_p = math.pow(acc_y, 2)
            acc_x_p = math.pow(acc_x, 2)
            powersum = acc_x_p + acc_y_p
            total = math.sqrt(powersum)
            if total > max_acc:
                remaining_acc = math.sqrt(math.pow(max_acc, 2) - acc_y_p)
                acc_x = remaining_acc if acc_x > 0 else -remaining_acc
            else:
                pass

        elif (difference < 0.2 * self.controlled_vessel.parameters.v_max) and \
                (difference > 0.05 * self.controlled_vessel.parameters.v_max):
            # The cross-track acceleration is fed into the output signal first. The remaining acceleration
            # is used for additional along-track acceleration.
            max_acc = self.controlled_vessel.parameters.a_max
            acc_x_p = math.pow(acc_x, 2)
            remaining_acc = math.sqrt(math.pow(max_acc, 2) - acc_x_p)

            if position_error[0] < 0:
                acc_y = remaining_acc
            else:
                acc_y = -remaining_acc
        else:
            acc_y = 0

        rotating_matrix = np.array([[np.cos(current_heading), - np.sin(current_heading)],
                                    [np.sin(current_heading), np.cos(current_heading)]
                                    ])

        acceleration_array = np.array([acc_y, acc_x])
        acceleration_array = np.matmul(rotating_matrix, acceleration_array)
        
                
        self.track_control_data(acceleration_array)

        
        return acceleration_array

    def equals(self, controller):
        
        return True