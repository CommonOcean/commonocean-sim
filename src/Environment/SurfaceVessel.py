__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

import copy
import math
from typing import List

import numpy as np
from Util.Geometry import dist, get_vector_from_orientation, is_b_behind_a
from commonocean.common.solution import VesselModel
from commonocean.scenario.trajectory import Trajectory
from commonocean.prediction.prediction import TrajectoryPrediction
from commonocean.scenario.state import YPStateSIM, PMStateSIM, State
from commonroad.common.util import make_valid_orientation
from vesselmodels.utils.input_constraints import velocity_constraints

from Util.Utilities import attr_deep_compare
from commonocean.scenario.obstacle import DynamicObstacle


def in_behind_corridor(currentposition: np.ndarray,
                       last_wp: np.ndarray,
                       wp_to_reach: np.ndarray,
                       wp_to_reach_after: np.ndarray) -> bool:
    """
    Checks if the vessel has 'passed' the waypoint.

    Given wpi, wpi+1, wpi+2 and wpi+1 is the target waypoint of the vessel.
    The orthogonal of (wpi - wpi+1) at wpi+1 is now denoted as line (a)
    The orthogonal of (wpi+1 - wpi+2) at wpi+1 is now denoted at line (b)

    The waypoint is passed if
        - the vessel is passed_waypoint_dist_thrshold close to the next waypoint
        - and if the vessel passes (a) or (b)

    :param currentposition: Current vessel position of the to be tested vessel
    :param last_wp: The waypoint the tested vessel just passed
    :param wp_to_reach: Target waypoint
    :param wp_to_reach_after: The waypoint after the target waypoint.
    :return: bool whether the vessel is behind the waypoint
    """

    # Checking condition (a)
    condition_a = not (is_b_behind_a(wp_to_reach, currentposition,  (wp_to_reach-last_wp) ) )
    # Checking condition (b)
    condition_b = not (is_b_behind_a(wp_to_reach, currentposition, (wp_to_reach_after-wp_to_reach))  )

    return condition_a or condition_b


class SurfaceVessel:
    """
    Class represents a general surface marine vessel entity.
    """

    @property
    def id(self) -> int:
        """
        Return the id of this vessel.
        Each vessel is guaranteed a unique id.

        :return: Id of SurfaceVessel instance
        """
        return self._id

    @id.setter
    def id(self, identity):
        """
        Set id manually
        :param identity:
        :return:
        """
        self._id = identity

    @property
    def state(self) -> State:
        """
        Returns the vessel state, which includes some combination of positions, orientations, linear velocities and
        angular velocities)
        Beware that velocity and velocity_y from the State attribute are fixed to the global frame.

        :return: Numpy array of vessel state variables
        """
        return self._state

    @property
    def velocity(self) -> float:
        """
        Returns the vessels total velocity:
        Beware that velocity and velocity_y from the PMState attribute are fixed to the global frame.
        :return: Absolute velocity
        """

        if self.vessel_dynamics.vessel_model == VesselModel.PM:

            return np.linalg.norm(np.array([self.state.velocity, self.state.velocity_y]))
        else:
            # Yaw rate model
            return self.state.velocity

    @property
    def orientation(self) -> float:
        """
        Returns the vessel's orientation:
        Computed from velocity and velocity_yfor the PM model.
        :return: Absolute velocity
        """

        if self.vessel_dynamics.vessel_model == VesselModel.PM:

            return make_valid_orientation(np.arctan2(self.state.velocity_y, self.state.velocity))
        else:
            # Yaw rate model
            return self.state.orientation


    def get_global_velocity_vector(self) -> np.ndarray:
        """
        :return: Global-fixed 2D velocity vector
        """
        angle = self.state.orientation
        rotating_matrix = np.array([[np.cos(angle), - np.sin(angle)],
                        [np.sin(angle), np.cos(angle)]
                        ], dtype=float)
        vector = np.matmul(rotating_matrix, np.array([self.state.velocity, 0]) , dtype=float)
        return vector

    def get_state_list(self) -> List:
        """
        :return: The list of currently saved states the simulator was tasked to store.
        """
        return self._state_list 

    def get_state_list_for_saving(self) -> List:
        """
        Similar to get_state_list(), this method returns a list of saved states. 
        In this method, it is guaranteed, that the returned list can be used to create a commonocean Trajectory object. 
        :return: The list of currently saved states for trajectory object
        """

        return self._state_list_for_saving

    def add_state_to_list(self, new_state: State):
        """
        Adds a new state to the state list of states that is added to a TrajectoryPrediction at the end of the Simulation
        :param new_state: A state to add to the statelist
        """
        self._state_list_for_saving.append(new_state)

    def set_current_state(self, new_state: State):
        """
        Updates the current state
        :param new_state: The current state for the vessel model to take.
        """
        self._state = new_state
        self.dynamic_obstacle.initial_state = new_state  # TODO: RL integration: is the dynobst of the surfacevessel being asked by its init state or now (newly) by its t state
        self._state_list.append(new_state) 
        self.add_state_to_list(new_state) 

    @property
    def position(self) -> np.ndarray:
        """
        Specifically returns vessel position. Depending on vessel model, might be an x any y position only,
        or x, y and z.
        :return: Numpy array of vessel position
        """
        return self._state.position

    @property
    def maximum_yaw_rate(self) -> float:
        """
        Returns the maximum yaw rate
        """
        return self.parameters.w_max

    @property
    def heading(self) -> float:
        """
        Returns the heading as defined by the vessel model: The current rotational position of the vessel.
        (meaning the direction the vessel is pointing to)
        :return: Vessel heading
        """

        # Note that heading = 0 means that we are to the right
        # pi/2 : up
        # pi : left
        # 1.5pi : down
        if self.vessel_dynamics.vessel_model == VesselModel.PM:

            return make_valid_orientation(np.arctan2(self.state.velocity_y, self.state.velocity))
        else:
            # Yaw rate model
            return self._state.orientation


    @property
    def state_traj(self) -> List[State]:
        """
        Returns a list of all the states embodied by the vessel over the whole duration of the simulation
         :return: State trajectory
        """
        return self._state_traj

    def __str__(self) -> str:
        return "SurfaceVessel" + str(self.vessel_name) + "_ID" + str(self._id)

    def __repr__(self):
        return str(self.vessel_name) + "_ID" + str(self._id)

    def __init__(self, dynamic_obstacle: DynamicObstacle, vessel_dynamics, vessel_id, dt):
        """
        Constructor for creating a SurfaceVessel. This constructor is designed to be called only by a VesselFactory

        :param dynamic_obstacle: An object of type DynamicObstacle
        :param vessel_dynamics: A VehicleModel instance
        :param vessel_id: A unique identifier for this vessel
        :param dt: Delta t
        """

        self.vessel_name = "V"  # Vessel name
        self._id = vessel_id  # Unique id
        self._vessel_dynamics = vessel_dynamics  # VesselDynamics object
        self.dynamic_obstacle = dynamic_obstacle  # DynamicObstacle object
        self.init_state = self.dynamic_obstacle.initial_state  # The initial state take from the initial state of
        # the DynamicObstacle
        self.parameters = self._vessel_dynamics.parameters  # Vessel parameters such as width
        self.jerk_bounds = np.array([0.5, 0.5]) # Jerk bounds in case a more complex model is used.
        self.controller = None  # A reference to the controller by which the vessel is controlled by
        self._state = dynamic_obstacle.initial_state  # The current state of the vessel

        # Fixing missing attributes
        attributes = self._state.attributes
        if 'time_step' not in attributes:
            self._state.time_step = 0

        # Waypoints
        self._state_list = [self._state]  # Recorded states
        self._state_list_for_saving = []  # Recorded states in an exporting format
        self._state_traj = None
        self.set_current_state(self._state)
        self.waypoints = None  # Holds the path of a vessel as an array of waypoints, initially set to no path
        self.passed_waypoint = None  # Holds the target waypoint of a vessel, initially set to no target
        self.next_waypoint = None  # Holds the upcoming target waypoint of a vessel, initially set to no next target
        self.next_waypoint_index = 0  # Holds the index of the current target waypoint
        self.waypoint_acceptance_radius = self.parameters.l  # Holds the distance, in meters, that a vessel has to hold from its target waypoint in order to move onto the next waypoint
        self.final_waypoint_finished_radius = self.parameters.l/2 # Holds the distance, in meters, that a vessel has to hold from its last waypoint in order to terminate its run
        self.passed_waypoint_dist_thrshold = None  # The vessel has officially reached the waypoint if it has gone past it by passed_waypoint_dist_thrshold
        self.waypoints_have_been_set = False # Flag; waypoints have been set (are not allowed to be set again)
        
        
        self.dt = dt  # Delta t
        self.last_input = None  # The previous input applied to the vessel model
        self.displayer = None  # A reference to the Displayer model
        self._journey_finished = False  # Tracks whether the final waypoint of the vessel has been reached
        self.reference_to_collisionstate = None  # A reference to the corresponding CollisionState of the CollisionAvoiderManager
        self.is_removed = False  # Flag if the vessel was removed from control by the Simulator-class
        self.verbose = False
        self.constraint_veloc = True
        self._set_rescale_factors(initial=True)
        self.current_configuration = None       # Reference to the configuration dictionary


    def deep_copy(self) -> bool:
        """
        Returns an equivalent vessel object of this vessel object 
        :return: Equivalent of self
        """
        
        controller = self.controller
        copy_controller = None
        self.controller = None
        ret = copy.deepcopy(self)
        if controller:
            controller.controlled_vessel = None
            copy_controller = controller.deep_copy()
            controller.controlled_vessel = self
            copy_controller.controlled_vessel = ret
            copy_controller.initialise()

        ret.controller = copy_controller
        self.controller = controller
        self.controller.controlled_vessel = self

        return ret

    @property
    def vessel_dynamics(self):
        return self._vessel_dynamics

    @property
    def vessel_parameters(self):
        """
        Returns the vessel parameters
        :return:
        """
        return self.parameters

    def _set_rescale_factors(self, initial=False):
        """
        Post-process input for the models, so that they satisfy model parameter constraints"""
        a_max = self.parameters.a_max
        # rescale factors for PM model
        if self.vessel_dynamics.vessel_model == VesselModel.PM:
            self._rescale_factor = np.array([a_max, a_max], dtype=float)
            self._rescale_bias = 0.0
        # rescale factors for YP model
        elif self.vessel_dynamics.vessel_model == VesselModel.YP:
            if not initial:
                yaw_rate_max = self.parameters.w_dot_max = np.abs(
                    self.parameters.a_max / (self.state.velocity + 1e-6))
                yaw_rate_min = self.parameters.w_dot_min = -self.parameters.w_dot_max
            else:
                yaw_rate_max = -2.
                yaw_rate_min = 2.
            self._rescale_factor = np.array([a_max, (yaw_rate_max - yaw_rate_min) / 2.0])
            self._rescale_bias = np.array([0.0, (yaw_rate_max + yaw_rate_min) / 2.0])
        else:
            raise ValueError("Unsupported vessel model")

    def post_process_signal(self, action: np.ndarray) -> np.ndarray:
        """Post-process signal such that the signal satifies constraints.
        
        :param action: The action to be constraint
        :returns: A constraint action
        """
        try:
            if self.constraint_veloc:
                if self.vessel_dynamics.vessel_model == VesselModel.PM:
                    
                    # Constraining the total acceleration vector length
                    absolute_acc = action[0] ** 2 + action[1] ** 2
                    if absolute_acc > self.parameters.a_max ** 2:
                        rescale_factor = (self.parameters.a_max - 1e-6) / (np.sqrt(absolute_acc) + 1e-10)
                        # rescale the acceleration to satisfy friction circle constraint
                        action[0] *= rescale_factor
                        action[1] *= rescale_factor
                        
                elif self.vessel_dynamics.vessel_model == VesselModel.YP:
                    if action[0] > self.parameters.a_max:
                        action[0] =  self.parameters.a_max
                    elif action[0] < -self.parameters.a_max:
                        action[0] = -self.parameters.a_max
                    pass
            else:
                pass
        except Exception as e:
            print("Failed to post process action "+str(action)) # TODO: decide on a response
        return action


    def get_new_state(self, action: np.ndarray) -> State:
        """
        Generates the next state for a given action.

        :params action: Numpy array of control signal. The format is [a_n , w] = [acceleration , change in yaw]
        :return: next state of vehicle
        """

        ### Correcting input
        current_state = self.state
        u_input = action


        ### Creating the x_current state
        if self.vessel_dynamics.vessel_model == VesselModel.YP:
            x_current = np.array([
                current_state.position[0],
                current_state.position[1],
                current_state.orientation,
                current_state.velocity,
            ], dtype='float64')
            
        elif self.vessel_dynamics.vessel_model == VesselModel.PM:
            velvector = get_vector_from_orientation(self.state.orientation)*self.state.velocity
            x_current = np.array([
                    current_state.position[0],
                    current_state.position[1],
                    velvector[0],
                    velvector[1],
                ], dtype='float64')
        else:
            raise ValueError("Vessel model not implemented")
        
        
        ### Performing the model stepping
        x_current = np.array(x_current, dtype='float64')
        u_input_np = np.array(u_input, dtype='float64')
        x_current_new = self._vessel_dynamics.forward_simulation(x_current, u_input_np, self.dt, throw=True)

        if self.vessel_dynamics.vessel_model == VesselModel.PM:
            kwarg = {
                "position": np.array([x_current_new[0], x_current_new[1]], dtype='float64'),
                #"orientation": make_valid_orientation(np.arctan2(x_current_new[3], x_current_new[2])), # make_valid_orientation(x_current_new[2]),
                "velocity": x_current_new[2],
                "velocity_y": x_current_new[3],
                "acceleration": u_input[0],
                "acceleration_y": u_input[1],
                "time_step": current_state.time_step + 1,
            }
            state = PMStateSIM(**kwarg)
        elif self.vessel_dynamics.vessel_model == VesselModel.YP:
            kwarg = {
                "position": np.array([x_current_new[0], x_current_new[1]], dtype='float64'),
                "orientation": make_valid_orientation(x_current_new[2]),
                "velocity": x_current_new[3],
                "acceleration": u_input[0],
                "yaw_rate": u_input[1],
                "time_step": current_state.time_step + 1,
            }
            state = YPStateSIM(**kwarg)
        else:
            raise ValueError("Vessel model not implemented")

        return state

    def correct_state(self, state: State) -> State:
        """
        Manipulate the state such that it conforms to vessel dynamic constraints.
        :param state: The state which is corrected.
        :returns: Check if the model had to be altered: True if it had to be altered, False otherwise
        """
        new_state = state
        altered = False
        if type(state) is PMStateSIM:
            total_velocity = np.linalg.norm(np.array([state.velocity, state.velocity_y]))
            if np.abs(total_velocity) > self.vessel_dynamics.parameters.v_max:
                factor = self.vessel_dynamics.parameters.v_max / np.abs(total_velocity)
                new_state.velocity = factor * state.velocity
                new_state.velocity_y = factor * state.velocity_y
                altered = True
        elif type(state) is YPStateSIM:
            total_velocity = new_state.velocity
            if np.abs(total_velocity) > self.vessel_dynamics.parameters.v_max:
                new_state.velocity = self.vessel_dynamics.parameters.v_max - 1e-6
                altered = True
        else:
            raise ValueError("Vessel model not implemented")
        
        return altered

    @property
    def dynamic_obstacle(self) -> DynamicObstacle:
        """
        Get the collision object of the vessel

        :return: The collision object of the vessel represented as a dynamic obstacle
        """
        return self._dynamic_obstacle

    @dynamic_obstacle.setter
    def dynamic_obstacle(self, dynobst: DynamicObstacle):
        """
        Set obstacle object

        :param dynobst: The collision object
        """
        self._dynamic_obstacle = dynobst

    def get_trajectory(self):
        return Trajectory(0, self._state_list)
    
    def obtain_previous_state(self) -> State:
        """
        Get previous state
        :return: The state previous to the current state
        """
        if len(self._state_list) > 1:
            return self._state_list[-2]
        else:
            return self._state_list[-1]


    def get_end_traj_pred_object(self) -> TrajectoryPrediction:
        """
        Gives access to TrajectoryPrediction object that is necessary for the output File at the end of the Simulation
        :return: Trajectory object filled with states from the start of the Simulation
        """
        states = self.get_state_list_for_saving()
        first_state_ts = states[0].time_step
        if self.vessel_dynamics.vessel_model == VesselModel.PM:

            if 'acceleration' in states[0].attributes and not 'acceleration' in states[1].attributes:
                # remove acceleration:
                states[0] = State(time_step= states[0].time_step,
                        position= states[0].position,
                        orientation = states[0].orientation,
                        velocity = states[0].velocity
                        )
            elif not 'acceleration' in states[0].attributes and 'acceleration' in states[1].attributes:
                # add acceleration
                states[0] = State(time_step= states[0].time_step,
                        position= states[0].position,
                        orientation = states[0].orientation,
                        velocity = states[0].velocity,
                        acceleration = 0.0
                        )
        else:
            if 'acceleration' in states[0].attributes and not 'acceleration' in states[1].attributes:
                # remove acceleration:
                states[0] = State(time_step= states[0].time_step,
                                position= states[0].position,
                                orientation = states[0].orientation,
                                velocity = states[0].velocity,
                                yaw_rate = states[0].yaw_rate)

            elif not 'acceleration' in states[0].attributes and 'acceleration' in states[1].attributes:
                # add acceleration
                states[0] = State(time_step= states[0].time_step,
                                position= states[0].position,
                                orientation = states[0].orientation,
                                velocity = states[0].velocity,
                                yaw_rate = states[0].yaw_rate,
                                acceleration = 0.0)

        return TrajectoryPrediction(Trajectory(first_state_ts, states),
                                    self.dynamic_obstacle.obstacle_shape)

    def update_waypoint(self):
        """
        Updates the target waypoint to a new waypoint if the vessel is in range of currently targeted waypoint.
        
        """
        
        # Checking if an update is even needed:
        # It is not needed if the vessel has already finished the journey i.e. reached the final waypoint
        if self._journey_finished:
            return
        else:
            self.has_finished_journey()

        if self.next_waypoint_index >= self.waypoints.shape[0]-1:
            # We goal waypoint is the last waypoint.
            # We will do nothing here:
            return
        else:
            # Check: Either the vessel is near the target waypoint or it has passed the waypoint
            if dist(self.position, self.next_waypoint) <= self.waypoint_acceptance_radius or \
                    (   self.next_waypoint_index < len(self.waypoints)-1 and 
                        in_behind_corridor(self.position,
                                                self.waypoints[self.next_waypoint_index-1], 
                                                self.waypoints[self.next_waypoint_index],
                                                self.waypoints[self.next_waypoint_index+1]) 
                    ):
                # The target waypoint has been reached. This target waypoint is not the first nor the last waypoint
                # of the planned trajectory, so no edge cases (which would have to be handled differently) apply.
                # So we just update the target waypoint pointers and inform the controller about the currently targeted waypoint.
                self.passed_waypoint = self.next_waypoint
                self.next_waypoint = self.waypoints[self.next_waypoint_index + 1]
                self.next_waypoint_index += 1
                # Informing controller about the new waypoint
                self.controller.update_after_waypoint()
                if self.verbose:
                    print("Updated waypoint. Position: " + str(self.state.position))


    def set_waypoints(self, waypoints: np.ndarray):
        """
        Initially sets waypoints as the vessel waypoints (path).
        :param waypoints: Vessel waypoints
        """

        if self.waypoints_have_been_set:
            # WPs have already been set
            return None

        if dist(self.position, waypoints[0]) <= self.waypoint_acceptance_radius:
            # In case the first waypoint is near the vessels position, we already count the waypoint as passed.
            self.next_waypoint_index = 1
        else:
            # Otherwise we ensure that the vessels starting position is a waypoint
            self.waypoints = np.concatenate(([np.array(self.position)] ,  waypoints  ))
            self.next_waypoint_index = 1
        
        # Assigning waypoints to vessel and controller:
        self.waypoints = waypoints
        self.passed_waypoint = waypoints[0]
        self.next_waypoint = waypoints[1]
        if self.controller:
            self.controller.set_waypoints(self.waypoint)
        self.waypoints_have_been_set = True


    def set_controller(self, controller):
        """
        Sets the controller
        :param controller: Controller for this SurfaceVessel
        """
        self.controller = controller

        # Updates the waypoint reference for the controller, in case the controller has been added after the waypoints:
        self.controller.set_waypoints(self.waypoints)


    def get_controller(self):
        """
        :return: The controller for this vessel
        """
        return self.controller

    @property
    def journey_finished(self):
        return self._journey_finished

    @journey_finished.setter
    def journey_finished(self, jf):
        self._journey_finished = jf

    def has_finished_journey(self):  # TODO: in commonocean/planning/goal there exists an implementation
        """
        Checks whether vessel is in range of last waypoint (at the end of its path)
        """

        if self.next_waypoint_index == np.array(self.waypoints).shape[0]-1 and \
              (dist(self.position, self.next_waypoint) <= self.final_waypoint_finished_radius or
               not is_b_behind_a(self.waypoints[-1],self.position,self.waypoints[-1]-self.waypoints[-2])):
            self._journey_finished = True
            if self.verbose:
                print(f"Ship {self.id} has reached destination. Its position is: " + str(self.position))

    def equal(self, surfaceVessel):
        """
        Tests if the passed SurfaceVessel is equal to this.
        :param surfaceVessel: A SurfaceVessel object
        :return: True is equal
        """

        if not isinstance(surfaceVessel, SurfaceVessel):
            return False
        if self.vessel_name != surfaceVessel.vessel_name:
            return False
        if self._id != surfaceVessel._id:
            return False
        
        # dynamic obstacle comparison
        if str(self.dynamic_obstacle) != str(surfaceVessel.dynamic_obstacle):
            return False
        if self.dynamic_obstacle.prediction:
            if not surfaceVessel.dynamic_obstacle.prediction:
                return False
            for o in zip(self.dynamic_obstacle.prediction.occupancy_set, surfaceVessel.dynamic_obstacle.prediction.occupancy_set):
                if str(o[0].time_step) == str(o[1].time_step) and str(o[0].shape) == str(o[1].shape):
                    pass
                else:
                    return False
        
        if not attr_deep_compare(self.parameters, surfaceVessel.parameters):
            return False

        if str(self.jerk_bounds) != str(surfaceVessel.jerk_bounds):
            return False
        if not self.controller.equals(surfaceVessel.controller):
            return False
        if len(self._state_list) != len(surfaceVessel._state_list):
            return False
        for idx, state_elem in enumerate(self._state_list):
            if str(state_elem) != str(surfaceVessel._state_list[idx]):
                return False

        for idx, state_elem in enumerate(self.waypoints):
            if str(state_elem) != str(surfaceVessel.waypoints[idx]):
                return False

        if self.next_waypoint_index != surfaceVessel.next_waypoint_index:
            return False
        if self.waypoint_acceptance_radius != surfaceVessel.waypoint_acceptance_radius:
            return False
        if self.dt != surfaceVessel.dt:
            return False
        if (self.displayer and not surfaceVessel.displayer) or (not self.displayer and surfaceVessel.displayer):
            return False
        if self._journey_finished != surfaceVessel.journey_finished:
            return False
        if self.is_removed != surfaceVessel.is_removed:
            return False
        if str(self.state) != str(surfaceVessel.state):
            return False
        return True
