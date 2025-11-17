__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"



from typing import List
from Environment.SurfaceVessel import SurfaceVessel
from commonocean.scenario.obstacle import DynamicObstacle
import numpy as np


class CollisionState:
    """
    Each marine traffic participant has a CollisionState.
    This object stores context information about the collision information.
    
    
    NOTE: 
    From the viewpoint of vessel A colliding with vessel B, vessel A only has access to the current position and heading of B.
    A does not have any access to the CollisionState of B

    """

    def __init__(self,
                 ego: SurfaceVessel,
                 concrete_avoider,
                 currently_avoiding: bool,
                 scenario: str,
                 other_vehicles: List[SurfaceVessel|DynamicObstacle],
                 enemy_id: int
                 ):
        """
        Collision state constructor

        :param ego: Linked SurfaceVessel of the CollisionState
        :param concrete_avoider: An instance of an avoider (e.g. the HardCoded TrafficPaths which used pre-set avoidance path)
        :param currently_avoiding: Indicates if the vessel is already avoiding
        :param scenario: The scenario (encoded as string)
        :param other_vehicles: A list of all the other traffic participants
        :param enemy_id: The current id, the vessel is avoiding (in a 1 vs 1 avoidance maneuver)

        """

        self.avoided = 0  # Counter for the number of times the ego has avoided something
        self.keepbuffers = None  # Keep buffer Charge up down object
        self.ego = ego   # Object reference to the underlying vessel or DynamicObstacle
        self.concrete_avoider = concrete_avoider  # The specific avoider to be used for this vessel.
        self.currently_avoiding = currently_avoiding  # has plotted an avoider path
        self.currently_planned = False  # has determined the parameters
        self.scenario = scenario  # Collision encounter in which ego is currently in. Can be "Headon", "crossing" "overtaking"
        self.other_vehicles = other_vehicles  # List of references to all other marine traffic participants
        self.enemy = enemy_id  # Vessel Id of the vessel with which the ego is currently in an avoidance maneuver with. Otherwise set to None
        self.position_lock = None  # Waypoint for the release of the position lock. If ego reaches that waypoint, the avoidance maneuver is over.
        self.first_is_active = False # If True, then the vessel is in a give-way role, if False, then the vessel is in a stand-on role.
        self.position_from_which_we_started_avoiding = None  # At t_0 (at a avoidance maneuver starting) the current position of the ego vessel is stored in this variable
        self.state_from_which_we_started_avoiding = None  # At t_0 (at a avoidance maneuver starting) the current state of the ego vessel is stored in this variable
        self.enemy_position_from_which_we_started_avoiding = None # At t_0 (at a avoidance maneuver starting) the current position of the other vessel is stored in this variable
        self.phase = 0  # Current avoiding phase. Starts at 0 and goes up as the collision avoidance progresses. 
        self.saved_future_waypoints = []   # Waypoints saved for later insertion after the avoidance maneuver is over
        self.saved_past_waypoints = []     # Waypoints saved for later insertion after the avoidance maneuver is over
        self.infinite_waypoint = None    # Unreachable waypoint (if one currently exists)
        self.enemy_is_external_vessel = False  # if enemy vessel is an integrated vessel or a dynamic obstacle (from RL)
        self.point_to_crossover_collision = None   # Stored point to artifical collision point in crossing scenario
        self.point_to_crossover_collision_distance = None  # Distance to stored point to artifical collision point
        self.sim_controlled = None  # Flag indicating if the vessel of the CollisionState is SIM controlled
        self.blocking_distance = 0   # Safety distance to other vessels
        self.past_states = []   # Reference to a statelist of previous states before a collision is detected
        self.headonbuffers = None   # Reference to charge up down object wrapping the rules library for the head-on case
        self.crossingbuffers = None  # Reference to charge up down object wrapping the rules library for the crossing case
        self.overtakingbuffers = None # Reference to charge up down object wrapping the rules library for the overtaking case
        self.converged_on_angle_chargeupdown = None  # Reference to charge up down object for having converged on a waypoint path segment
        self.is_globally_currently_convergent = False # Flag if vessel has converged on a waypoint path segment
        self.wrapper = None # The wrapper object. In case the CollisionState is representing a SurfaceVessel, then Wrapperclass_from_SurfaceVessel otherwise WrapperclassDynamicObstacle
        self.angle_stability_t = None  # Parameter for the stable_orientation criterion. See configuration.yaml
        self.non_infinity_wp_added = 0  # Keeps track of waypoints added in a collision avoidance maneuver
        self.delayed_returnvalue = None # co-rules output which will be relayed to the SIM after delayed_countdown (see check_avoidance_scenario_for_vessel)
        self.delayed_countdown = None # After delayed_countdown the value delayed_returnvalue will be relayed to the SIM (see check_avoidance_scenario_for_vessel)



class WrapperclassDynamicObstacle:
    """
    The collision avoider accesses the attributes of all marine traffic participants in the same way.
    This wrapper acts as an interface for SurfaceVessels and DynamicObstacles so that both objects can be accessed
    the same way.
    """

    def __init__(self, dynobst: DynamicObstacle):
        """
        Constructor

        param dynobst: DynamicObstacle instance
        """

        self.dynobst = dynobst 
        
        # Assigning default values to wrapper
        self.journey_finished = False # As soon as the last state of the recorded trajectory is reached, this flag will be set to True
        self.vesselparams = None # A co-io VesselParams object is assigned to this variable containing the parameter set used by the DynamicObstacle.
        # The commonocean scenarios usually do not specify a parameter set for the DynamicObstacles, however for some functionalities of the SIM a parameterset 
        # is nonetheless required. 
        self.sim = None # A reference to the sim is required to obtain the current time of the simulation
        rotating_matrix = lambda angle: np.array([[np.cos(angle), - np.sin(angle)],
                            [np.sin(angle), np.cos(angle)]
                            ], dtype=float)
        self.extract_global_vel_vector_ft = lambda state : np.matmul(rotating_matrix(state.orientation), np.array([state.velocity, 0]), dtype=float ) # Converting the state to a velocity vector
        self.extract_vel_ft = lambda state: state.velocity # Converting the state to a velocity
        self.last_time_step = int(dynobst.prediction.trajectory.state_list[-1].time_step) # This is the last timestep of the pre-defined trajectory of the DynamicObstacle

    @property
    def state(self):
        """
        This is a wrapper object for a DynamicObstacle. Hence, the "current" state of the DynamicObstacle in the context of the simulation
        is the state at the simulations current timestep.

        :returns: state of the DynamicObstacle object wrapper
        """

        # Obtain the state
        statetoreturn = self.dynobst.state_at_time(int(self.sim.time))

        if statetoreturn is None:
            # If state is not existing, check if we are past the last state
            if int(self.sim.time) > self.last_time_step:
                statetoreturn = self.dynobst.state_at_time(self.last_time_step)
            else:
                # We are not past the last state. So we must be in between states. We now go backwards in time iteratively
                # until we meet a state. The first state we meet is then returned.
                reducedtime = int(self.sim.time) - 1
                while True:
                    statetoreturn = self.dynobst.state_at_time(reducedtime)
                    if statetoreturn is None:
                        reducedtime -= 1
                    else:
                        break
                
        return statetoreturn
        
    @property
    def position(self):
        return self.state.position

    @property
    def dynamic_obstacle(self):
        return self.dynobst

    @property
    def heading(self):
        return self.state.orientation

    def get_global_velocity_vector(self):
        return self.extract_global_vel_vector_ft(self.state)

    @property
    def velocity(self):
        return self.extract_vel_ft(self.state)

    @property
    def vessel_parameters(self):
        return self.vesselparams


class Wrapperclass_from_SurfaceVessel:
    """
    The collision avoider accesses the attributes of all marine traffic participants in the same way.
    This wrapper acts as an interface for SurfaceVessels and DynamicObstacles so that both objects can be accessed
    the same way
    """

    def __init__(self, 
                 surfVesl: SurfaceVessel):
        """
        :param surfVesl: SurfaceVessel instance
        """
        self.surfVesl = surfVesl

    @property
    def journey_finished(self):
        return self.surfVesl.journey_finished

    @property
    def state(self):
        return self.surfVesl.state

    @property
    def position(self):
        return self.surfVesl.position

    @property
    def dynamic_obstacle(self):
        return self.surfVesl.dynamic_obstacle

    @property
    def heading(self):
        return self.surfVesl.heading

    def get_global_velocity_vector(self):
        return self.surfVesl.get_global_velocity_vector()

    @property
    def velocity(self):
        return self.surfVesl.velocity

    @property
    def vessel_parameters(self):
        return self.surfVesl.vessel_parameters
