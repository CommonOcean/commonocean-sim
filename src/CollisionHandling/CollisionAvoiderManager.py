__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

import math
import time as time_lib

from CollisionHandling.CollisionEncounterDetectionRoutine import CollisionEncounterRoutine
from CollisionHandling.CollisionStateManagingObjects import CollisionState, Wrapperclass_from_SurfaceVessel, \
    WrapperclassDynamicObstacle
from CollisionHandling.RuleCompliantTrafficPaths import RuleCompliantTrafficPaths, resets_globally_currently_convergent
from Environment.SurfaceVessel import SurfaceVessel
from Simulator.EventListener import EventListener
from Util.Geometry import angle_bet_vecs, is_b_behind_a, get_intersect
from Util.Geometry import dist
from Util.Utilities import generate_buffer_object_counter
from commonocean.scenario.obstacle import StaticObstacle
from rules.common.utils_ship import *


class CollisionAvoider(EventListener):
    """
    Prevents collisions of SurfaceVessels in a marine traffic rule compliant way. 
    This is done by inserting waypoints into the waypoint list of a SurfaceVessel, guiding it around 
    colliding traffic participants, which can be other SurfaceVessels or DynamicObstacles. 
    
    The controller of the vessel is not directly controlled by the collision avoider; the controller only
    follows its assigned waypoint trajectory (which is defined by the CollisionAvoider)
    
    This class holds a CollisionState object for every traffic participant, be it SurfaceVessel or DynamicObstacle
    A CollisionState holds 
        - a reference to the actual object (SurfaceVessel of DynamicObstacle) it is representing, 
        - a wrapper object of the actual object (which ensures that method-calls such as '.velocity' can happen for both SurfaceVessel and DynamicObstacle)
        - numerous other context variables which hold information about e.g. the current phase of a collision avoidance maneuver
    
    Everytime the state_change method is called, all SurfaceVessels (which do not currently already avoid something) 
    are checked for whether they need to avoid something. If that is the case, a new waypoint list is crafted which is
    inserted into the list of waypoints of the SurfaceVessel.

    This class handles:
        - Looping through the CollisionStates (the vessels) 
        - Scanning for upcoming collision encounters
        - Calling an the RuleCompliantTrafficPaths routine to
            - create a list of avoidance waypoints and
            - update some context infomation about the current collision state  
        - Inserting the created list of avoidance waypoints into the current waypoint list of the SurfaceVessel


    """

    def __init__(self, 
                 models: np.ndarray, 
                 obstacles: np.ndarray, 
                 dt: float, 
                 current_configuration: dict):
        """
        Class constructor
        :param models: Array of vehicles whose paths are tracked and rerouted
        :param obstacles: Array of StaticObstacles
        :param dt: Delta t of a simulation step.
        :param current_configuration: The dictionary of the collision avoidance configuration. This defined the exact behaviour of the avoidance.
        """
        
        super().__init__(models)

        ### Basic setup
        self.obstacles = [obstacle for obstacle in obstacles]  # Static obstacles
        self.current_configuration = current_configuration
        self.displayer = None  # Reference to a Displayer instance
        self.sim = None # A reference to the simulation
        self.dt = dt  # Delta t

        # Setting obstacle arrays to default empty array.
        if self.obstacles is None or len(self.obstacles) == 0:
            self.obstacle_collision_objects = []
        elif isinstance(self.obstacles[0], StaticObstacle):
            self.obstacle_collision_objects = self.obstacles
        else:
            raise ValueError("Invalid types containing obstacles array")

        # Every SurfaceVessel is assigned some context information required, so we know e.g. in what avoidance phase the vessel
        # is currently in. This context is stored in a CollisionState object. 
        # All CollisionState objects are gathered in the self.collisionavoider dictionary:
        self.collisionavoider = dict()  # Collection of CollisionState objects.  TODO: rename to marineparticipants

        # Event flags for the avoider:
        self.collision_occurred = False  # Flag if a collision has occurred. (only used in conjuction with co_RL)
        self.total_colav_time = 0  # Benchmarking timer

        ## Behavioural parameters for collision:
        ## See the configuration.yaml for a more detailed explanation for the meaning of these parameters 
        self.infinityscaling = 1000000    # The distance we consider to be 'infinitedly' far away from a vessel
        self.headon_evading_angle = current_configuration["colavoid"]["headon_evading_angle"]  # The minimum angle change for the head on avoidance
        self.crossing_evading_angle = current_configuration["colavoid"]["crossing_evading_angle"] # The minimum angle change for the crossing avoidance. 
        self.overtaking_evading_angle = current_configuration["colavoid"]["overtaking_evading_angle"] # The minimum angle change for the overtaking avoidance. 
        self.activate_colavoid_after = current_configuration["colavoid"]["activate_colavoid_after"] # Delay for the commonocean rules predicates  
        self.reactivate_colavoid_after = 2  # Cooldown for the commonocean rules predicate after it triggers
        self.convergent_on_line_angle = current_configuration["colavoid"]["convergent_on_line_angle"] # Angle difference to the waypoint path considered to be close enough to be 'on the waypoint path'
        self.headon_behind_distance = current_configuration["colavoid"]["headon_behind_distance"]  # equivalent to d_ho,2 (see paper)
        self.divein_angle_threshold = current_configuration["colavoid"]["divein_angle_threshold"]  # Angle required for the vessel to dive into an original path: equivalent to \beta_r (see paper)
        self.last_divein_angle_threshold = current_configuration["colavoid"]["last_divein_angle_threshold"]  # Angle required for the vessel to dive into an LAST original path
        self.ramp_up_co_rules = current_configuration["colavoid"]["ramp_up_co_rules"]
        self.crossing_right_distance = current_configuration["colavoid"]["crossing_right_distance"]
        self.crossing_last_segment = current_configuration["colavoid"]["crossing_last_segment"]
        self.angle_stability_t = current_configuration["colavoid"]["angle_stability_t"]
        self.multiple_of_shiplength_for_blocking = 0.5 # Parameter for an Anti-False Positive Check for the co-rules library
        self.delayed_countdown_base = current_configuration["colavoid"]["delayed_countdown_base"] # Delay timer for when the rules signal is relayed to the sim
        
        # If True, then additional checks preceed the commonocean-rules call. These additional checks reduce the chance that co-rules returns false negatives. 
        # However, this also sometimes prevents a commonocean-rules call which then (may) result in some false negatives.  
        self.do_check_eligible_for_avoiding = True          
        
        self.coll_encounter_routine = CollisionEncounterRoutine(self.dt)
        self.coll_encounter_routine.delayed_countdown_base = self.delayed_countdown_base
                
        ### Variables for using the simulator as a dedicated interactive marine environment. This is required for RL context
        self.dynamic_obstacles = []  # Dynamic obstacles. An external obstacle (e.g. RL ego) would be listed here
        self.extra_values_for_dynobst = dict()  # Additional vessel parameters for commonocean_rules like 'a_max'

        ### Default value for a logging feature
        self.approximate_reaction_distance = (self.current_configuration["controller"]["splinedmpccontroller"]["horizonT"]+2)* self.dt
        
        self.timemarkers = dict() # Dictionary which records at what time which avoidance phase was triggered.

    def logcolstate(self, ego: CollisionState, logstring: str, positions: List[np.ndarray]):
        """
        Logs the different phases of a collision avoidance of a vessel 
        
        :param ego: The CollisionState of the vessel of which information is logged
        :param logstring: The information which is logged. The information is logged as a string
        :param positions: A list of coordinates in numpy giving the position(s) of the event. 
        """

        # We keep track in the timemarkers array when which avoidance phase happens. 
        # This allows us to create a specifically annotated rainbow plot. 
        if not (ego in self.timemarkers.keys()):
            self.timemarkers[ego] = []
            self.timemarkers[ego].append((logstring, positions,self.sim.n))
        else:
            self.timemarkers[ego].append((logstring, positions,self.sim.n))

    def remove_vessel(self, vessel_id: int):
        """
        Removes vessel from control of the collision avoider.
        :param vessel_id: The id of the vessel to remove
        """
        for idx, model in enumerate(self.models):
            if model.id == vessel_id:
                new_models = np.concatenate((self.models[:idx], self.models[:idx + 1]))
                self.models = new_models
                break

    def init_concrete_collision_avoider(self):
        """
        Initialises each vessel's CollisionState. This object manages meta-data relevant to the collision avoiders needs.
        Additionally, all the SurfaceVessels and DynamicObstacles assigned to the avoider are wrapped with
        Wrapperclass_from_SurfaceVessel or WrapperclassDynamicObstacle.
        This method gets called once in the setup phase of the CollisionAvoider.
        
        In the collision avoidance routine this CollisionState is used to store info. 
        Look into CollisionStateManagingObjects for info on CollisionState.

        """ 

        # Allocating all SurfaceVessels
        for vessel in self.sim.models:
            
            # Each SurfaceVessel's avoidance is being done by an Avoider.
            # For our implementation this specific avoider is the RuleCompliantTrafficPaths avoider
            # The CollisionState has a reference to the RuleCompliantTrafficPaths
            colavoid = RuleCompliantTrafficPaths(np.array([], dtype=float), self.dt)
            colavoid.collman = self

            # Creating the collision state
            self.collisionavoider[vessel.id] = \
                CollisionState(vessel,  # self_vessel,
                               colavoid,  # concrete_avoider
                               False,  # currently_avoiding
                               None,  # scenario
                               [],  # other_vehicles
                               None  # enemy_id
                               )
            
            # Assigning a parameter for the angle convergence criterion
            wmax = vessel.parameters.w_max
            angle_stability_t = self.angle_stability_t 
            if angle_stability_t is None:
                self.collisionavoider[vessel.id].angle_stability_t = np.min([20,np.max([5,self.convergent_on_line_angle / (wmax*0.5) ])])
            else:
                self.collisionavoider[vessel.id].angle_stability_t = angle_stability_t
            resets_globally_currently_convergent(self.collisionavoider[vessel.id])

            # Assigning the wrapper to the CollisionState
            wrapper_for_this_object = Wrapperclass_from_SurfaceVessel(vessel)
            self.collisionavoider[vessel.id].wrapper = wrapper_for_this_object

            self.collisionavoider[vessel.id].sim_controlled = True # The CollisionState belongs to a SurfaceVessel, hence it is SIM controlled
            vessel.reference_to_collisionstate = self.collisionavoider[vessel.id]

            # Parameter for the overtaking maneuver 
            self.collisionavoider[vessel.id].blocking_distance = vessel.dynamic_obstacle.obstacle_shape.length * self.multiple_of_shiplength_for_blocking

        
        # Allocating all DynamicObstacles
        for dynobst in self.sim.dynamic_obstacles:
            
            # Creating the CollisionState
            self.collisionavoider[dynobst.obstacle_id] = \
                CollisionState(dynobst,  # self_vessel,
                               None,  # concrete_avoider
                               False,  # currently_avoiding
                               None,  # scenario
                               [],  # other_vehicles
                               None  # enemy_id
                               )  
            
            # Assigning the wrapper
            wrapper_for_this_object = WrapperclassDynamicObstacle(dynobst)
            wrapper_for_this_object.sim = self.sim
            
            # Additional parameters for the wrapper which are necessary for the RL usecase of the simulator
            if not dynobst.obstacle_id in self.extra_values_for_dynobst.keys():
                wrapper_for_this_object.vesselparams = self.models[0].parameters
            else:
                wrapper_for_this_object.vesselparams = self.extra_values_for_dynobst[dynobst.obstacle_id]
            
            self.collisionavoider[dynobst.obstacle_id].wrapper = wrapper_for_this_object
            self.collisionavoider[dynobst.obstacle_id].sim_controlled = False # The CollisionState belongs to a DynamicObstacle, hence it is not SIM controlled
            self.collisionavoider[dynobst.obstacle_id].blocking_distance = dynobst.obstacle_shape.length * self.multiple_of_shiplength_for_blocking
        
        # Each vessel needs an array listing all the other vessels.
        total_list_other_colstates = self.collisionavoider.values()
        for ves in self.collisionavoider.values():
            other_colstates = list(filter(lambda v: v != ves, total_list_other_colstates))
            ves.other_vehicles = other_colstates
        
        # The commonocean rules library may return false positives if the orientation of the vessels are only for a short period of time in a
        # seemingly colliding position.
        # We solve this by using the 'charge-up-down' state machines (see utils) to track that the rules library needs to signal a collision
        # for several times in a row for it to be registered as a collision encounter.
        # We distinguish between overtaking, crossing and headon, as we want to encode that the rules library to output consecutively 
        # the SAME collision encounter type.
        # These charge-up-down objects for every collision type for every vessel are stored in the vessels CollisionState object
        # Note that there exists one charge-up-down object for every pair of vessels and for every collision type we look at.

        # Allocating all pairs of 
        for ves in self.collisionavoider.values():
            if not ves.sim_controlled:
                continue

            other_colstates = ves.other_vehicles

            # We store the charge-up-down objects in these 'bufferobject' dictionaries
            bufferobjects_for_overtaking = dict()
            bufferobjects_for_crossing = dict()
            bufferobjects_for_headon = dict()
            bufferobjects_for_keep = dict()
            for othercolstate in other_colstates:
                # In general, these charge-up-down objects are set up in such a way that only after activate_colavoid_after initial timesteps we actually listen for potential
                # collision encounters. After this, we acknowledgue a collision encounter if co-rules has repeatedly (for ramp_up_co_rules number of times) given the same collision encounter result.
                # After that, only after a 'cooldown' period of reactivate_colavoid_after time-steps we do accept new collision encounters reported by co-rules.
                
                # These ramp-up effects exist for every combination of vessel pairs and collision encounter types:
                bufferobjects_for_overtaking[othercolstate] = generate_buffer_object_counter(self.activate_colavoid_after,   # Only after a certain time, we consider collisions possible
                                                              0,
                                                              self.ramp_up_co_rules,                # An arbitrary but small amount (relative in the context of the simulation) of timesteps, the commonocean rules has to trigger. 
                                                              int(self.activate_colavoid_after * 2),               # The certain minimum amount of timesteps a collision rules trigger should be ignored after a collision avoidance manouver has taken place.
                                                              self.reactivate_colavoid_after,               # If all the time the commonocean rules library triggers even after a collision avoidance has been completed, then probably we are in a state
                                                                                # in which the rules library fires a false positive
                                                              True,             # We want to ensure that within a timeframe, no false positives occur
                                                              True)             # If during a charge up, the rules library once says that no collision will happen, then 
                                                                                # it should be doubted that collisions happen. The rules library should be sure of itself for the complete time of the
                                                                                # charge up.

                bufferobjects_for_crossing[othercolstate] = generate_buffer_object_counter(self.activate_colavoid_after,   # Only after a certain time, we consider collisions possible
                                                              0,
                                                              self.ramp_up_co_rules,                # An arbitrary but small amount (relative in the context of the simulation) of timesteps, the commonocean rules has to trigger. 
                                                              int(self.activate_colavoid_after * 2),               # The certain minimum amount of timesteps a collision rules trigger should be ignored after a collision avoidance manouver has taken place.
                                                              self.reactivate_colavoid_after,               # If all the time the commonocean rules library triggers even after a collision avoidance has been completed, then probably we are in a state
                                                                                # in which the rules library fires a false positive
                                                              True,             # We want to ensure that within a timeframe, no false positives occur
                                                              True)             # If during a charge up, the rules library once says that no collision will happen, then 
                                                                                # it should be doubted that collisions happen. The rules library should be sure of itself for the complete time of the
                                                                                # charge up.
            
                bufferobjects_for_headon[othercolstate] = generate_buffer_object_counter(self.activate_colavoid_after,   # Only after a certain time, we consider collisions possible
                                                              0,
                                                              self.ramp_up_co_rules,                # An arbitrary but small amount (relative in the context of the simulation) of timesteps, the commonocean rules has to trigger. 
                                                              int(self.activate_colavoid_after * 2),               # The certain minimum amount of timesteps a collision rules trigger should be ignored after a collision avoidance manouver has taken place.
                                                              self.reactivate_colavoid_after,               # If all the time the commonocean rules library triggers even after a collision avoidance has been completed, then probably we are in a state
                                                                                # in which the rules library fires a false positive
                                                              True,             # We want to ensure that within a timeframe, no false positives occur
                                                              True)             # If during a charge up, the rules library once says that no collision will happen, then 
                                                                                # it should be doubted that collisions happen. The rules library should be sure of itself for the complete time of the
                                                                                # charge up.
                bufferobjects_for_keep[othercolstate] = generate_buffer_object_counter(int(self.activate_colavoid_after/2),   # Only after a certain time, we consider collisions possible
                                                              0,
                                                              math.floor(self.ramp_up_co_rules*0.8),                # An arbitrary but small amount (relative in the context of the simulation) of timesteps, the commonocean rules has to trigger. 
                                                              int(self.activate_colavoid_after * 2),               # The certain minimum amount of timesteps a collision rules trigger should be ignored after a collision avoidance manouver has taken place.
                                                              self.reactivate_colavoid_after,               # If all the time the commonocean rules library triggers even after a collision avoidance has been completed, then probably we are in a state
                                                                                # in which the rules library fires a false positive
                                                              True,             # We want to ensure that within a timeframe, no false positives occur
                                                              True)             # If during a charge up, the rules library once says that no collision will happen, then 
                                                                                # it should be doubted that collisions happen. The rules library should be sure of itself for the complete time of the
                                                                                # charge up.
                
            ves.headonbuffers = bufferobjects_for_headon
            ves.crossingbuffers = bufferobjects_for_crossing
            ves.overtakingbuffers = bufferobjects_for_overtaking
            ves.keepbuffers = bufferobjects_for_keep
            ves.delayed_returnvalue = None
            ves.delayed_countdown = self.delayed_countdown_base


    def insert_waypoints_for_collision(self, waypoints: np.ndarray, points_for_insertion: np.ndarray, start_index: int, current_vehicle: SurfaceVessel) -> np.ndarray:
        """
        Safely inserts new waypoints commonly generated by a collision avoidance. 
        It furthermore applies a position lock on the vessel into which these waypoints are inserted.
        We interpret the start_index as the index of the target_waypoint

        :param waypoints: The list in which we insert the waypoints
        :param points_for_insertion: The waypoints we insert into :param waypoints:
        :param start_index: The starting index from which we replace/insert into waypoints
        :param current_vehicle: The vessel which has to be position locked
        :return: The new waypoint list as numpy array
        
        """
        assert len(waypoints) > 0, "A minimum of one waypoint needs to be provided for insertion"

        # edge case testing if the first inserted point is already in the waypoint list
        if start_index <= len(waypoints)-1 and np.equal(waypoints[start_index] , points_for_insertion[0]).all():
            start_index = start_index - 1
            if np.equal(waypoints[start_index] , points_for_insertion[0]).all():
                start_index = start_index - 1
        elif start_index <= len(waypoints)-2 and np.equal(waypoints[start_index-1] , points_for_insertion[0]).all():
            start_index = start_index - 1
            if np.equal(waypoints[start_index-1] , points_for_insertion[0]).all():
                start_index = start_index - 1
        
        # upcoming waypoint should under no circumstances be included in the next waypoint list
        i = start_index
        # we leave out the current waypoint (target_waypoint)
 
        # handle edge case: the only upcoming waypoint is the last waypoint
        if len(waypoints) == start_index + 1:
            new_waypoints = np.concatenate((waypoints[:start_index], points_for_insertion))
            return new_waypoints

        
        # v1 is the path from points_for_insert[-1] to its predecessor. The predecessor can also be taken from the waypoint lists if we only have one point to insert
        # v2 is from points_for_insert[-1] to a waypoints point starting from start_index.
        # v3 is the current velocity vector
        v1 = -points_for_insertion[-1] + (points_for_insertion[-2] if len(points_for_insertion) > 1 else waypoints[start_index-1])
        v3 = current_vehicle.get_global_velocity_vector()
        use_waypoints_beyond_this_index = -1
        while i < len(waypoints):
            if np.equal(waypoints[i] , points_for_insertion[0]).all():
                i = i + 1
                continue
            
            v2 = waypoints[i] - points_for_insertion[-1]
            angle = angle_bet_vecs(v1, v2)  # We measure the angle of v1 and v2
            angle_to_rotate = angle_bet_vecs(v3, v2)
            maximum_yawangle_rate = current_vehicle.maximum_yaw_rate
            time_required_to_rotate = angle_to_rotate / (maximum_yawangle_rate*self.dt)
            can_rotate_in_time = time_required_to_rotate * current_vehicle.velocity < dist(waypoints[i], points_for_insertion[-1])
            halfspacecheck = is_b_behind_a(points_for_insertion[-1], 
                                           current_vehicle.position, 
                                           (waypoints[i]-points_for_insertion[-1])    
                                           )
            # Current condition on when we update waypoints (except for the last):
            # dive in angle needs to be shallow enough AND 
            # can_rotate_in_time AND 
            # vessel is not in the half space (last insertion p -> dive in p)

            if (angle > self.divein_angle_threshold and can_rotate_in_time and halfspacecheck): #or \
                #dist(waypoints[i], points_for_insertion[-1]) < current_vehicle.waypoint_acceptance_radius: 
                use_waypoints_beyond_this_index = i
                break
            else:
                i = i + 1
        
        # Special case: If none of the original waypoints meet the insertion condition for the last insertion waypoint then we 
        # check for different conditions, depending on which we either end the avoidance at the last insertion waypoint, or at the last original waypoint. 
        # In the former case we do "use_waypoints_beyond_this_index = len(waypoints)"" which leaves the list of (original) waypoints ("waypoints[use_waypoints_beyond_this_index:]") empty
        v2 = waypoints[-1] - points_for_insertion[-1]
        if use_waypoints_beyond_this_index == -1: 
            angle = angle_bet_vecs(v1, v2)  
            sufficient_distance = True # (currently deactivated) dist(waypoints[-1], points_for_insertion[-1]) > self.current_configuration["controller"]["splinedmpccontroller"]["num_mpc_steps_base"]* current_vehicle.velocity * current_vehicle.get_controller().control_time_step:
            
            # Current condition on if we do the dive-in for the last original waypoint:
            # dive in angle needs to be shallow enough AND 
            # can_rotate_in_time AND 
            # vessel is not in the half space (last insertion p -> dive in p)

            # We will not ignore the last waypoint if (a) the angle required to reach it is not that tight OR (b) the distance to the last waypoint is sufficiently large enough
            if (    angle > self.last_divein_angle_threshold and
                    can_rotate_in_time and
                    halfspacecheck and
                    sufficient_distance
                ):  # TODO: verify that can_rotate_in_time, halfspacecheck is always assigned
                # When finishing the insert-waypoints, one waypoint from the original waypoints will still be targeted
                use_waypoints_beyond_this_index = len(waypoints) -1
            else:
                # The insert-waypoints are the last waypoints the vessel will use
                use_waypoints_beyond_this_index = len(waypoints)
        
        use_waypoints_beyond_this_index = start_index if use_waypoints_beyond_this_index <= start_index-1 else use_waypoints_beyond_this_index 

        new_waypoints = np.concatenate(
            (waypoints[:start_index], points_for_insertion, waypoints[use_waypoints_beyond_this_index:]))

        current_vehicle.next_waypoint_index = len(waypoints[:start_index]) + len(points_for_insertion) -1
        access = current_vehicle.next_waypoint_index + len(points_for_insertion)
        access = access if access < len(new_waypoints) else len(new_waypoints) - 1
        self.collisionavoider[current_vehicle.id].position_lock = new_waypoints[access]

        return new_waypoints


    def perform_straight_collision_avoidance(self, ego: CollisionState, distance: float):
        """
        Crafts the actual path for unchanged paths:

        Under assumption of passive avoidance this method:
        - Creates a straight path for the duration of timelock
        - Inserts the generated waypoints
        - Sets various pointers of the provided vessel

        This method guarantees an unchanged path of the passive vessel.
        The current orientation of the given vessel is taken and continued.

        :param ego: CollisionState object of the vessel which should perform a keep-on manouver
        :param distance: The distance of the passive avoidance
        """

        # Craft a waypoint at a specific distance from the vessel in its current velocity vector direction
        current_vehicle = ego.ego
        rotation = current_vehicle.state.orientation
        vector = np.array([distance, 0], dtype=float)
        c, s = np.cos(rotation), np.sin(rotation)
        R = np.array(((c, -s), (s, c)), dtype=float)
        vector = np.matmul(R, vector)
        vector += current_vehicle.position

        # Inserting these created waypoints into the current list of waypoints
        new_waypoints = self.insert_waypoints_for_collision(current_vehicle.waypoints, [vector],
                                                            current_vehicle.next_waypoint_index, current_vehicle)
        current_vehicle.waypoints = new_waypoints
        current_vehicle.next_waypoint = current_vehicle.waypoints[current_vehicle.next_waypoint_index]


    def check_eligible_for_avoiding(self, ego: CollisionState) -> bool:
        """
        
        It has been shown experimentally that under some conditions the commonocean-rules library 
        is prone to give wrong results (false positives and false negatives)
        
        This method checks if the ego vessel is in a state in which we can expect the commmonocean rules to detect a collision encounter reliably and correctly.
        This is for example not the case when the vessel is changing its orientation or velocity significantly over a small period of timesteps.

        :param ego: CollisionState of the vessel to be checked if it is already fit to avoid other marine objects
        :return: True iff the vessel can be checked for collisions by commonocean-rules in good faith
        """
        
        if self.do_check_eligible_for_avoiding == False:
            return True
        
        # Memorising all states encountered
        addingstate = (ego.ego.state.position, ego.ego.state.orientation, ego.ego.velocity)
        ego.past_states.append(addingstate)

        # We only memorise a certain amount of states...
        if len(ego.past_states) > self.activate_colavoid_after: 
            ego.past_states.pop(0)
        else:
            return False
        
        # Checking from the memorised states, if we see no differences, then the vessel is likely not being controlled 
        ldiffer = lambda x1, x2: x1[2] <= 0.5 * ego.ego.get_controller().desired_velocity and np.abs(x1[1] - x2[1]) > 0.0019
        for st in range(len(ego.past_states)-1):
            differ = ldiffer(ego.past_states[st], ego.past_states[st+1])
            if differ:
                # We do not see differences: The vessel is stuck!
                return False
        
        return True
        

    def determine_keep_on_distance(self, ego:CollisionState, other:CollisionState, scenario: str) -> float:
        """
        Determines the distance a vessel in the keep-on role needs to cover on a straight path.
        The role of keep-on are possible in the overtake and crossing encounter case.

        :param ego: The CollisionState obj of the keep-on vessel
        :param other: The CollisionState obj of the other vessel, which is in the give-way role
        :param scenario: The (stand-on) scenario type. Is "overtaking" or "crossing"
        :return: The distance the keep-on vessel needs to cover without orientation change.
        
        """

        if scenario == "overtaking" or  is_b_behind_a(ego.ego.position, other.wrapper.position, ego.ego.get_global_velocity_vector()):

            vel_diff = np.abs(other.wrapper.velocity - ego.ego.velocity)
            distance_to_col_point = np.linalg.norm(other.wrapper.position - ego.ego.position)
            number_of_ts_needed = distance_to_col_point / (vel_diff * self.dt)
            maximum_distance_overtaking = number_of_ts_needed * ego.ego.velocity * self.dt * 4.0
            return maximum_distance_overtaking
        
        if scenario == 'crossing':
            articifial_collision_point = get_intersect(ego.ego.position,
                                                    ego.ego.position + ego.ego.get_global_velocity_vector(),
                                                    other.wrapper.position,
                                                    other.wrapper.position + other.wrapper.get_global_velocity_vector()
                                                    )
            distance_to_col_point = np.linalg.norm(articifial_collision_point - ego.ego.position)*2
            return distance_to_col_point
        
        else:
            raise ValueError("Headon Scenario can not be in a keep-on scenario")


    def avoid_vehicle_collision(self):
        """
        Central method for managing the collision avoidance routine: Called at every simulation tick.

        This method alters the waypoints of the vessel so that collisions among them are avoided.

        Intelligently calls the respective concrete collision avoider of vessels
        These concrete collision avoiders  return collision free waypoints which this method then inserts
        in the waypoint list of the SurfaceVessels.
        """
        for ego in self.collisionavoider.values():
            # For every vessel we do collision avoidance. This involves several steps:

            ### Filtering non-applicable cases for avoiding
            if not ego.sim_controlled:
                # The simulator does not control this vessel
                continue
            if ego.ego.journey_finished:
                # The simulator does not control this vessel anymore (as it has finished its journey)
                continue
            if self.current_configuration["colavoid"]["avoid_only_once"] == True and ego.avoided > 0:
                # The configuration only allows for a single avoidance to happen, which has already happened.
                # Thus, this vessel will not react to any collision encounters anymore
                continue

            ### Firstly we proceed with vessels already avoiding.
            if ego.currently_avoiding:
                if self.displayer:
                    self.displayer.vessel_signal(ego.ego)
                ego.concrete_avoider.handle_next_phase_against_vessels(ego)
                continue
                
            ### For vessels not currently avoiding, we firstly check if they are in a state where the co-rules library can likely 
            ### provide reliable results:
            if not self.check_eligible_for_avoiding(ego):
                continue
            
            ### The ego vessel is in a state where the co-rules library can likely provide reliable results.
            ### We now ask the co-rules library for possible collision encounters with other traffic participants:

            # ------------------------------- STATIC OBSTACLES ----------------------
            for col_object in self.obstacle_collision_objects:
                scenario, first_is_active = self.coll_encounter_routine.check_avoidance_necessity_for_static(ego.ego, col_object)
                if scenario is not None:
                    ego.scenario = scenario
                    ego.currently_avoiding = True
                    ego.concrete_avoider.perform_collision_avoidance_against_statics(ego, col_object)

            # ------------------------------- MOVING VESSELS --------------------------
            for other in ego.other_vehicles:
                if other.wrapper.journey_finished:
                    continue
                scenario, first_is_active = self.coll_encounter_routine.check_avoidance_scenario_for_vessels(ego, other, True)
                if scenario is not None:
                    # The ego is found to be in a collision encounter. The question remains however: What encounter type?
                    
                    ego.enemy_is_external_vessel = False
                    if scenario == "crossing" and not first_is_active:
                        # The ego is not in a give-way role
                        ego.currently_avoiding = True
                    if first_is_active:
                        # The own vessel ("ego") is the give-way vessel
                        ego.first_is_active = True
                        ego.concrete_avoider.handle_versus_other_vessel(ego, other, scenario)

                        # Logging the start of the avoidance maneuver
                        if self.sim.verbose:
                            if isinstance(other.wrapper, WrapperclassDynamicObstacle):
                                print(str(ego.ego) + " performing the collision avoidance maneuver "+scenario+" with DynamicObstacle "+ str(other.wrapper.dynobst)+ " with positions "+ str(ego.ego.position) + " , "+ str(other.wrapper.position)) 
                            else:
                                print(str(ego.ego) + " performing the collision avoidance maneuver "+scenario+" with SurfaceVessel "+ str(other.wrapper.surfVesl)+ " with positions "+ str(ego.ego.position) + " , "+ str(other.wrapper.position)) 
                    else:
                        # The ego is not avoiding, it has to maintain its current course as per marine traffic rules
                        ego.first_is_active = False
                        ego.scenario = scenario 
                        keep_on_distance = self.determine_keep_on_distance(ego,other,scenario)
                        self.perform_straight_collision_avoidance(ego, keep_on_distance)


    def state_change(self, time: float):
        """
        Interface to simulator class that triggers the collision avoidance actions specified for the
        respective SurfaceVessels.
        In this implementation we check if any collisions would occur and reroute vehicle paths around them
        :param time: Simulation time. As the state_change method is defined by the abstract class, time is a necessary argument, which is
        however not used in this class.
        """

        start_time = time_lib.time_ns()
        self.avoid_vehicle_collision()
        
        self.total_colav_time += (time_lib.time_ns() - start_time)


    def equals(self, colavoidman):
        if isinstance(colavoidman, CollisionAvoider):
            for model in self.models:
                first_col_state = self.collisionavoider[model.id]
                second_col_state = colavoidman.collisionavoider[model.id]
                if not isinstance(second_col_state, CollisionState):
                    return False
                list = [
                    "currently_avoiding",
                    "currently_planned",
                    "scenario",
                    "position_lock",
                    "position_from_which_we_started_avoiding",
                    "state_from_which_we_started_avoiding",
                    "enemy_position_from_which_we_started_avoiding",
                    "phase",
                    "saved_future_waypoints",
                    "saved_past_waypoints",
                    "infinite_waypoint",
                    "enemy_is_external_vessel",
                    "point_to_crossover_collision",
                    "point_to_crossover_collision_distance",
                    "sim_controlled",
                ]
                for attribute in list:
                    first = str(first_col_state.__getattribute__(attribute))
                    second = str(second_col_state.__getattribute__(attribute))
                    if str(first) != str(second):
                        return False
        else:
            return False
        return True


