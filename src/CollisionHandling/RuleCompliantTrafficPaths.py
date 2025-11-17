__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

import numpy as np

from CollisionHandling.CollisionAvoiderManager import CollisionState, WrapperclassDynamicObstacle
from Util.Geometry import a_is_left_of_b, is_b_behind_a_by_this_much
from commonocean.scenario.obstacle import StaticObstacle
from Environment.PathGenerator import construct_diving_in_waypoints
from Util.Geometry import angle_bet_vecs, \
    construct_parallel_waypoint_list, get_intersect
from Util.Geometry import dist
from rules.common.helper import *
from rules.common.utils_ship import *
from commonroad.geometry.shape import Rectangle, Circle

from Util.Utilities import generate_buffer_object_counter


def releasing_from_avoidance(ego: CollisionState):
    """
    This method is called when the collision avoidance maneuver is over.
    It releases any position lock and reenables scanning for the next collision avoidance.

    :param ego: The ColState of the vessel
    """
    ego.currently_avoiding = False
    ego.phase = 0
    ego.enemy_is_external_vessel = False
    ego.avoided += 1
    
    
def resets_globally_currently_convergent(ego: CollisionState):
    """
    Resets/initializes the charge-up-down object for handling the convergence on the waypoint path for the passed vessel

    :param ego: The passed collision state
    """
    ego.converged_on_angle_chargeupdown = generate_buffer_object_counter(
                                    0,
                                    ego.angle_stability_t,
                                    0,
                                    0,
                                    0,
                                    False,
                                    True)
    ego.is_globally_currently_convergent = False

class RuleCompliantTrafficPaths:
    """
    This collision avoider is avoiding obstacles through hard coded collision avoidance paths.
    These hard coded collision paths are adapted based on the orientation, velocity and position of the
    avoiding vessel and its social vessel. 


    """

    def __init__(self, obstacles: np.ndarray, dt: float):
        """
        Class constructor for RuleCompliantTrafficPaths.
        A collision avoider manager is necessary to use this class. 
        In that context, note that the self.collman reference needs to be set after instantiation
        before it is actually used in collision avoidance.

        :param obstacles: Numpy array of static obstacles
        :param dt: DT used in the simulation stepping
        
        """

        self.obstacles = obstacles  # (Dynamic) obstacle list to avoid 
        self.obstacle_collision_objects = []   # Shape objects for dynamic obstacles 
        self.dt = dt        # dt of simulation

        for obstacle in self.obstacles:  # Holds the collision objects of all obstacles
            if obstacle.collision_object.type == 'Polygon':
                self.obstacle_collision_objects.append(obstacle.collision_object)
            else:
                self.obstacle_collision_objects.append(obstacle.collision_object.geoms[0])
                self.obstacle_collision_objects.append(obstacle.collision_object.geoms[1])

        self.collman = None # Reference to collision manager


    def perform_collision_avoidance_against_statics(self, ego: CollisionState, static_obstacle: StaticObstacle):
        """
        Builds a collision avoidance path for avoiding static obstacles.
        The avoidance path is an overtaking path with the static obstacle being handles as another vessel.
        This other vessel has
            - velocity 0
            - the same orientation as the ego vessel
        
            
        :param ego: CollisionState of the ego vessel
        :param static_obstacle: The obstacle the ego vessel needs to circumvent.
        
        """
        # TODO: test this

        avoider = self
        current_vehicle = ego.ego

        # calculating avoiding distance
        if isinstance(static_obstacle.obstacle_shape, Rectangle):
            avoiding_distance = static_obstacle.obstacle_shape.width / 2 + 3
        elif isinstance(static_obstacle.obstacle_shape, Circle):
            avoiding_distance = static_obstacle.obstacle_shape.radius + 3
        else:
            avoiding_distance = 5
        avoiding_distance += current_vehicle.dynamic_obstacle.obstacle_shape.width

        new_waypoints = []  # TODO: link to overtake routin
        
        new_waypoints = self.collman.insert_waypoints_for_collision(current_vehicle.waypoints,
                                                                    new_waypoints,
                                                                    current_vehicle.next_waypoint_index, current_vehicle)
        current_vehicle.waypoints = new_waypoints
        current_vehicle.next_waypoint = current_vehicle.waypoints[current_vehicle.next_waypoint_index]

    
    def _execute_crossing_phase0(self, ego: CollisionState, other: CollisionState) -> np.ndarray:
        """Initial phase for the overtaking encounter

        :param ego: State of the ego vessel
        :param other: State of the social vessel
        :returns: Waypoint array to insert
            
        """
        
        
        colliding_vehicle_pos = other.wrapper.state.position
        created_waypoints = []
        scale = lambda v, f: (v / np.linalg.norm(v)) * f
        own_vehicle_vector = ego.ego.get_global_velocity_vector()

        # Constructing parameters alpha_c1 and d_c1
        first_vector = colliding_vehicle_pos - ego.ego.position
        alphac1 = self.collman.crossing_evading_angle
        rotate_in_time_distance = (alphac1 / ego.ego.maximum_yaw_rate) * ego.ego.get_controller().desired_velocity * 1.5 
        d_c_1 = rotate_in_time_distance
        
        # Crafting a vector for W_c,1
        first_vector_rotateconstructed_with_enemyvessel = scale(first_vector, d_c_1)
        
        # We now find out whether we rotate by alphac1 or by the angle to the other vessel (what ever is larger)
        # If the line between ego and the other vessel is not yielding a large enough turning angle for the ego vessel,
        # then we construct a waypoint along the velocity vector of the ego rotated by the hardcoded alphac1 angle self.collman.crossing_evading_angle:
        if angle_bet_vecs(first_vector_rotateconstructed_with_enemyvessel , own_vehicle_vector) < self.collman.crossing_evading_angle:
            # We use the hardcoded alphac1 angle to rotate
            rotation_angle_for_first_waypoint = self.collman.crossing_evading_angle
            c, s = np.cos(-rotation_angle_for_first_waypoint), np.sin(-rotation_angle_for_first_waypoint)
            R = np.array(((c, -s), (s, c)), dtype=float)
            first_vector = np.matmul(R, ego.wrapper.get_global_velocity_vector())
            first_vector = scale(first_vector, d_c_1)
        else:
            # We use the constructed waypoint (line between ego and other vessel) to rotate
            first_vector = first_vector_rotateconstructed_with_enemyvessel

        # Building the second waypoint: Completing a 90 deg turn to the right for the ego vessel
        rotation_angle = -np.pi / 2
        c, s = np.cos(rotation_angle), np.sin(rotation_angle)
        R = np.array(((c, -s), (s, c)), dtype=float)
        second_vector = np.matmul(R, own_vehicle_vector) # rotating the current velocity vector
        second_distance = self.collman.infinityscaling 
        second_vector_internal = scale(second_vector, second_distance) # turning this second waypoint into an unreachable waypoint
        second_vector = second_vector_internal + first_vector
        created_waypoints.append(ego.ego.position + first_vector)
        
        secondwaypoint = ego.ego.position + second_vector
        created_waypoints.append(secondwaypoint)
        
        # As this last waypoint is an unreachable waypoint, it has to be referenced in the ego.infinite_waypoint structure 
        ego.infinite_waypoint = secondwaypoint
        
        new_waypoints = np.concatenate((ego.ego.waypoints[:ego.ego.next_waypoint_index], [ego.ego.position],
                                            created_waypoints))
        # One non_infinity_wp_added waypoints has been added (not counting the ego.ego.position waypoint)
        ego.non_infinity_wp_added = 1
        self.collman.logcolstate(ego, "t0",[ego.ego.position, other.wrapper.position])
        self.collman.logcolstate(ego, "W_c_1", [new_waypoints[-2]])
        
        return new_waypoints


    def _execute_overtaking_phase0(self, ego: CollisionState, other: CollisionState) -> np.ndarray:
        """Initial phase for the overtaking encounter

        :param ego: State of the ego vessel
        :param other: State of the social vessel
        :returns: Waypoint array to insert
            
        """
        
        # Extracting parameters
        own_vehicle_pos = ego.ego.state.position
        colliding_vehicle_pos = other.wrapper.state.position
        own_vehicle_vector = ego.wrapper.get_global_velocity_vector()
        colliding_vehicle_vector = ego.wrapper.get_global_velocity_vector()
        distance = ego.wrapper.dynamic_obstacle.obstacle_shape.width * 2 + ego.wrapper.dynamic_obstacle.obstacle_shape.width * 2    # = d_o,1
        created_waypoints = []  # This array will be filled up with avoider waypoints to be integrated into the waypoints
        scale = lambda v, f: (v / np.linalg.norm(v)) * f
        
        # Building a safety-distance collision vector lines orthogonal to the other vessel
        # We have four possible paths we can take. An overtake path to the left, an overtake path to the right
        # and for each side we can either construct the avoidance path via the angle or the safety distance criterion.
        # This brings us to four possible constructions. We will now determine which of these criterions apply.

        # Preparation for the safety distance construction: Constructing the safety distance bar
        c, s = np.cos(np.pi / 2), np.sin(np.pi / 2)
        R = np.array(((c, -s), (s, c)), dtype=float) # Rotation matrix
        collision_bar = np.matmul(R, colliding_vehicle_vector)  # vector to construct points to the left and right of the colliding vessel 
        minimum_avoiding_angle = self.collman.overtaking_evading_angle
        
        # We now prepare waypoints constructed with the safety-distance criterion (guaranteing that at least the minimum safety distance is kept)
        # If we later find that these waypoints yield a larger avoidance angle we will then use them.
        point1vec = - scale(collision_bar, distance)
        point2vec = - point1vec
        point1 = colliding_vehicle_pos + point1vec # Overtake path to the left
        point2 = colliding_vehicle_pos + point2vec # Overtake path to the right

        # Checking if the other vessel is turning left or right relative to the ego vessel
        is_turning_left = not a_is_left_of_b( colliding_vehicle_vector, own_vehicle_vector)

        # Selecting left or right
        if is_turning_left:
            # Other vessel is turning right, so we head to the left
            first_waypoint = point1
            ego_heads_to_left = True
        else:
            first_waypoint = point2
            ego_heads_to_left = False

        # measuring angle we would have with the safety-distance option.
        detected_angle = angle_bet_vecs(first_waypoint-own_vehicle_pos , own_vehicle_vector)
        if minimum_avoiding_angle > detected_angle:
            # The angle constructed through the safetydistance construction yields a smaller angle than the pre-set overtake angle.
            # Hence we use the minimum_avoiding_angle angle to construct a new waypoint
            
            # We construct the new waypoint through a vector from the ego vessel to the other vessel.
            # We rotate it by minimum_avoiding_angle either to the left or to the right 
            vector = colliding_vehicle_pos - own_vehicle_pos

            # Here we find out whether we have to overtake to the left or the right depending on where to other vessel is pointing to
            if ego_heads_to_left:
                c, s = np.cos(minimum_avoiding_angle), np.sin(minimum_avoiding_angle)
                R = np.array(((c, -s), (s, c)), dtype=float)
                new_vector = np.matmul(R, vector)  # rotate vector by evading_angle
            else:
                c, s = np.cos(-minimum_avoiding_angle), np.sin(-minimum_avoiding_angle)
                R = np.array(((c, -s), (s, c)), dtype=float)
                new_vector = np.matmul(R, vector)  # rotate vector by evading_angle

            # Finding the point perpendicular to the other vessel to which the ego vessel should arrive with the
            # minimum angle of minimum_avoiding_angle
            new_waypoint = get_intersect(own_vehicle_pos, own_vehicle_pos + new_vector, colliding_vehicle_pos, colliding_vehicle_pos + point1)
        else:
            # Otherwise, we use waypoint constructed through the safety-distance construction
            new_waypoint = first_waypoint
        
        created_waypoints.append(own_vehicle_pos)
        created_waypoints.append(new_waypoint)
        self.collman.logcolstate(ego, "W_o,1",[new_waypoint])

        # We now construct a parallel waypoint path which we follow until the next phase triggers
        followingposition = own_vehicle_pos + own_vehicle_vector * 1000  # The value 1000 does not have any significant influence on the simulator, as it will be scaled up to infinity anyway
        parallel_waypoint_list = construct_parallel_waypoint_list(
            own_vehicle_pos,
            followingposition,
            new_waypoint,
            self.collman.infinityscaling)
        
        # We join the created avoidance waypoints into an array which is returned
        created_waypoints = np.concatenate((created_waypoints , parallel_waypoint_list[1:]))
        
        # An unreachable waypoint is created, thus it has to be added to the egoobject.infinite_waypoint structure
        ego.infinite_waypoint = parallel_waypoint_list[-1]
        
        new_waypoints = np.concatenate((ego.ego.waypoints[:ego.ego.next_waypoint_index],
                                        created_waypoints))
        # One non_infinity_wp_added waypoints has been added (not counting the ego.ego.position waypoint)
        ego.non_infinity_wp_added = 1
        self.collman.logcolstate(ego, "t0",[ego.ego.position, other.wrapper.position])
        self.collman.logcolstate(ego, "W_o_1", [new_waypoints[-2]])
        
        return new_waypoints
    
    def _execute_headon_phase0(self, ego: CollisionState, other: CollisionState) -> np.ndarray:
        """Initial phase for the headon encounter

        :param ego: State of the ego vessel
        :param other: State of the social vessel
        :returns: Waypoint array to insert
            
        """
        
        own_vehicle_pos = ego.ego.state.position
        colliding_vehicle_pos = other.wrapper.state.position
        infinityscaling = self.collman.infinityscaling
        
        
        created_waypoints = []  # This array will be filled up with avoider waypoints to be returned
        scale = lambda v, f: (v / np.linalg.norm(v)) * f

        # For the headon case, we simply avoid by steering self.collman.headon_evading_angle to the right
        evading_angle = self.collman.headon_evading_angle 
        vector = colliding_vehicle_pos - own_vehicle_pos
        c, s = np.cos(evading_angle), np.sin(evading_angle)
        R = np.array(((c, -s), (s, c)), dtype=float)
        new_vector = np.matmul(R, vector)  # rotate vector by evading_angle

        new_vector = scale(new_vector, infinityscaling)  # scale it
        first_waypoint = new_vector + own_vehicle_pos   # calculate the first waypoint position
        
        created_waypoints.append(own_vehicle_pos)
        created_waypoints.append(first_waypoint)
        
        new_waypoints = np.concatenate((ego.ego.waypoints[:ego.ego.next_waypoint_index],
                                created_waypoints))
        ego.non_infinity_wp_added = 0 # No non-infinity-waypoints added yet (not counting the ego.ego.position waypoint)
        self.collman.logcolstate(ego, "t0", [ego.ego.position])
        
        return new_waypoints
            

    def handle_versus_other_vessel(self, ego: CollisionState, other: CollisionState, scenario: str):
        """
        Performs the first phase of the given collision scenario.
        The collision avoidance happens through creating and moving waypoints, which is what this method does.

        :param ego: Own vessel (wrapper)
        :param other: Encountering vessel (wrapper)
        :param scenario: The scenario identified with the rules library
        
        """

        # Updating the CollisionState of the ego vessel
        ego.scenario = scenario
        ego.enemy = other
        ego.currently_avoiding = True

        # We now insert the created avoidance waypoints into the list of already existing waypoints
        # We form a new complete array of waypoints consisting of old previous waypoints
        # and the new avoidance waypoints
        if scenario == "Headon":
            new_waypoints = self._execute_headon_phase0(ego,other)

        elif scenario == "overtaking":
            new_waypoints = self._execute_overtaking_phase0(ego,other)
            
        elif scenario == "crossing":
            new_waypoints = self._execute_crossing_phase0(ego, other)
        else:
            raise ValueError("A unknown collision scenario "+ str(scenario)+ " is used in handle_versus_other_vessel")
        
        # Save current waypoints for later reconstruction
        ego.saved_past_waypoints = np.concatenate((ego.ego.waypoints[:ego.ego.next_waypoint_index],
                                                   [ego.ego.position]))
        ego.saved_future_waypoints = ego.ego.waypoints[ego.ego.next_waypoint_index:]

        # The waypoints are updated for the vessel
        ego.ego.waypoints = new_waypoints
        ego.ego.next_waypoint = ego.ego.waypoints[ego.ego.next_waypoint_index]

        # The CollisionState object now recieves some final context information about the current avoidance situation.
        ego.position_from_which_we_started_avoiding = ego.ego.position
        ego.enemy_position_from_which_we_started_avoiding = other.wrapper.position
        ego.phase = 1
        ego.state_from_which_we_started_avoiding = ego.ego.state
        
        # The vessel is now informed about the updated waypoint list
        ego.ego.update_waypoint()

        
    def _execute_headon_phase1(self, ego: CollisionState):
        """
        A specific collision avoidance phase
        
        """
        
        #### ---- Checking if phase condition holds ----
        
        # A minimum distance is being travelled away from the start of avoiding 
        enemy_vessel = ego.enemy
        # Creating parameter d_{h,1} = d_h_1
        d_h_1 = ego.ego.dynamic_obstacle.obstacle_shape.length+ego.ego.dynamic_obstacle.obstacle_shape.width
        # We now check for 2 requirements: First, a certain distance needs to be crossed since the last waypoint, 
        # and secondly, no collision scenario must be detected. If both requirements are met, the next avoidance phase triggers 
        # and the next avoidance waypoint is constructed.
        if dist(ego.ego.position,
                ego.position_from_which_we_started_avoiding) > d_h_1:
            collisionscenario = self.collman.coll_encounter_routine.check_avoidance_scenario_for_vessels(ego, enemy_vessel, False)
            if collisionscenario is None:
                
                #### ---- Phase condition holds. We now create insertion waypoints -----

                self.collman.logcolstate(ego, "t1",[ego.ego.position])
                
                ego.phase = 2
                ego.infinite_waypoint = None

                # We construct a path for the ego vessel parallel to the original path
                parallel_waypoint_list = construct_parallel_waypoint_list(
                    ego.position_from_which_we_started_avoiding,
                    ego.enemy_position_from_which_we_started_avoiding,
                    ego.ego.position,
                    self.collman.infinityscaling)
                
                new_waypoints = np.concatenate((ego.saved_past_waypoints, parallel_waypoint_list))
                ego.non_infinity_wp_added += 1 # keeping track of how many avoidance waypoints are added

                ego.ego.waypoints = new_waypoints
                ego.ego.next_waypoint = ego.ego.waypoints[ego.ego.next_waypoint_index]
                ego.ego.update_waypoint()

    def _execute_headon_phase2(self, ego: CollisionState):
        """
        A specific collision avoidance phase
        
        """
        
        #### ---- Checking if phase condition holds ----
        
        # Vessel is now traveling in parallel to the vector from the position of the ego vessel and the other vessel
        # when the head-on situation started.
        other = ego.enemy
        is_currently_convergent = np.abs(angle_bet_vecs(ego.ego.next_waypoint - ego.ego.passed_waypoint , ego.ego.get_global_velocity_vector() )) < self.collman.convergent_on_line_angle
        ego.is_globally_currently_convergent = ego.is_globally_currently_convergent or ego.converged_on_angle_chargeupdown(is_currently_convergent)
        if ego.is_globally_currently_convergent:
            # Creating d_{h,2}
            d_h_2 = self.collman.headon_behind_distance
            if self.collman.headon_behind_distance is None:
                d_h_2 = ego.ego.dynamic_obstacle.obstacle_shape.length * 2
            if is_b_behind_a_by_this_much(ego.ego.position, other.wrapper.position, ego.ego.get_global_velocity_vector(),
                            distance=d_h_2):
                
                #### ---- Phase condition holds. We now create insertion waypoints -----
                
                self.collman.logcolstate(ego, "t2",[ego.ego.position])
                resets_globally_currently_convergent(ego)
                
                merge_waypoints = construct_diving_in_waypoints(ego.ego,
                                                                ego.position_from_which_we_started_avoiding,
                                                                ego.enemy_position_from_which_we_started_avoiding,
                                                                other.wrapper.dynamic_obstacle.obstacle_shape.length
                                                                )

                original_waypoints =  np.concatenate((ego.saved_past_waypoints,  ego.saved_future_waypoints))
                # We select the order in which the dive-in waypoints are inserted such that the vessel's dive-in path
                # is not too step 

                # Previously, ego.non_infinity_wp_added waypoints have been added
                previously_inserted_waypoints = ego.ego.waypoints[-ego.non_infinity_wp_added-1:-1]
                insert_waypoints = np.concatenate( [previously_inserted_waypoints, 
                                                    merge_waypoints])
                
                # The created avoidance waypoints are now inserted into the original waypoints
                new_waypoints = self.collman.insert_waypoints_for_collision(
                                    original_waypoints,
                                    insert_waypoints, # merge_waypoints,
                                    len(ego.saved_past_waypoints) ,
                                    ego.ego
                                )

                ego.ego.waypoints = new_waypoints
                ego.ego.next_waypoint = ego.ego.waypoints[ego.ego.next_waypoint_index]
                ego.ego.update_waypoint()
                ego.phase = 3

    def _execute_overtaking_phase1(self, ego: CollisionState):
        """
        A specific collision avoidance phase
        
        """
        if np.array_equal( ego.ego.next_waypoint, ego.infinite_waypoint):
            ego.phase = 2

    def _execute_overtaking_phase2(self, ego: CollisionState):
        """
        A specific collision avoidance phase
        
        """
        
        #### ---- Checking if phase condition holds ----
        
        # We now check for the requirements as mentioned in the ISM paper for a stable angle and the is_behind criterion 
        other = ego.enemy
        is_currently_convergent = np.abs(angle_bet_vecs(ego.ego.next_waypoint - ego.ego.passed_waypoint , ego.ego.get_global_velocity_vector() )) < self.collman.convergent_on_line_angle
        ego.is_globally_currently_convergent = ego.is_globally_currently_convergent or ego.converged_on_angle_chargeupdown(is_currently_convergent)
        if ego.is_globally_currently_convergent:
            
            # Creating parameter d_obs
            d_obs = ego.ego.dynamic_obstacle.obstacle_shape.length * 2 
            if  is_b_behind_a_by_this_much(ego.ego.position, other.wrapper.position, ego.ego.get_global_velocity_vector(),
                                distance=d_obs):
                
                #### ---- Phase condition holds. We now create insertion waypoints -----
                
                self.collman.logcolstate(ego, "t2",[ego.ego.position, other.wrapper.position])
                # Resetting converged_on_angle_chargeupdown 
                resets_globally_currently_convergent(ego)
                # All conditions hold for the next phase to start
            
                # we are now in front of the other vessel
                merge_waypoints = construct_diving_in_waypoints(ego.ego,
                                                                ego.position_from_which_we_started_avoiding,
                                                                ego.enemy_position_from_which_we_started_avoiding,
                                                                other.wrapper.dynamic_obstacle.obstacle_shape.length
                                                                )
                
                original_waypoints = np.concatenate((ego.saved_past_waypoints,  ego.saved_future_waypoints))

                # Previously, ego.non_infinity_wp_added waypoints have been added. This is noted down in the datastructure
                previously_inserted_waypoints = ego.ego.waypoints[-ego.non_infinity_wp_added-1:-1]
                insert_waypoints = np.concatenate( [previously_inserted_waypoints, 
                                                    merge_waypoints])
                
                # We select the order in which the dive-in waypoints are inserted such that the vessel's dive-in path
                # is not too step 
                new_waypoints = self.collman.insert_waypoints_for_collision(
                                    original_waypoints,
                                    insert_waypoints, #merge_waypoints,
                                    len(ego.saved_past_waypoints) ,
                                    ego.ego
                                )

                ego.ego.waypoints = new_waypoints
                ego.ego.next_waypoint = ego.ego.waypoints[ego.ego.next_waypoint_index]
                ego.ego.update_waypoint()
                ego.phase = 3

    def _execute_crossing_phase1(self, ego: CollisionState):
        """
        A specific collision avoidance phase
        
        """
        if np.array_equal(ego.ego.next_waypoint, ego.infinite_waypoint):
            ego.phase = 2
    
    def _execute_crossing_phase2(self, ego: CollisionState):
        """
        A specific collision avoidance phase
        
        """
        
        #### ---- Checking if phase condition holds ----
        
        other = ego.enemy
        d_c_2 = self.collman.crossing_right_distance
        if d_c_2 is None:
            d_c_2 = ego.ego.dynamic_obstacle.obstacle_shape.length * 2
        is_currently_convergent = np.abs(angle_bet_vecs(ego.ego.next_waypoint - ego.ego.passed_waypoint , ego.ego.get_global_velocity_vector() )) < self.collman.convergent_on_line_angle
        ego.is_globally_currently_convergent = ego.is_globally_currently_convergent or ego.converged_on_angle_chargeupdown(is_currently_convergent)
        # Two conditions are checked here: First, if the angle is convergent, second, the is_behind condition is checked.
        if is_b_behind_a_by_this_much(ego.ego.position, other.wrapper.position, ego.ego.get_global_velocity_vector(), distance=d_c_2) and ego.is_globally_currently_convergent:
            if ego.is_globally_currently_convergent:
                
                #### ---- Phase condition holds. In this case we do not create insertion waypoints but simply go to the next phase which then creates insertion waypoints -----
                
                ego.phase = 3
                resets_globally_currently_convergent(ego)

    def _execute_crossing_phase3(self, ego: CollisionState):
        """
        A specific collision avoidance phase
        
        In this phase, the avoiding vessel travels along the initial direction (when the collision avoidance started)
        The parallel traversal will take as long as it has to. Hence we need an infinite waypoint.
        This unreachable waypoint will be rotated such that it leads the ego parallel to its original path
        This is a 90 deg rotation to the left.
        
        """
        
        #### ---- No checking if phase condition holds. This has been checked by traversing through the previous phase ----
        
        other = ego.enemy
        scale = lambda v, f: (v / np.linalg.norm(v)) * f
        next_waypoint = ego.ego.position 
        next_waypoint_vec = ego.ego.waypoints[-1] - ego.ego.waypoints[-2]
        next_waypoint_vec = scale(next_waypoint_vec, self.collman.infinityscaling)
        c, s = np.cos(np.pi/2), np.sin(np.pi/2)
        R = np.array(((c, -s), (s, c)), dtype=float)
        next_waypoint_vec = np.matmul(R,next_waypoint_vec)
        wp_ninty_deg_up_inf = next_waypoint + next_waypoint_vec
        created_waypoints = [ wp_ninty_deg_up_inf] 
        ego.infinite_waypoint = wp_ninty_deg_up_inf     

        # We fusion the newly created points
        new_waypoints = np.concatenate((ego.ego.waypoints[:ego.ego.next_waypoint_index], [ego.ego.position],
                                        created_waypoints))

        ego.ego.waypoints = new_waypoints
        ego.ego.next_waypoint_index += 1
        ego.ego.next_waypoint = ego.ego.waypoints[ego.ego.next_waypoint_index]

        # Another non_infinity_wp_added waypoints has been added
        ego.non_infinity_wp_added += 1

        ego.ego.update_waypoint()

        self.collman.logcolstate(ego, "t2",[ego.ego.position, other.wrapper.position])
        ego.phase = 4
        
    def _execute_crossing_phase4(self, ego: CollisionState):
        """
        A specific collision avoidance phase
        
        """
        if np.array_equal(ego.ego.next_waypoint, ego.infinite_waypoint):
            ego.phase = 5
        
    def _execute_crossing_phase5(self, ego: CollisionState):
        """
        A specific collision avoidance phase
        
        We wait until (1) a certain distance has been covered since the last phase and (2) until the vessel is aligned on the avoiding waypoint path
        and (3) until the ego vessel is behind the other vessel
        Then the next phase triggers
        
        """

        
        #### ---- Checking if phase condition holds ----
        
        other = ego.enemy
        d_c_3 = self.collman.crossing_last_segment 
        if d_c_3 is None:
            d_c_3 = ego.ego.dynamic_obstacle.obstacle_shape.length * 2
        is_currently_convergent = np.abs(angle_bet_vecs(ego.ego.waypoints[-1] - ego.ego.waypoints[-2] , ego.ego.get_global_velocity_vector() )) < self.collman.convergent_on_line_angle
        ego.is_globally_currently_convergent = ego.is_globally_currently_convergent or ego.converged_on_angle_chargeupdown(is_currently_convergent)
        # Checking if the ego vessel has travelled sufficiently far from the last waypoints & the angle difference is sufficiently small
        if ego.is_globally_currently_convergent and is_b_behind_a_by_this_much(ego.ego.position, other.wrapper.position, ego.ego.get_global_velocity_vector(), distance=d_c_3):
            
            #### ---- Phase condition holds. We now create insertion waypoints -----
            
            ego.phase = 6
            
            self.collman.logcolstate(ego, "t3",[ego.ego.position, other.wrapper.position])
            resets_globally_currently_convergent(ego)
            
            # Dive in waypoints are generated here
            merge_waypoints = construct_diving_in_waypoints(ego.ego,
                                        ego.ego.waypoints[-2],
                                        ego.ego.waypoints[-1],
                                        other.wrapper.dynamic_obstacle.obstacle_shape.length
                                        )
            # We form the list of waypoints the vessel originally (without any avoidance) would have used
            original_waypoints = np.concatenate(    
                    (ego.saved_past_waypoints,  ego.saved_future_waypoints))
            
            # Previously, ego.non_infinity_wp_added many waypoints have been added.
            previously_inserted_waypoints = ego.ego.waypoints[-ego.non_infinity_wp_added-1:-1]
            insert_waypoints = np.concatenate( [previously_inserted_waypoints, 
                                                    merge_waypoints])
            # insert_waypoints now hold the waypoints created through the collision avoidance. These have to now be integrated

            new_waypoints = self.collman.insert_waypoints_for_collision(original_waypoints,
                                                                        insert_waypoints,  #merge_waypoints,
                                                                        len(ego.saved_past_waypoints),
                                                                        ego.ego)

            ego.ego.waypoints = new_waypoints
            ego.ego.next_waypoint = ego.ego.waypoints[ego.ego.next_waypoint_index]
            ego.ego.passed_waypoint = ego.ego.waypoints[ego.ego.next_waypoint_index-1]
            ego.ego.update_waypoint()

    def handle_next_phase_against_vessels(self, ego: CollisionState):
        """
        Handles the next phases for all avoidance scenarios.
        
        :param ego: Representing object of avoiding vessel
        """
        
        # In case the ego is a keep-on vessel, it will simply travel to its position lock
        if not ego.first_is_active:
            if np.array_equal(ego.ego.passed_waypoint, ego.position_lock):
                # As soon as the keep-on vessel has arrived at the position lock, 
                # its avoidance maneuver is now marked as completed.
                releasing_from_avoidance(ego)
                return
            
        # In case the ego is a give-way vessel, we have three possibilities of avoiding: Headon, overtake of crossing.
        # Look into the method docs for a description of the phases
        
        if ego.scenario == "Headon":
            other = ego.enemy
            if ego.phase == 1:
                self._execute_headon_phase1(ego)
            elif ego.phase == 2:
                self._execute_headon_phase2(ego)
            elif ego.phase == 3:
                if np.array_equal(ego.ego.passed_waypoint, ego.position_lock):
                    # The avoiding vessel has reached its last avoidance waypoint, hence the avoidance is finished.
                    releasing_from_avoidance(ego)

        elif ego.scenario == 'overtaking':
            other = ego.enemy
            if ego.phase == 1:
                self._execute_overtaking_phase1(ego)
            elif ego.phase == 2:
                self._execute_overtaking_phase2(ego)
            elif ego.phase == 3:
                if np.array_equal(ego.ego.passed_waypoint, ego.position_lock):
                    # Final avoidance waypoints has been reached.
                    releasing_from_avoidance(ego)

        elif ego.scenario == "crossing":
            other = ego.enemy
            if ego.phase == 1:
                self._execute_crossing_phase1(ego)
            elif ego.phase == 2:
                self._execute_crossing_phase2(ego)
            elif ego.phase == 3:
                self._execute_crossing_phase3(ego)
            elif ego.phase == 4:
                self._execute_crossing_phase4(ego)
            elif ego.phase == 5:
                self._execute_crossing_phase5(ego)
            elif ego.phase == 6:
                if np.array_equal(ego.ego.passed_waypoint, ego.position_lock):
                    # Final avoidance waypoints has been reached.
                    releasing_from_avoidance(ego)
                    