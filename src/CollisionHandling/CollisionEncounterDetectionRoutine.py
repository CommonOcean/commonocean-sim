__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

import os
from CollisionHandling.CollisionStateManagingObjects import CollisionState
from rules.common.utils_ship import *
from commonocean.scenario.obstacle import StaticObstacle, DynamicObstacle
from commonroad.geometry.shape import Rectangle, Circle
from commonocean.scenario.obstacle import ObstacleType
from commonocean.scenario.state import YPState, YPStateSIM, PMStateSIM
from rules.common.helper import *
from rules.common.ship import Ship
from rules.predicates.general_predicates_ship import GeneralPredicateCollection

def buffered_co_rules_value(returnvalue: Tuple[str , int],
                            ego: CollisionState,
                            other_vessel: CollisionState) -> bool:
    """
    This "ramp-up" wrapper wraps the response of the commonocean-rules library, requiring that co-rules gives the
    same response for a specific vessel consecutive number of times.
    This is thus a "stateful" function meaning that repeated calls to it may/will give different results.

    Note that this number of consecutive times is controlled by the colavoid->ramp_up_co_rules parameter
    Also note that any stand-on role will not be wrapped, meaning that if co-rules (returnvalue) detects any non-giveway
    scenario role, the co-rules signal (returnvalue) will immediatedly be returned as-is (unwrapped)

    :param returnvalue: The incoming co-rules signal to be wrapped: Tuple of format (scenario, is_ego_vessel_active_avoider)
    :param ego: CollisionState of the corresponding ego vessel.
    :param other_vessel: CollisionState of the other vessel
    :return: bool. True iff the incoming co-rules signal (returnvalue) has passed this ramp-up wrapper.
    """
    
    bufferobjects = {
                     "Headon":ego.headonbuffers[other_vessel],
                     "crossing":ego.crossingbuffers[other_vessel],
                     "overtaking": ego.overtakingbuffers[other_vessel],
                     'keep': ego.keepbuffers[other_vessel]
                     }
    
    if returnvalue is None:
        # returnvalue is None, so the rules library detected no collision encounter
        # Hence, we notify ALL wrappers that no collision has been detected for this simulation state.
        bufferobjects["overtaking"](False)
        bufferobjects["Headon"](False)
        bufferobjects["crossing"](False)
        bufferobjects['keep'](False)
        retsignal = False
        return retsignal

    # returnvalue is not None, so the rules library detected a collision encounter.
    # We notify the respective charge-up-down objects whether their associated collision encounter was
    # detected or not.
        
    if returnvalue[0] == 'crossing':
            if returnvalue[1]:
                # giveway crossing
                retsignal = bufferobjects['crossing'](True)
                bufferobjects['Headon'](False)
                bufferobjects['overtaking'](False)
                bufferobjects['keep'](False)
            else:
                # keep crossing
                bufferobjects['crossing'](False)
                bufferobjects['Headon'](False)
                bufferobjects['overtaking'](False)
                retsignal = bufferobjects['keep'](True)

    elif returnvalue[0] == 'overtaking':
        retsignal = bufferobjects['overtaking'](True)
        bufferobjects['crossing'](False)
        bufferobjects['Headon'](False)
        bufferobjects['keep'](False)
        
    elif returnvalue[0] == 'Headon':
        retsignal = bufferobjects['Headon'](True)
        bufferobjects['crossing'](False)
        bufferobjects['overtaking'](False)
        bufferobjects['keep'](False)
    else:
        raise ValueError("Invalid collision type")
    
    return retsignal

@staticmethod
def map_to_avoider_state(state: YPState, vessel) -> YPState:
    """
    This method maps the standart state to the state commonocean_rules so that it can be utilized
    :param state: The current state of the vessel
    :param vessel: The vessel
    :return: the mapped state
    """
    return YPState(position=state.position, orientation=vessel.heading, velocity=vessel.velocity,
                    time_step=state.time_step)


@staticmethod
def map_to_avoider_params(params) -> Dict:
    """
    Maps the vessel parameters to a dictionary

    :param params: Vessel parameter set in the commonocean object format
    """
    return {"a_max": params.a_max, "a_min": -0.05, "v_min": 0,
            "v_max": params.v_max, "t_react": 0}  
    # Note that the t_react is not used when we use directly the predicates. It is set to 0 as a dummy value


class CollisionEncounterRoutine:
    """
    Handles the wrapping of the commonocean-rules collision encounter detection

    CollisionAvoider
                |
                | (calls)
                |
                V
            -------- CollisionEncounterRoutine----------------
            |                                                |
            |            wraps:                              |
            |     commonocean-rules                          |
            |                                                |
            -------------------------------------------------

    """                                                         

    def __init__(self, dt: float): 
        """
        Initializes the CollisionEncounterRoutine and the underlying commonocean-rules library.
        
        :param dt: Time dt
        """
        
        ### Initializing commonocean_rules library for detecting collision encounters.
        config_path = os.path.dirname(os.path.abspath(__file__)) + "/../../install/commonocean_rules/rules/"  # Config file for commonocean_rules
        traffic_rules = load_yaml(config_path + "traffic_rules_ship.yaml")
        config = load_yaml(config_path + "config_ship.yaml")
        defaulted_traffic_rules_param = traffic_rules.get("traffic_rules_param")
        defaulted_traffic_rules_param['dt'] = dt
        constraints_param = create_constraint_param(config.get("constraint_param"))
        simulation_param = create_simulation_param(config.get("simulation_param"), dt)
        self.GPC = GeneralPredicateCollection(simulation_param, defaulted_traffic_rules_param, set(), constraints_param)
        self.delayed_countdown_base = None


    def check_avoidance_necessity_for_static(self, ego_vessel, collision_object: StaticObstacle) -> Tuple[str, bool]:
        """
        Checks the avoidance scenario of marine traffic against static objects.

        :param ego_vessel: SurfaceVessel which has to avoid :param collision_object:
        :param collision_object: The static obstacle against which collision possibility is checked
        :return: Which vessel has to be the active avoider and what avoidance scenario has to be solved:
        The return format is (scenario, is_ego_vessel_active_avoider)
        """

        # Creating objects for commonocean rules library
        ego_state = map_to_avoider_state(ego_vessel.state, ego_vessel)
        collision_object.initial_state.orientation = ego_state.orientation
        collision_object_state = collision_object.initial_state
        ego_params = map_to_avoider_params(ego_vessel.vessel_parameters)
        collision_object_params = {"a_max": 0, "a_min": 0, "v_min": 0,
                                   "v_max": 0, "t_react": 60} 

        ego_ship = Ship(ego_vessel.dynamic_obstacle.obstacle_shape, {0: ego_state}, ego_vessel.id,
                        obstacle_type=ObstacleType.UNKNOWN, vehicle_param=ego_params, vehicle_classification=None)

        if isinstance(collision_object.obstacle_shape, Rectangle):
            artificial_length = collision_object.obstacle_shape.length
        elif isinstance(collision_object.obstacle_shape, Circle):
            artificial_length = collision_object.obstacle_shape.radius * np.sqrt(2)
        else:
            raise ValueError("Obstacle Shape is neither Rectangle nor Circle")

        circle_approximation = Rectangle(length=artificial_length, width=artificial_length, orientation=0)
        collision_shape = circle_approximation
        other_ship = Ship(collision_shape, {0: collision_object_state}, collision_object.obstacle_id,
                          obstacle_type=ObstacleType.BUOY, vehicle_param=collision_object_params,
                          vehicle_classification=None)

        # with a static obstacle we only check overtaking
        overtaking = self.GPC.overtake(time_step=0, ship=ego_ship, other_ship=other_ship,
                                       operating_mode=OperatingMode.CONSTRAINT)
        
        if overtaking:
            return "overtaking", True
        return None, True
    
    
    def unwrapped_collision_encounter_detection(self, ego: CollisionState, other_vessel: CollisionState):
        """
        Performs a call to commonocean-rules to identify a potential collision encounter.

        :param ego: CollisionState wrapper of the vessel we check possible collisions scenarios of
        :param other_vessel: The CollisionState of the other vessel with which we check a collision encounter with the ego vessel
        :return: Which vessel has to be the active avoider and what avoidance scenario has to be solved: The return format is (scenario, is_ego_vessel_active_avoider)
        """
        
        # Reading inputs
        ego_vessel = ego.ego
        ego_state = ego_vessel.state
        other_state = other_vessel.wrapper.state

        # Creating objects required to speak with the methods of co-rules
        ego_params = map_to_avoider_params(ego_vessel.vessel_parameters)
        other_params = map_to_avoider_params(other_vessel.wrapper.vessel_parameters)
        ego_state = YPState(orientation=ego_vessel.heading,
                          velocity=ego_vessel.velocity,
                          time_step=ego_state.time_step,
                          position=ego_state.position)
        other_state = YPState(orientation=other_vessel.wrapper.heading,
                            velocity=other_vessel.wrapper.velocity,
                            time_step=other_state.time_step,
                            position=other_state.position)
        ego_ship = Ship(ego_vessel.dynamic_obstacle.obstacle_shape,
                        {0: ego_state},
                        1,
                        obstacle_type=ObstacleType.UNKNOWN,
                        vehicle_param=ego_params,
                        vehicle_classification=None
                        )
        other_ship = Ship(other_vessel.wrapper.dynamic_obstacle.obstacle_shape,
                          {0: other_state},
                          2,
                          obstacle_type=ObstacleType.UNKNOWN,
                          vehicle_param=other_params,
                          vehicle_classification=None
                          )

        # Context information for collision encounter methods possibly used in the future.
        additional_params = {
            "ego_vessel_pos": ego_state.position,
            "ego_vessel_glb_vec": ego_vessel.get_global_velocity_vector(),
            "ego_vessel_dynobst_length": ego_vessel.dynamic_obstacle.obstacle_shape.length,
            "other_vessel_pos": other_vessel.wrapper.position,
            "other_vessel_glb_vec": other_vessel.wrapper.get_global_velocity_vector(),
            "other_vessel_dynobst_length": other_vessel.wrapper.dynamic_obstacle.obstacle_shape.length,
            "ego_block_dist": ego.blocking_distance
        }

        # Evaluating the current state of the ego vessel:
        overtaking = self.GPC.overtake(time_step=0, ship=ego_ship, other_ship=other_ship,
                                       operating_mode=OperatingMode.MONITOR)
        crossing = self.GPC.crossing(time_step=0, ship=ego_ship, other_ship=other_ship,
                                     operating_mode=OperatingMode.MONITOR, additional_params=additional_params)
        keep = self.GPC.keep(time_step=0, ship=ego_ship, other_ship=other_ship,
                             operating_mode=OperatingMode.MONITOR)
        head_on = self.GPC.head_on(time_step=0,
                                   ship=ego_ship, other_ship=other_ship,
                                   operating_mode=OperatingMode.MONITOR, additional_params=additional_params)
        
        # Creating a return value
        returnvalue = None
        if keep: 
            # As documented in the commonocean_rules codebase,
            # the keep() predicate will evaluate to True for a crossing scenario in the keep-on mode.
            returnvalue =  "crossing", False  

        if crossing:
            returnvalue = "crossing", True
        
        if head_on:
            returnvalue =  "Headon", True

        if overtaking:
            returnvalue =  "overtaking", True

        return returnvalue
    

    def check_avoidance_scenario_for_vessels(self, ego: CollisionState,
                                             other_vessel: CollisionState,
                                             using_buffer : bool = False,
                                             ) -> Tuple[str, bool]:
        """
        Wraps the method unwrapped_collision_encounter_detection.

        Checks the avoidance scenario of marine traffic against other vessels (interactive or not)
        This method uses the commonocean-rules library. The output of commonocean-rules is then wrapped.
        This wrapping introduces two wrapping aspects:
        1. commonocean-rules not only has to report a collision encounter once, but k consecutive number of times
        before the SIM "acknowledgues" the collision encounter. This wrapper is called the "ramp-up" wrapper
        2. After it acknowledgues the collision encounter, the SIM does not immediatedly react to it.
        Instead, the SIM waits for a number of timesteps (delay) before reacting to the collision encounter with
        an avoidance maneuver. This wrapper is called the "delay" wrapper
        
        :param ego: CollisionState wrapper of the vessel we check possible collisions scenarios of
        :param other_vessel: SurfaceVessel or its Wrapper
        :param using_buffer: Indicates if the co-rules signal should be wrapped/delayed
        :return: Tuple of format (scenario, is_ego_vessel_active_avoider)
        """
        
        other_state = other_vessel.wrapper.state
        if other_state is None:
            return None, True
        
        # Asking co-rules
        returnvalue = self.unwrapped_collision_encounter_detection(ego, other_vessel)
        # The variable returnvalue now contains the encounter information from commonocean_rules.

        if not using_buffer:
            # In case we do not want to use the charge-up-down buffers, we now simply return the commonocean rules output:
            return returnvalue

        # Otherwise we now wrap the signal
        # The first (1) wrapper is checking if co-rules reports the same signal multiple times.
        # After passing this first wrapper, the detected collision encounter scenario is stored in the CollisionState of that respective vessel (i.e. ego.delayed_returnvalue)
        # The second (2) wrapper will then return this stored co-rules response after a delay.

        # Here we start already with the second "delay" wrapper (2):
        # We check, if we have already stored a co-rules response (if we have already passed the first wrapper)
        if not (ego.delayed_returnvalue is None):
            ego.delayed_countdown -= 1 
            # waiting for a delay
            if ego.delayed_countdown <= 0:
                # passed the second wrapper; returning co-rules response
                ego.delayed_countdown = self.delayed_countdown_base
                value = ego.delayed_returnvalue
                ego.delayed_returnvalue = None
                return value
            # Not enough time has passed yet: Responding with "No collision detected"
            return None, True

        # Wrapping component 1: "ramp-up" wrapper ensures that a signal is outputted only if it has been detected as a collision 
        # by co-rules for consecutive timesteps
        # This is to ensure that no false positives (collision is detected where there is none) occur. 
        retsignal = buffered_co_rules_value(returnvalue, ego, other_vessel)
        # retsignal now indicates if the wrapper is passed; returnvalue is unchanged and still contains the raw co-rules output

        if retsignal:
            # The signal has survived the "ramp-up" buffer:
            if self.delayed_countdown_base > 0:
                # We now pass the co-rules signal to the second wrapper
                ego.delayed_returnvalue = returnvalue
                return None, True
            else:
                # The second wrapper is disabled, hence we now return the signal 
                return returnvalue
        else:
            # Signal has not survived the first wrapper (yet).
            return None, True

    def equals(self, collisionencounterdetrout):
        if not isinstance(collisionencounterdetrout, CollisionEncounterRoutine):
            return False
        
        if not (self.GPC._simulation_param == collisionencounterdetrout.GPC._simulation_param):
            return False
        if not (self.GPC._traffic_rules_param == collisionencounterdetrout.GPC._traffic_rules_param):
            return False
