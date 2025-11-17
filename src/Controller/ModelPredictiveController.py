__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

import copy
from typing import List

from Util.MPCEdgeCaseHandling import check_edge_cases, preprocess_signal_and_state
import numpy as np
from Util.mpc_stepper import generate_stepper_lambda, yaw_model_commonocean_stepper
from Environment.SurfaceVessel import SurfaceVessel
from Controller.VesselController import HardcodedControlException, InsufficientControl, VesselController
import cvxpy as cp
from Util.Geometry import minkowski_distance, project_onto_waypoints
from Util.Geometry import dist
from Util.Utilities import attr_deep_compare, generate_buffer_object_counter, issue_warning
from commonocean.scenario.state import State




def check_convergence(inputs: np.ndarray, inputs2: np.ndarray) -> float:
    """
    Checks whether the MPC prediction signals input1 and input2 have converged (are similar).
    This method calculates the minkowski distance between the non-zero values of input1 and input2

    :param inputs: Signal Input 1
    :param inputs2: Signal Input 2
    """
    A_array = inputs
    B_array = inputs2
    maximallength = np.min((A_array.shape[1], B_array.shape[1]))
    A_array = A_array[:,:maximallength]
    B_array = B_array[:,:maximallength]

    return minkowski_distance(A_array, B_array)


def checkloss(xe, predreachstates) -> float:
    """
    Summarises the loss over all the currently predicted states.
    :param xe: The internal cvxpy states of the MPC controller
    :param predreachstates: The desired positions for the MPC to reach
    :returns Summarised loss:
    """
    cost = 0
    costarraydict = {}
    for t in range(2,len(predreachstates),1):
        costsum = cp.sum_squares((xe[:,t][0:2] - predreachstates[t-1]))
        costarraydict[t] = costsum
        cost += costsum

    return cost


def commonocean_state_to_system_state(state: State) -> List:
    """
    Converting a commonocean state to a system state vector for the yaw model.

    State vector consists of [x_pos , y_pos , phi , n]
    :param state: The state
    """

    artstate = [state.position[0], state.position[1], state.orientation, state.velocity]
    return artstate


class ModelPredictiveController(VesselController):
    """

    Controller using an MPC controller with exact linearisation
    """

    def __init__(self, vessel: SurfaceVessel, dt: float):
        """
        Contructor for controller

        :param vessel: The SurfaceVessel which the controller controlls
        :param dt: The timestep which the controller uses for its PIDs

        Punishing the time it takes to reach the waypoints + punishing input
        """

        super().__init__(vessel)
        
        # Essentials:
        self.dt = dt        # used system dt
        self.sim = None     # reference to simulator instance
        self.stepped = 0    # counter for control calls

        # Tracking for graphs
        self.cross_track_error = []
        self.signal_tracker = []

        # MPC prediction horizon
        self.num_mpc_steps_base =  None  # maximum size of the prediction horizon
        self.num_mpc_steps = self.num_mpc_steps_base   # current size of the prediction horizon
        self.buffered_inputs = [] # The actual MPC horizon. This array holds the predicted control signals the MPC produces.

        self.success = None # bool; indicates whether the last control step was successfully calculated 
        
        # MPC prediction frequency
        self.countdown_to_mpc_prediction_base = 0  # maximum amount of control outputs allowed to be being taken from the buffered control array without re-solving the MPC problem
        self.countdown_to_mpc_prediction = 0  # current amount of control outputs being taken from the buffered control array without re-solving the MPC problem
        self.input_access = 0           #  index in the buffered control array (prediction horizon) for what control signal to use of the MPC solution

        # Measuring whether MPC has converged 
        self.divergencethreshold = 0.01  # Threshold for the convergent score. Lower than that and it will count as convergent: Maximum minkowski difference between control signal allowed for the buffer be used. However, this has to hold convergent_steak_thshold times, see (*)
        self.convergent_streak = 0      # Number of times the MPC converged in a row
        self.convergent_steak_thshold = 8   # Threshold for the convergent streak: (*): At least convergent_steak_thshold times, minkowski difference criteria needs to hold (consecutively)
        self.mpc_divergence = []   # Recorded MPC loss differences (= "convergent score")
        self.lastcomparison = None  # Last output of MPC control for comparison (whether it converged)
        self.detection_4_cooldown_counter_base = 100  # Cooldown for detection 4
        
        # MPC Edge case detection
        self.small_yaw_deviation_from_path = 0.005  # We define this to be a 'small' orientation difference from a waypoint path. [rad]
        self.steps_det4_activates = None # Number of control calls it takes such that edge case detection 4 activates.
        self.expected_maximal_nominal_loss_scaling = 10  # Scale for the current num_mpc_steps to arrive at the maximum nominal loss.
        self.checking_scope_for_det4 = self.num_mpc_steps_base  # Defines how far back we check detection 4
        self.steps_det2_activates = None #  Number of control calls it takes such that edge case detection 2 activates.
        self.state_buffer_for_edgecase = []

        # MPC dimensionality
        self.state_dimensionaity = 4 # state is x_pos , y_pos , phi , n
        self.input_dimensionality = 2  # state is a_n , omega  (a_n is the directed acceleration, omega is the change in heading)
        
        # Controller parameter
        self.scaling_for_desired_v = 0.5
        self.desired_velocity = None # The velocity this controller aims the controlled vessel to have for the most time
        self.yaw_moment_max = self.controlled_vessel.parameters.w_max

        # Reference path variables: 
        self.pred_reachstates = []  # Desired states at a given timestep
        self.curvelinear_c = None   # Curve linear system
        self.waypoints = None       # Highlevel waypoints of controlled vessel 
        self.smoothed_predictedpoints = None # Smoothed desired states

        # MPC recorded 
        self.debugging_detailedlosses = []      # MPC loss recored
        self.read_xe = []                       # MPC States recorded 
        self.debugging_singlelosses = []
        
        # Internal delta t for MPC prediction (Delta t between states in the MPC horizon)     
        self.maximum_scaling_of_mpc_steps = 10  # Default value
        self.control_time_step = None # Internal stepping dt
        self.mpc_dt = None
        self.stabile_scaling_of_mpc_steps = 20 # Stable performing scaling of a dt=1.0 to a larger dt used by the stepping of the MPC 
        self.coverage_over_next_wp = None   #  Ratio of how much the next waypoint segment following the target waypoint is being covered by the prediction horizon
        self.fail_save_mpc_dt = None
        self.warn_save_mpc_dt = None
        
        # Linearisation variables and supplementary 
        self.previous_output = np.array([0,0], dtype=float)          # previous control signal u^*
        vel = self.controlled_vessel.state.velocity     # current v
        phi = self.controlled_vessel.state.orientation  # current phi
        pre_pxdot = np.cos(phi) * vel                   # current \dot{p_x}
        pre_pydot = np.sin(phi) * vel                   # current \dot{p_y}
        # \dot{x} of previous timestep
        self.previous_xdot_at_index0 = np.array([pre_pxdot,pre_pydot,0,0], dtype=float)

        #######################################################################################
        # Parameters for MPC edge case checks
        self.counter_stability_sanity_base = 5
        self.counter_stability_sanity_solved_base = self.counter_stability_sanity_base * 50
        self.maximumloss = 0
        self.previousstate_thisstate_close_base = self.num_mpc_steps_base
        self.complete_ue = []
        
        # Logic for MPC edge case checks (small state machines tracking possible states in which the vessel could get stuck). If the state machines
        # return True, then some values for the MPC controller are reset. This helps the MPC controller to resume expected operation.

        # Detection 1: 0pi->2pi angle discontinuity ! 
        self.buffer_for_det1 = None
        # Detection 2: Loss spikes! 
        self.buffer_for_det2 = None
        # Detection 3: States do not change
        self.buffer_for_det3 = None
        # Detection 4: Optimisation stops improving result !
        self.buffer_for_det4 = None
        # Detection 5:
        self.buffer_for_det5 = None
        
        self.first = False  # Flag turns to true when the controller has once been executed.
        self.hardcoded_output_sequence = None


    def initialise(self):
        """
        This method sets up this class.
        
        """
        if self.mpc_dt is None:
            self.control_time_step = self.dt
        else:
            self.control_time_step = self.mpc_dt
            
        self.num_mpc_steps = self.num_mpc_steps_base
        self.desired_velocity = self.controlled_vessel.parameters.v_max * self.scaling_for_desired_v  
        self.steps_det4_activates = 1.5*self.num_mpc_steps_base   # Number of control calls it takes such that edge case detection 4 activates.
        self.checking_scope_for_det4 = self.num_mpc_steps_base  # Defines how far back we check detection 4
        self.steps_det2_activates = 5*self.num_mpc_steps_base   #  Number of control calls it takes such that edge case detection 2 activates.
        self.counter_stability_sanity_base = 5
        self.counter_stability_sanity_solved_base = self.counter_stability_sanity_base * 50
        self.previousstate_thisstate_close_base = self.num_mpc_steps_base
        self.complete_ue = []
        a_max = self.controlled_vessel.parameters.a_max
        w_max = self.yaw_moment_max
        self.hardcoded_output_sequence = np.array([[a_max,  a_max,  a_max,  a_max,  a_max,  a_max,  a_max,  a_max,  a_max,  a_max,  a_max,  a_max],
                                                   [-w_max, -w_max, -w_max, -w_max, -w_max, -w_max, -w_max, -w_max, -w_max, -w_max, -w_max, -w_max]], dtype=float)
        # Detection 1: 0pi->2pi angle discontinuity ! 
        self.buffer_for_det1 = generate_buffer_object_counter(  first_calls=2,  # after the MPC buffer is filled, we test for edge cases with
                                                                                # faulty angle overflows. However, xe[:,0], xe[:,1] are pre-defined
                                                                                # so we wait for xe[:,0], xe[:,1] to be filled by MPC generated states.
                                                                first_charging_counter=0,
                                                                charging_counter=0,
                                                                cooldown_before_reactivation=self.num_mpc_steps_base,   # We wait for the whole MPC buffer
                                                                                                                        # to be replaced
                                                                times_nocharge_after_trigger_for_reactivation=0,
                                                                all_times_nocharge_for_reactivation=False
                                                                )
        # Detection 2: Loss spikes! 
        self.buffer_for_det2 = generate_buffer_object_counter(  first_calls=self.steps_det2_activates, # The MPC loss can only be compared (for spikes) after sufficient MPC 
                                                                                                       # controller signals have been produced. We want the comparison for the loss
                                                                                                       # to happen within normal controller operation, which we assume happens
                                                                                                       # if the MPC buffer has been completedly renewed compared to in the beginnning.
                                                                                                       # A buffer is completedly renewed after |prediction horizon| steps, and we
                                                                                                       # choose an empirical (arbitrary) multiplier for this: So we end up with
                                                                                                       # k * |prediction horizon|
                                                                first_charging_counter=0,
                                                                charging_counter=self.counter_stability_sanity_base, # If a significant amount of the MPC buffer is 'poisoned' with high-loss values, then 
                                                                                                                     # the buffer needs to be renewed and we assume it will not improve for the 
                                                                                                                     # remaining buffer. So it is a proportion of the MPC buffer size
                                                                cooldown_before_reactivation=self.counter_stability_sanity_solved_base,  # We choose a significant multiplier for the charging_counter value
                                                                                                                                         # for waiting until we can detect another edge case. This value has 
                                                                                                                                         # been found through experimentation
                                                                times_nocharge_after_trigger_for_reactivation=int(self.num_mpc_steps_base/2),   # Proof is needed that a significant proportion of the MPC buffer
                                                                                                                                                # can again be filled with good values. We argue that after
                                                                                                                                                # half the buffer size, we are willing to accept.

                                                                all_times_nocharge_for_reactivation=True
                                                                )
        # Detection 3: States do not change
        self.buffer_for_det3 = generate_buffer_object_counter(  first_calls=10*self.num_mpc_steps_base,   # Similar to det2, only after sufficient amount of complete 're-fillings'
                                                                                                          # of the MPC buffer, the vessel is not depended on the initial state. Hence we use
                                                                                                          # a multiplier of the MPC buffer capacity
                                                                first_charging_counter=0,
                                                                charging_counter=self.previousstate_thisstate_close_base,    # Similar to det2, we wait for the MPC buffer to be sufficiently filled with
                                                                                                                             # 'bad' values
                                                                cooldown_before_reactivation=self.previousstate_thisstate_close_base*2,  # An experimental value found
                                                                times_nocharge_after_trigger_for_reactivation=int(self.num_mpc_steps_base/2),   # Similar to det2, a fraction of the MPC buffer
                                                                all_times_nocharge_for_reactivation=True
                                                                )
        
        # Detection 4: Optimisation stops improving result !
        self.buffer_for_det4 = generate_buffer_object_counter(  first_calls=2,  # Same reasoning as for det1.
                                                                first_charging_counter=0,
                                                                charging_counter=self.num_mpc_steps_base,   # Experimental value
                                                                cooldown_before_reactivation=self.detection_4_cooldown_counter_base, # Experimental value
                                                                times_nocharge_after_trigger_for_reactivation=2,  # Experiementally found
                                                                all_times_nocharge_for_reactivation=True   # Experiementally found
                                                                )
        self.buffer_for_det5 = generate_buffer_object_counter(  first_calls=0,  
                                                        first_charging_counter=0,
                                                        charging_counter=20,   
                                                        cooldown_before_reactivation=20, 
                                                        times_nocharge_after_trigger_for_reactivation=0,  
                                                        all_times_nocharge_for_reactivation=False,
                                                        all_times_charge_for_activation=True 
                                                        )


    def deep_copy(self):
        """
        Creates an equivalent instance of this controller
        :returns: Controller instance
        """

        self.curvelinear_c = None
        controlled_vessel = self.controlled_vessel
        self.controlled_vessel = None
        
        ret = copy.deepcopy(self)

        self.controlled_vessel = controlled_vessel

        return ret
    
    def set_waypoints(self, waypoints: np.ndarray):
        """
        Updating waypoint dependent controller parameters. 
        These include:
            - The dt interval of the internal predicted states of the mpc
            - The curve linear coordinate system which is built on top of the high level waypoints
        """
        self.waypoints = waypoints
        
        minimum_wp_distance = np.linalg.norm(self.controlled_vessel.passed_waypoint - self.controlled_vessel.next_waypoint)
            
        if self.mpc_dt is None:
            
            # Updating the internal dt interval used by the MPC controller. The internal delta t used for MPC needs to be chosen such that
            # the range of the prediction horizon only cover approximatedly the next two waypoint line segments. 
            # One of the reasons is to avoid that the set of desired positions 'skip' a waypoint line segment which the MPC controller then would ignore.
        
            
            if self.controlled_vessel.next_waypoint_index < np.array(self.controlled_vessel.waypoints).shape[0]-1: 
                # Next waypoint is not the last one
                minimum_wp_distance += np.linalg.norm(self.controlled_vessel.waypoints[self.controlled_vessel.next_waypoint_index] - \
                                                    self.controlled_vessel.waypoints[self.controlled_vessel.next_waypoint_index+1] )*self.coverage_over_next_wp
            suggested_control_time_step = np.max([(minimum_wp_distance / (self.num_mpc_steps-1)) / self.desired_velocity , self.dt])
            
            # Catching cases were the suggested control_time_step is too large. In these cases, we either set it to a moderate multiple
            # of the self.control_time_step in the previous MPC call or to a moderate multiple of the system dt.
            if suggested_control_time_step > self.stabile_scaling_of_mpc_steps*self.control_time_step:
                self.control_time_step = self.maximum_scaling_of_mpc_steps*self.dt
            else:
                self.control_time_step = suggested_control_time_step
        else:
            # Checking if we are allowed to change the mpc_dt
            
            if self.fail_save_mpc_dt == True:
                if self.controlled_vessel.next_waypoint_index < np.array(self.controlled_vessel.waypoints).shape[0]-1: 
                    # Next waypoint is not the last one
                    minimum_wp_distance += np.linalg.norm(self.controlled_vessel.waypoints[self.controlled_vessel.next_waypoint_index] - \
                                                    self.controlled_vessel.waypoints[self.controlled_vessel.next_waypoint_index+1] )*self.coverage_over_next_wp
                    if minimum_wp_distance > self.control_time_step*(self.num_mpc_steps-1) * self.desired_velocity:
                        suggested_control_time_step = np.max([(minimum_wp_distance / (self.num_mpc_steps-1)) / self.desired_velocity , self.dt])
                        # MPC will be overwritten
                        
                        if self.warn_save_mpc_dt == True:
                            issue_warning("The MPC horizon size condition mentioned in the config yaml in the coverage_over_next_wp attribute has been violated.\n Because fail_save_mpc_dt is set to True, the MPC delta t is overwritten.");

                        # Catching cases were the suggested control_time_step is too large. In these cases, we either set it to a moderate multiple
                        # of the self.control_time_step in the previous MPC call or to a moderate multiple of the system dt.
                        if suggested_control_time_step > self.stabile_scaling_of_mpc_steps*self.control_time_step:
                            self.control_time_step = self.maximum_scaling_of_mpc_steps*self.dt
                        else:
                            self.control_time_step = suggested_control_time_step
                    else:
                        self.control_time_step = self.mpc_dt
                else:
                    self.control_time_step = self.mpc_dt
            else:
                if self.warn_save_mpc_dt == True:
                    if self.controlled_vessel.next_waypoint_index < np.array(self.controlled_vessel.waypoints).shape[0]-1: 
                        # Next waypoint is not the last one
                        minimum_wp_distance += np.linalg.norm(self.controlled_vessel.waypoints[self.controlled_vessel.next_waypoint_index] - \
                                                        self.controlled_vessel.waypoints[self.controlled_vessel.next_waypoint_index+1] )*self.coverage_over_next_wp
                        if minimum_wp_distance > self.control_time_step*(self.num_mpc_steps-1) * self.desired_velocity:
                            issue_warning("The MPC horizon size condition mentioned in the config yaml in the coverage_over_next_wp attribute has been violated.\n Because fail_save_mpc_dt is set to False, this is only a warning.");
                    
                self.control_time_step = self.mpc_dt
            
        # The buffer needs to reset if waypoints change. The buffered control is assumed to stem from the previous waypoints
        # but as this method is called due to a change in the target waypoint, the current buffer has to be thrown away  
        self.reset_mpc_buffer()

    def reset_mpc_buffer(self):
        """
        Deletes any 'memory' of the MPC for future predicted states. 
        It prevents the MPC from drawing from pre-computed control actions of the prediction horizon.
        """
        self.convergent_streak = 0
        self.input_access = 0 
        self.countdown_to_mpc_prediction = 0
        if self.sim:
            if self.sim.verbose:
                print("MPC buffer of vessel " +str(self.controlled_vessel)+ " has been resetted")
            
    def update_after_waypoint(self):
        """
        The method is called, whenever the vessel reaches a new waypoint. 
        This also automatically happens whenever the collision avoider re-positions the waypoints. Hence, the
        curve linear coordinate system is re-computed.
        """
        
        waypoints = self.controlled_vessel.waypoints
        self.set_waypoints(waypoints)

    def fall_back_pred_stepper(self) -> List[np.ndarray]:
        """
        This method is a fallback for generating future points with a spline.
        This method generates points to be reached by the MPC by simply placing upcoming points on the paths connecting the
        waypoints

        :return: A list of desired positions to reach
        """
        usedindex = self.controlled_vessel.next_waypoint_index 
        currentposition = self.controlled_vessel.position 

        # Project current vessel position onto the waypoint path
        projected_current_position , _ =  project_onto_waypoints(currentposition,
                                                            self.controlled_vessel.waypoints[self.controlled_vessel.next_waypoint_index-1], 
                                                            self.controlled_vessel.next_waypoint,
                                                            None)
        a = [projected_current_position]
        for wp in self.controlled_vessel.waypoints[usedindex:]:
            a.append(wp)
        
        # We are now building the set of desired positions the MPC controller is supposed to reach as close as possible.
        # We do this by taking the first point projected_current_position and traversing a specific, equidistant distance along the 
        # waypoint path
     
        predicted_positions = [projected_current_position]

        length_forward = 0
        breaked = False
        for _ in range(self.num_mpc_steps-1):
            if breaked:
                break

            # We head along the waypoint path at least self.num_mpc_steps number of times
            # The current step is a specific distance longer along the waypoint path than the last step.
            # This specific distance is the distance we desire the vessel to go in the time the controller takes 
            # for its internal stepping. So specific distance = self.desired_velocity * self.control_time_step
            length_forward += self.desired_velocity * self.control_time_step  # demanded length of that mpc step

            # For this current 'length_forward' distance, we now determine the relevant line segment, and on it, the desired point 
            accumulated_length = 0
            for idx in range(1,len(a),1):
                # We loop through the line segments and 'accumulate' length 
                accumulated_length += np.linalg.norm(a[idx] - a[idx-1],2)
                
                if idx == len(a)-1:  # no overshooting over the last wp, they just accumulate there
                    length_for_this_segment = length_forward - np.sum([np.linalg.norm(a[v] - a[v-1],2) for v in range(1,idx,1)])
                    if np.linalg.norm(a[-1] - a[-2]) < length_for_this_segment:
                        # We are over the last waypoint

                        # Safe overshooting distance:
                        overshoot_dist = (self.desired_velocity * self.control_time_step * self.num_mpc_steps / 2)
                        additionaldistance = np.min([overshoot_dist, (length_for_this_segment - np.linalg.norm(a[-1] - a[-2]))])
                        direction_vector = (a[-1] - a[-2]) / np.linalg.norm(a[-1] - a[-2])
                        direction_vector = direction_vector * additionaldistance
                        predicted_positions.append(a[-1] + direction_vector )
                
                # If now this accumulated length is longer than the length_forward, then we have found our relevant line segment
                if accumulated_length > length_forward:
                    # Now we still need to find the exact position on that line segment (= desired position) 
                    
                    relevant_idx = idx
                    length_for_this_segment = length_forward - np.sum([np.linalg.norm(a[v] - a[v-1],2) for v in range(1,relevant_idx,1)])
                    direction_vector = (a[relevant_idx] - a[relevant_idx-1]) / np.linalg.norm(a[relevant_idx] - a[relevant_idx-1])
                    new_point = direction_vector * length_for_this_segment + a[relevant_idx-1]
                    predicted_positions.append(new_point)
                    break

        if len(predicted_positions) > 0:
            while len(predicted_positions) < self.num_mpc_steps:
                predicted_positions.append(predicted_positions[-1])
        else:
            predicted_positions.append(self.controlled_vessel.waypoints[-1])

        return predicted_positions

    def building_mpc_constraints_and_cost(self,
                                          crst:List[cp.constraints.Constraint],
                                          previous_state: np.ndarray,
                                          initial_state: np.ndarray,
                                          xe: cp.Variable,
                                          ue: cp.Variable,
                                          cystepperfornextx,
                                          maximum_acceleration: float) -> cp.Expression:
        """
        Building
            - a list of cvxpy constraints which encode the yaw vessel dynamics and its vessel constraints.
            - the term of the loss function.

        :param crst: Constraint list, which is being filled 
        :param previous_state: Previous state of the vessel
        :param initial_state: Current state of the vessel
        :param xe: cvxpy list state
        :param ue: cvxpy list input
        :param cystepperfornextx: Lambda Function: Stepper used to map from state x_i to state x_i+1 with control input u_i
        :param maximum_acceleration: Maximum acceleration allowed
        :return: The cost term
        """

        if np.equal(previous_state,initial_state).all():
            # If previous_state = initial_state (current state) then this is the first time the controller was called
            # In that case, we use a modified version of the current state as the previous state.
            # The reasoning is that in the stepper, the term previous_state-current_state would cause problems if the result is zero.
            initial_state_prime = np.copy(initial_state)
            initial_state_prime[0] -= 0.01
            initial_state_prime[1] -= 0.01
            crst += [xe[:,1] == initial_state] # Start state
            crst += [xe[:,0] == initial_state_prime] # Start state
        else:
            crst += [xe[:,0] == previous_state] # Start state
            crst += [xe[:,1] == initial_state]
        
        crst += [ue[:, 0] == self.previous_output]
        crst += [ue[:, 1] == self.previous_output]

        ############### Main problem formulation
        cost = 0
        # We now use exactly as many MPC steps as we actually have desired position states (= len(self.pred_reachstates))
        usedN = len(self.pred_reachstates)
        
        # The vessel is currently at state x_t, in the previous timestep it was at state x_t-1:
        # This means that the following identities hold:
        # xe[:,0] corresponds to x_t-1
        # xe[:,1] corresponds to x_t
        # xe[:,2] corresponds to x_t+1  (the first predicted state)
        # xe[:,3] corresponds to x_t+2  (the second predicted state)
        # ...
        # xe[:,usedN-1]

        for t in range(2,usedN,1):
            if t != 2 or t != 3:
                crst += [   
                            xe[:,t] == cystepperfornextx(xe[:,t-1],ue[:,t]),
                            ue[:,t][0] <= maximum_acceleration, # capped input
                            ue[:,t][0] >= -maximum_acceleration, # capped input
                            ue[:,t][1] >= -self.yaw_moment_max,
                            ue[:,t][1] <= self.yaw_moment_max,
                            # Positive velocity. Vessel should not go backwards
                            xe[:,t][3] >= 0,
                            #cp.norm2(ue[0,t] - ue[0,t-1]) <= 0.1
                    ]
            if t == 2:
                # cvxpy workaround that requires to set the first xe state specifically 
                crst += [   

                            xe[:,t] == cystepperfornextx(initial_state,ue[:,2]),
                            
                            # capped input
                            ue[:,t][0] <= maximum_acceleration,
                            ue[:,t][0] >= -maximum_acceleration, 
                            ue[:,t][1] >= -self.yaw_moment_max, 
                            ue[:,t][1] <= self.yaw_moment_max,
                            
                            # Positive velocity. Vessel should not go backwards
                            xe[:,t][3] >= 0,
                            #cp.norm2(ue[0,t] - self.previous_output) <= 0.1
                        ]
            elif t == 3:
                # cvxpy workaround that requires to set the second xe state specifically 
                crst += [   

                            xe[:,t] == cystepperfornextx(xe[:,2],ue[:,3]),
                            
                            # capped input
                            ue[:,t][0] <= maximum_acceleration,
                            ue[:,t][0] >= -maximum_acceleration, 
                            ue[:,t][1] >= -self.yaw_moment_max, 
                            ue[:,t][1] <= self.yaw_moment_max,
                            
                            # Positive velocity. Vessel should not go backwards
                            xe[:,t][3] >= 0,
                            #cp.norm2(ue[0,t] - ue[:,2]) <= 0.1
                        ]

            # Cost that the reachstates are reached. We only penalize the position
            cost = cost + cp.sum_squares((xe[:,t][0:2] - self.pred_reachstates[t-1])) 
        
        return cost

    def log_solution(self, ue: List[cp.Variable],xe: List[cp.Variable]):
        """
        Logs the output of the cvxpy calculation and the resulting loss value from the output

        :param ue: cvxpy list of control inputs
        :param xe: cvxpy list of states
        """

        # Logging loss and control input for edge case detection and final plots
        self.debugging_detailedlosses.append(  checkloss(xe.value,self.pred_reachstates).value  )

        # Logging single loss
        xdiff = np.linalg.norm(xe.value[:,1][0:2] - self.pred_reachstates[0][0:2] , 2) # = x_t - x_t^p
        self.debugging_singlelosses.append( xdiff  )

        # Logging input
        self.complete_ue.append(ue.value)


    def fill_mpc_buffer(self, ue: List[cp.Variable]):
        """
        The variable self.buffered_inputs is prepared with control values from ue
        """
        usedDT = self.control_time_step

        idx = 0
        ue = ue.value
        self.buffered_inputs = np.zeros(shape=(ue.shape[0], self.countdown_to_mpc_prediction_base))
        
        assert( (self.countdown_to_mpc_prediction*self.dt)  <  (self.control_time_step * self.num_mpc_steps_base), "The parameter countdown_to_mpc_prediction_base is too high: Read carefully the description of the parameter.")
        
        while True:   # range(self.buffered_inputs.shape[1]):
            selectedindex = int(idx * self.dt / usedDT) + 2

            if selectedindex >= ue.shape[1] or idx >= self.buffered_inputs.shape[1]:
                break
            
            if ue.shape[1] <= selectedindex:
                break
            
            signalforidx = ue[:,selectedindex]
            self.buffered_inputs[0, idx] = signalforidx[0]
            self.buffered_inputs[1, idx] = signalforidx[1]
            idx += 1
        
        self.input_access = 0
        

    def check_solution(self, ue: List[cp.Variable], xe: List[cp.Variable]):
        """
        We check whether the MPC problem is satisfyingly solved. If not, then we downgrade the problem 
        to a smaller prediction horizon.

        :param ue: cvxpy list of control inputs
        :param xe: cvxpy list of states
        """
        self.success = True
        
        self.read_xe = xe.value

        if ue.value is None:
            self.success = False
        if not self.success:
            self.reset_mpc_buffer()
            print("Downgrading control")
            raise InsufficientControl("No valid control signal solution from cvxpy solver")


    def check_buffer_usage(self, ue: List[cp.Variable]):
        """
        We now test if the MPC prediction is similar to earlier iterations. 
        If that is the case, then we put all the control signals produced from an MPC prediction horizon
        into a buffer. Subsequent calls to the control_input() method will simply draw from this buffer instead of
        again solving the whole MPC instance.
        Also; if the MPC predictions are similar to earlier iterations, we increase a previously decreased prediction horizon.

        :param ue: cvxpy list of control inputs
        """

        # Sanity check that the demanded number of buffered states to be used is not larger than the buffer size
        if not self.countdown_to_mpc_prediction_base * self.dt * 1.2 < self.num_mpc_steps_base * self.control_time_step: #, "Check configuration: countdown_to_mpc_prediction_base is too large!"
            return
        
        # In any case, this method is called when the MPC problem is freshly calculated, 
        # so we use the first control signal of the signal buffer in any case
        self.input_access = 0

        divergence = -1

        # Obtaining divergence score:
        if not (self.lastcomparison is None):
            divergence = np.sum(check_convergence(ue.value, self.lastcomparison))
            self.mpc_divergence.append(divergence)
        self.lastcomparison = ue.value

        # Checking if divergence is low enough:
        # We test if (1) divergence is low enough and (2) this has been the case self.convergent_steak_thshold times
        if divergence < self.divergencethreshold and divergence != -1:
            self.convergent_streak += 1
            if self.convergent_streak >= self.convergent_steak_thshold:
                
                # Divergence is low enough. 
                # So we 
                # - allow/increase buffer usage (if MPC horizon is sufficiently large)
                # - (re)increase MPC horizon if if was decreased in the past 

                if self.num_mpc_steps == self.num_mpc_steps_base: 
                    # MPC horizon is at its maximum
                    if self.countdown_to_mpc_prediction < self.countdown_to_mpc_prediction_base:
                        # Here we activate the use of the buffer
                        if self.sim.verbose:
                            print("Using buffer.")
                        self.countdown_to_mpc_prediction = self.countdown_to_mpc_prediction_base

                # If divergence is low: We (re)establish the full MPC horizon (if it has been decreased.)
                if self.num_mpc_steps < self.num_mpc_steps_base:
                    if self.sim.verbose:
                        print("Upgrading control.")
                    self.num_mpc_steps += 1
        else:
            # Divergence is not low enough
            self.reset_mpc_buffer()


    def control_input(self, *kwargs) -> np.ndarray:
        """
        Control with integrating desired heading

        :param kwargs: Input of the control_input method signature.
        :returns Control signal:
        """
        # Obtaining used variables
        self.stepped += 1
        usedDT = self.control_time_step  # The used timestep
        maximum_acceleration = self.controlled_vessel.parameters.a_max # Used acc
        current_state = self.controlled_vessel.state # Used current state
        output = None  # This variable will hold the returned signal
        

        got_output = False
        while not got_output:
            try:
                # Due to the nature of the MPC controller, we can buffer control signals over the prediction horizon
                # If configured as such, we fill the buffer once with control signals and then take control signals from that
                # buffer without re-solving the MPC problem. Only when the buffer is used up, we fill it again with an 
                # invocation of the MPC solver. The buffer is used up iff. the used access index for the buffer is greater
                # than the size of the buffer: self.input_access >= self.buffered_inputs.shape[1]

                if self.countdown_to_mpc_prediction==0 or self.input_access >= self.buffered_inputs.shape[1]-1:
                    # The prediction horizon is depleted, or this method was called the very first time.
                    # So we now solve the MPC problem.

                    # Resetting the list which stores the predicted states
                    self.pred_reachstates = []

                    # We now build a list of states the MPC has to reach. This list is then stored in self.pred_reachstates
                    self.pred_reachstates = self.fall_back_pred_stepper()

                    # Converting our current state into a system state vector x to be used in Ax+Bu
                    initial_state = np.array(commonocean_state_to_system_state(current_state), dtype=float)
                    previous_state = self.controlled_vessel.obtain_previous_state()
                    previous_state = np.array(commonocean_state_to_system_state(previous_state), dtype=float)
                    
                    # Checks if the controller is stuck. If that is the case various countermeasures are undertaken
                    if check_edge_cases(self, initial_state, previous_state):
                        raise HardcodedControlException("Switching to hardcoded sequence")
                    
                    # Formulate the solver variables  
                    xe = cp.Variable((self.state_dimensionaity, self.num_mpc_steps)) # States
                    ue = cp.Variable((self.input_dimensionality, self.num_mpc_steps )) # inputs: a_n , w

                    # Preprocess states and inputs for numeric instabilities
                    preprocess_signal_and_state(initial_state, previous_state)
                    
                    # Stepper function "cystepperfornextx" for a specific linearised state x^* and Delta t. 
                    # This stepper function can then be called with input controls to get the respective new state
                    cystepperfornextx = generate_stepper_lambda(previous_state, initial_state,self.previous_output, usedDT)


                    ########### Building the state constraint list:
                    crst = []
                    cost = self.building_mpc_constraints_and_cost(crst,previous_state,initial_state,xe,ue, cystepperfornextx,maximum_acceleration)

                    # Solving the formulated problem with a solver
                    d_objective = cp.Minimize(cost)
                    problem = cp.Problem(d_objective, constraints=crst)
                    
                    try:
                        problem.solve(solver=cp.GUROBI,verbose=False)
                    except Exception as e:
                        # We don't case what error occurred, we are in any case left with no other choice than to try again
                        print(str(e))
                        self.success = False

                    ############# Signal post processing #############################################################
                    #
                    #  We now check if the signal produced by the cvxpy solver meets sufficient quality requirements.
                    #  We check for:
                    #       1. The cvxpy solver has actually solved the MPC problem. If that is not the case we
                    #          reattempt to solve the problem with a smaller prediction horizon. The prediction horizon
                    #          will be increased again when the MPC problem seems stable enougth to be reliably solved. 
                    #       2. We test if the signal of the MPC prediction is similar to earlier iterations. 
                    #          If that is the case, then we use not only the first control signal produced from an MPC 
                    #          prediction horizon but also the second or third ...
                    # 
                    
                    # We check whether cvxpy has solved the MPC problem. 
                    # If not, then an exception is triggered after which cvxpy attempts to solve the MPC problem
                    # for a smaller prediction horizon size
                    self.check_solution(ue,xe)

                    # The MPC buffer is filled
                    self.fill_mpc_buffer(ue)

                    # Log cvxpy solution
                    self.log_solution(ue,xe)

                    # We determine how much of the predicted control inputs (stored in buffered_inputs) can be safely used.
                    # The amount of predicted control signals suited for use is then stored in the variable countdown_to_mpc_prediction.
                    # As an additional side-effect, if check_buffer_usage() finds that more than one predicted control input can be used, 
                    # then this indicates that (currently) cvxpy can adequatedly solve the MPC problem, hence the prediction horizon size 
                    # is increased (if it was decreased in the past)
                    # Note that only future calls of control_input() will be calculated with that increased prediction horizon size. 
                    self.check_buffer_usage(ue)

                else:   
                    # This else branch is visited if the MPC does not have to be resolved but instead, control signals are drawn from the buffer.
                    # So no MPC problem is solved but instead the access index for the control buffer array is increased:
                    # The controller outputs the control signal self.buffered_inputs[index] from the buffer array.
                    # The buffer is used 'countdown_to_mpc_prediction' number of times
                    self.countdown_to_mpc_prediction -= 1
                    self.input_access += 1
                    self.debugging_singlelosses.append(self.debugging_singlelosses[-1])

                # Drawing from buffer
                if self.input_access >= self.buffered_inputs.shape[1]:
                    got_output = False
                else:
                    got_output = True
                    output = self.buffered_inputs[:,self.input_access] 

            except InsufficientControl as i:
                # cvxpy failed to solve the MPC problem, hence we retry to solve it with a reduced horizon
                self.num_mpc_steps -= 2
                self.previous_output = output = np.array([0.0,0.0], dtype=float) 

                if self.num_mpc_steps < self.num_mpc_steps_base // 2 - 2:
                    raise Exception("No controlling possible!")
                got_output = False
            except HardcodedControlException as i:
                got_output = True
                output = self.buffered_inputs[:,0]
            else:
                # This is updating the variables required for the linearisation point x* = x_t-1
                if got_output:
                    assert (not output is None), "An unknown edgecased occurred. The output signal could not be assigned."
                    self.previous_output = output

        # Preventing influence on the buffered_input array
        o_output = np.copy(output)

        self.track_control_data(o_output)
        
        return o_output  #  = (phi, n)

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


    def equals(self, controller):
        if (controller is None ) or not isinstance(controller, ModelPredictiveController):
            return False
        if not attr_deep_compare(self.buffer_for_det1, controller.buffer_for_det1):
            return False
        if not attr_deep_compare(self.buffer_for_det2, controller.buffer_for_det2):
            return False
        if not attr_deep_compare(self.buffer_for_det3, controller.buffer_for_det3):
            return False
        if not attr_deep_compare(self.buffer_for_det4, controller.buffer_for_det4):
            return False
        if not attr_deep_compare(self.buffer_for_det5, controller.buffer_for_det5):
            return False
        if not np.allclose(np.array(self.cross_track_error), np.array(controller.cross_track_error), atol = 1e-5):
            return False
        if not np.allclose(np.array(self.signal_tracker), np.array(controller.signal_tracker), atol = 1e-5):
            return False
        if not attr_deep_compare(self.mpc_divergence, controller.mpc_divergence):
            return False
        if not attr_deep_compare(self.steps_det4_activates, controller.steps_det4_activates):
            return False
        if self.success != controller.success:
            return False
        if not attr_deep_compare(self.input_access, controller.input_access):
            return False
        if not attr_deep_compare(self.convergent_streak, controller.convergent_streak):
            return False

        if not attr_deep_compare(self.convergent_steak_thshold, controller.convergent_steak_thshold):
            return False
        if not np.allclose(np.array(self.pred_reachstates), np.array(controller.pred_reachstates), atol = 1e-5):
            return False

        if not np.allclose(np.array(self.debugging_detailedlosses), np.array(controller.debugging_detailedlosses), atol = 1e-5):
            return False
        if not np.allclose(np.array(self.read_xe), np.array(controller.read_xe), atol = 1e-5):
            return False

        if not np.allclose(np.array(self.debugging_singlelosses), np.array(controller.debugging_singlelosses), atol = 1e-5):
            return False

        if not attr_deep_compare(self.control_time_step, controller.control_time_step):
            return False
        if not attr_deep_compare(self.mpc_dt, controller.mpc_dt):
            return False
            return False
        if self.num_mpc_steps_base != controller.num_mpc_steps_base:
            return False
        if self.dt != controller.dt:
            return False
        if not np.all(self.hardcoded_output_sequence == controller.hardcoded_output_sequence):
            return False
        if self.first != controller.first:
            return False
        if self.scaling_for_desired_v != controller.scaling_for_desired_v:
            return False
        
        if not np.all(self.previous_xdot_at_index0 == controller.previous_xdot_at_index0) or \
            self.maximum_scaling_of_mpc_steps != controller.maximum_scaling_of_mpc_steps:
            return False
        
        return True

