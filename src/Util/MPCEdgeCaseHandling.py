__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

from Util.Geometry import get_vector_from_orientation
import numpy as np


def detection_4(colman_reference) -> bool:
    """
    Edge case detection to check whether the control is stuck:
    Detects whether the vessel fails to perfectly match the desired waypoint path over a long time (when it should have had the opportunity to)

    :param colman_reference: Reference to the CollisionAvoider
    :return: bool whether the controller is stuck
    """

    self = colman_reference
    # We only start checking edge case 4, if we already have completed a number of control calls.
    if len(self.debugging_detailedlosses) < self.steps_det4_activates :
        return False
    
    # Calculating the amount of loss normal for the vessel. 
    # More loss would mean that the MPC should still try to correct the vessel towards to waypoint path.
    expected_maximal_nominal_loss = self.num_mpc_steps*self.expected_maximal_nominal_loss_scaling
    
    
    for i in range(2,self.checking_scope_for_det4):
        lossdiff = np.abs(self.debugging_detailedlosses[-i] - self.debugging_detailedlosses[-i + 1])
        if expected_maximal_nominal_loss > lossdiff:
            pass
        else:
            # If the loss difference between any previous 20 calls to the MPC is higher then the expected_maximal_nominal_loss, then we know
            # that the MPC controller is actually optimizing / changing the states, so the controller is likely the process of correcting the
            # vessels trajectory  
            return False
        
        # If any of the losses in the det4 detection scope are smaller then expected_maximal_nominal_loss, then we also know that we have at some
        # point reached the waypoint path line segment, which hints that the MPC is working as desired
        if self.debugging_detailedlosses[-i+1] < expected_maximal_nominal_loss:
            return False
    
    # In case we do have a loss higher then expected_maximal_nominal_loss and the loss does not change, then the MPC's job is to correct 
    # for that. This is done by control outputs which should steer the vessel back into a waypoint line segment. However, as the losses are 
    # not changing, the vessel is not currently moving towards a waypoint segment, as otherwise the difference in losses would be significant.
    # The only other option left is that the vessel is moving in parallel to the waypoint path. So, the only option left for the MPC controller
    # to correct for the current deviation is to rotate the vessel (outputting yaw rate != 0). 
    # If also this is not the case, the MPC controller is clearly not doing anything to perfectly to match the waypoint segments.
    for uesamples in self.complete_ue[-self.checking_scope_for_det4:]:
        for uesample in uesamples:
            if uesample[1] / self.yaw_moment_max > self.small_yaw_deviation_from_path:
                return False
    
    return True

def preprocess_signal_and_state(initial_state: np.ndarray, previous_state: np.ndarray):
    """
    Modifies the MPC parameters such that when states at t and t+1 are equal, a difference is enforced between those states
    such that the linearization does not fail
    
    :param initial_state: Initial state as vector
    :param previous_state: Previous state as vector
    """
    if np.equal(previous_state,initial_state).all() or ( previous_state[3] == 0 and initial_state[3] == 0 ) :
        # set the vessel to have driven at 1m/dt
        velocityvector = get_vector_from_orientation(initial_state[2])
        new_previous_position = np.array([initial_state[0],initial_state[1]]) - velocityvector
        previous_state[0] = new_previous_position[0]
        previous_state[1] = new_previous_position[1]
        previous_state[3] = 1.0
        initial_state[3] = 1.0 
        

def check_edge_cases(mpc_reference, initial_state: np.ndarray, previous_state: np.ndarray) -> bool:
    """
    Checks if the MPC does not behave as desired i.e. is in a "trapped state". 
    If such a "trapped state" is identified, one of the following things happens depending on how "trapped" the state is:
    
    - The linearisation point for u is set to 0 (i.e. the variable self.previous_output)
    - The linearisation point for x (the last state) is set to 0. This is the passed previous_state
    - The buffer is filled with a hardcoded sequence of control signals with which it is hoped that the vessel can "free"
    itself from the stuck MPC state

    :param colman_reference: Reference to the MPC
    :param initial_state: Initial state of the vessel in the system format
    :param previous_state: Previous state of the vessel in the system format. This object may be changed if we are in a "trapped state".
    :return: True if -as a last resort- a hardcoded sequence is now the control signal
    """
    
    self = mpc_reference
    
    # Detection 1: 0pi->2pi angle discontinuity !   
    trigger_det1_buffered = self.buffer_for_det1(np.abs(initial_state[2] - previous_state[2]) > np.pi)
    if trigger_det1_buffered:
        # reaction for edge case 1: 
        previous_state[2] = initial_state[2]

    # Detection 2: Loss spikes! # TODO: dumb! test for removal
    if len(self.debugging_detailedlosses) > self.steps_det2_activates :
        trigger_det2 = self.debugging_detailedlosses[-1] > self.debugging_detailedlosses[1] * 50
    else:
        trigger_det2 = False
    trigger_det2_buffered = self.buffer_for_det2(trigger_det2)
    if trigger_det2_buffered:
        # reaction for edge case 2: 
        previous_state[2] = initial_state[2]
        self.previous_output = np.array([0,0], dtype=float) 

    if len(self.debugging_detailedlosses) != 0 and self.debugging_detailedlosses[-1] > self.maximumloss:
        self.maximumloss = self.debugging_detailedlosses[-1]
    
    # Detection 3: States do not change
    trigger_det3 = np.allclose(previous_state, initial_state, rtol= 0.001)
    trigger_det3_buffered = self.buffer_for_det3(trigger_det3)
    if trigger_det3_buffered:
        # reaction for edge case 3: 
        self.previous_output = np.array([0,0], dtype=float) 
    
    # Detection 4: Optimisation stops improving result !
    trigger_det4 = detection_4(mpc_reference)
    trigger_det4_buffered = self.buffer_for_det4(trigger_det4)
    if trigger_det4_buffered:
        # reaction for edge case 4:
        self.previous_output = np.array([0,0], dtype=float) 
    
    # Detection 5: Detecting reoccuring repeating states
    self.state_buffer_for_edgecase = [initial_state] + self.state_buffer_for_edgecase
    if len(self.state_buffer_for_edgecase) > 30:
        reoccuring_similar_states = np.allclose(self.state_buffer_for_edgecase[0], self.state_buffer_for_edgecase[-1], rtol= 0.005) or \
                                    np.allclose(self.state_buffer_for_edgecase[1], self.state_buffer_for_edgecase[-1], rtol= 0.005) or \
                                    np.allclose(self.state_buffer_for_edgecase[0], self.state_buffer_for_edgecase[-2], rtol= 0.005) or \
                                    np.allclose(self.state_buffer_for_edgecase[1], self.state_buffer_for_edgecase[-2], rtol= 0.005) or \
                                    np.allclose(self.state_buffer_for_edgecase[2], self.state_buffer_for_edgecase[-1], rtol= 0.005) or \
                                    np.allclose(self.state_buffer_for_edgecase[2], self.state_buffer_for_edgecase[-2], rtol= 0.005) or \
                                    np.allclose(self.state_buffer_for_edgecase[2], self.state_buffer_for_edgecase[-3], rtol= 0.005) or \
                                    np.allclose(self.state_buffer_for_edgecase[1], self.state_buffer_for_edgecase[-3], rtol= 0.005) or \
                                    np.allclose(self.state_buffer_for_edgecase[0], self.state_buffer_for_edgecase[-3], rtol= 0.005)

        if reoccuring_similar_states:
            self.previous_output = np.array([0,0], dtype=float) 
            previous_state[0] = 0
            previous_state[1] = 0
            previous_state[2] = 0
            previous_state[3] = 0    
            if self.sim.verbose:
                print("MPC Edge case 5 detected")
        self.state_buffer_for_edgecase.pop()
        
        often_reoccuring_similar_states = self.buffer_for_det5(reoccuring_similar_states)
        if often_reoccuring_similar_states:
            if self.sim.verbose:
                print("MPC Edge case 5 detected for quite a lot of times. As a last resort a hardcoded control sequence is now outputted.")
            
            # We now use the hardcoded signal sequence
            self.send_hardcoded_output_sequence = True
            self.input_access = 0
            self.buffered_inputs = self.hardcoded_output_sequence
            self.countdown_to_mpc_prediction = self.buffered_inputs.shape[1]-1
            self.read_xe = None
            return True

    return False