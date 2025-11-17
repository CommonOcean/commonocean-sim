__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

from commonocean.common.solution import VesselModel
from scipy.linalg import expm
import numpy as np
import math

def yaw_model_commonocean_stepper(x,u, _vessel_dynamics, dt):

    x_pos = x[0]
    y_pos = x[1]
    phi = x[2]
    n = x[3]

    acc = u[0]
    yaw = u[1]

    x_current = np.array([
        x_pos,
        y_pos,
        phi,
        n,
    ], dtype='float64')

    u_input = np.array([
        acc,
        yaw,
    ], dtype='float64')


    x_current = np.array(x_current, dtype='float64')
    u_input_np = np.array(u_input, dtype='float64')

    x_current_new = _vessel_dynamics.forward_simulation(x_current, u_input_np, dt, throw=True)

    newx = [x_current_new[0], x_current_new[1], x_current_new[2], x_current_new[3]]
    return newx

def generate_stepper_lambda(previous_state: np.ndarray, initial_state: np.ndarray,previous_output: np.ndarray, useddt: float):
    """
    This method returns a lambda function which is a stepper for the yaw rate model.
    The returned lambda implements the yaw rate model linearized at the inputted parameters

    :params previous_state: Linearisation point state x^* in the system format
    :params initial_state: Current state x_t  in the system format
    :params previous_output: Linearisation point input u^*
    :params useddt: The used delta t

    :returns: Lambda expression and its subcomponent lambda expression
    """

    ############ Define the system components: Matrix A,B and the stepper functions for x and \dot x
    matrixB = np.array([[0, 0],
                        [0, 0],
                        [0, 1],
                        [1, 0]], dtype=float)

    matrixAfromState = lambda x_current: np.array(
                        [[0 , 0 ,   - np.sin(x_current[2]) * x_current[3],  np.cos(x_current[2])],
                        [0 , 0 ,    np.cos(x_current[2]) * x_current[3],    np.sin(x_current[2])],
                        [0 , 0 ,    0 ,                                      0],
                        [0 , 0 ,    0 ,                                      0]], dtype=float)
    
    matrixA = matrixAfromState(initial_state)

    ############# Create components for exact linearisation

    # e^A
    exponentialA = expm(matrixA * useddt)
    matrixA_d = exponentialA

    # Retrieving linearisation points x^* and u^*
    last_x = previous_state
    last_u = previous_output 

    # Linearised \dot{x} = f(x,u)
    fu_star = np.array([np.cos(last_x[2]) * last_x[3], 
                        np.sin(last_x[2]) * last_x[3],
                        last_u[1],
                        last_u[0]], dtype=float)

    # Building the approximation of A^-1 (e^A dt - I_n)
    BYterm = np.eye(matrixA.shape[0]) * useddt
    currentmat = matrixA * useddt
    i = 2
    for _ in range(15):   # TODO: use more stable delta epsilon implementation from hanna instead
        BYterm += (currentmat / math.factorial(i))
        currentmat = np.matmul(currentmat, matrixA * useddt)
        i += 1
    A_times_ePA_minus_In = BYterm
    A_times_ePA_minus_In = exponentialA @ A_times_ePA_minus_In
 
    # Using the approximation of the term to get B_d
    new_B_d = np.matmul(A_times_ePA_minus_In , matrixB)

    # Components for later adding
    cy_x_current_new_0 = lambda last_x_p: matrixA @ last_x_p
    cy_x_current_new_1 = lambda x_new_0: A_times_ePA_minus_In  @  (fu_star - x_new_0)
    cy_x_current_new_2 = lambda last_u_p, u_input_np: new_B_d @ (u_input_np - last_u_p)
    cy_x_current_new_3 = lambda x_current: matrixA_d @ x_current     
    
    """
    The following lambda function is the stepper, which uses :param previous_state: , :param previous_output: as the linearisation point:
    
    
           A_d x        +        B_d (u - u^*)      +    A_p (f - Ax^*) 
    =
    cy_x_current_new_3  +   cy_x_current_new_2      +    cy_x_current_new_1 

    
    Note that cy_x_current_new_1 = A_times_ePA_minus_In  * (fu_star - Ax^*)

    """
    cystepperfornextx = lambda x_current, u_input:  cy_x_current_new_3(x_current) +  cy_x_current_new_2(previous_output, u_input) +  cy_x_current_new_1(cy_x_current_new_0(previous_state))

    return cystepperfornextx
