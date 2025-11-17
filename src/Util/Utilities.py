__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

"""
Utility functions
"""

import math
from typing import List
import numpy as np



def map_to_new_scale(old_a, old_b, new_a, new_b, old_x):
    """
    Mapping one scale to another scale

    :param old_a: Old scale [
    :param old_b: Old scale ]
    :param new_a: New scale [
    :param new_b: New scale ]
    :param old_x: x in scale [old_a, old_b] going to be mapped onto scale [new_a, new_b]
    :return: old_x mapped on the new scale [new_a, new_b]
    """
    new_x =  new_a + ((old_x - old_a) * (new_b - new_a) / (old_b - old_a))
    return new_x

def unzip(_list):
    """
    Explicit implementation of an unzip method for iterables
    """
    a = []
    b = []
    for i in _list:
        a.append(i[0])
        b.append(i[1])
    return [a, b]

def flat(matrix):
    # Converts multidimensional matrices to a one dimensional list
    return [y for x in matrix for y in x]

def internalexpm(matrixA: np.ndarray, deltat: float) -> np.ndarray:
    """
    Internal exponentiation of matrix

    :return: Matrix exponentiation of matrix A
    """
    accuracy = 20
    term = np.eye(matrixA.shape[0])
    currentA = matrixA * deltat
    for i in range(1,accuracy,1):
        term += currentA / math.factorial(i)
        currentA  = np.matmul(currentA , matrixA * deltat)
    return term

def issue_warning(warning:str):
    """
    Printing a colored string (warning) to the console
    
    """
    print("\033[93m " + str(warning) + "\033[0m")

def get_controller_by_id(id, sim):
    """
    Returns the controller of a SurfaceVessel which has a specific id
    
    :param id: The id of the SurfaceVessel
    :param sim: The Simulator instance    

    :return: A Controller object 
    """
    
    if sim is None or sim.models is None or len(sim.models) == 0:
        raise ValueError("Invalid simulator instance passed")
    
    for m in sim.models:
        if not(id is None):
            if m.id == id:
                c = m.get_controller()
                return c
    
    raise ValueError("No SurfaceVessel with the id "+str(id)+" found.")   

def attr_deep_compare(o1: object, o2: object) -> bool:
    """
    Comapres all attributes of two objects

    :param o1: The first object
    :param o2: The second object
    :return: True if all attributes of the objects match
    """
    if o1 is None:
        return o1 == o2

    o1d = getattr(o1, "__dict__", None)
    o2d = getattr(o2, "__dict__", None)

    # if both are objects
    if o1d is not None and o2d is not None:
        # we will compare their dictionaries
        o1, o2 = o1.__dict__, o2.__dict__

    if o1 is not None and o2 is not None:
        # if both are dictionaries, we will compare each key
        if isinstance(o1, dict) and isinstance(o2, dict):
            for k in set().union(o1.keys(), o2.keys()):
                if k in o1 and k in o2:
                    if not attr_deep_compare(o1[k], o2[k]):
                        return False
                else:
                    return False  # some key missing
            return True
        
    return o1 == o2

def divide_long_waypointpaths(waypoints: np.ndarray | List[np.ndarray], maximum_distance: float) -> np.ndarray:
    """
    Subdivide the waypoint segments into smaller waypoint segments.
    :param waypoints: Waypoints to subdivide
    :param maximum_distance: Maximum distance the waypoints are allowed to be apart from
    :returns: A new array of waypoints with extra waypoints created in between them.
    """

    maximum_present_distance = np.max(np.linalg.norm(np.diff(waypoints),axis=1 ))
    estimated_iterations = int(np.log2(int((maximum_present_distance /  maximum_distance) + 1)))
    estimated_iterations =  2 << (estimated_iterations + 1)
    if estimated_iterations > 10000: # Hardcoded estimate of reasonable waypoint nodes
        print("maximum_distance leads to too many iterations")
        raise RuntimeError("maximum_distance leads to too many iterations")
    
    passed = False
    v = 0
    while not passed:  
        for i in range(1,waypoints.shape[0],1): # adding intermediate waypoints between waypoints too large apart
            v += 1
            if v > 100000:
                passed = True
                break
            if np.linalg.norm(waypoints[i-1]- waypoints[i]) > maximum_distance:
                waypoints = np.concatenate([waypoints[0:i],  [(waypoints[i-1]+waypoints[i])/2] , waypoints[i:]])
                break
            elif i == waypoints.shape[0]-1:
                passed = True
    return waypoints


def generate_buffer_object_counter(first_calls: int,
                                   first_charging_counter: int, 
                                   charging_counter: int, 
                                   cooldown_before_reactivation: int, 
                                   times_nocharge_after_trigger_for_reactivation: int, 
                                   all_times_nocharge_for_reactivation: bool,
                                   all_times_charge_for_activation = False):
    """
    Generates a delayed charge up-down object.
    The charge up-down object takes as input the bool 'charge'. Depending on past inputs
    of 'charge' the charge-up-down object will return the bool fire=True/False.

                                           _________________
              A "call": charge_fct(...)   |                 |
       ---------------------------------> |   charge_fct    |---returns----> fire = True/False
                                          |_________________|
    
                   charge_fct(True) := 'charge'
                   charge_fct(False) := 'not charge'                       

    In its simplest form, this charge-up-down object represents an automaton: 


                charge:0
              fire = False <------------------------.
                  |                                 |
                  |   input:charge=true             |
                  V                                 |
                charge:1                            |
              fire = False                          |
                  |                                 |
                  |  input:charge=true              |
                  V                                 |
                charge:2                           cooldown:cooldown_before_reactivation
              fire = False                           fire = False
                  .                                    .
                  .                                    .
                  .                                    .
                charge:charging_counter-1          cooldown:1
              fire = False                           fire = False
                  |                                     ^
                  |    input:charge=true                | (input: ignored)
                  V                                     |
               charge:charging_counter             cooldown:0
              fire = True               -->         fire = False
                                 (input: ignored)

    The charge-up-down object will behave according to the given parameters:

    :param first_calls: At least first_calls calls have to be made for the earliest fire to happen
    :param first_charging_counter: At least first_charging_counter with charge=True calls have to be made for the earliest fire to happen
    :param charging_counter: The charge-up-down object needs to be called charging_counter number of times. Then a fire happens. 
                             The phase before the fire happens, we call 'chargeup'
    :param cooldown_before_reactivation: After a fire happens, cooldown_before_reactivation calls end with fire=False regardless of charge/not charge.
                                         The duration of this we call 'cooldown'
    :param times_nocharge_after_trigger_for_reactivation: An additional condition for fires to happen again is that the charge-up-down
                                                        object needs to be called times_nocharge_after_trigger_for_reactivation number of times
                                                        with no charge during the cooldown.
    :param all_times_nocharge_for_reactivation: If True: All the calls covered by times_nocharge_after_trigger_for_reactivation have to be consecutive
    :param all_times_charge_for_activation: If True: During the chargeup, all calls have to charge, otherwise the charge counter resets
    
    :return: Returns a delayed charge up-down object. This object takes a bool indicating whether it fires or not
    """
    
    storage_dict = {"total_calls": 0,
                    "total_charges": 0,
                    'charging_value': 0,
                    'cooldown_high_value': 0,
                    'no_charge_since_trigger': 0,
                    'fired': 0,
                    }

    def charge_fct(charge):
        """
        A charge-up-down methodobject.

        :param charge: Charge = True/False
        :return: Bool: Fire = True/False
        """
        storage_dict["total_calls"] += 1
        if charge:
            storage_dict["total_charges"] += 1
        
        if storage_dict["total_calls"] >= first_calls:
            if storage_dict["total_charges"] >= first_charging_counter:
                # we now go for the other tests

                if storage_dict["cooldown_high_value"] == 0 and \
                    (not storage_dict["fired"]>0 or (storage_dict["no_charge_since_trigger"] >= times_nocharge_after_trigger_for_reactivation)):
                    # no cooldown active
                    
                    if charge:
                        storage_dict["charging_value"] += 1

                    if all_times_charge_for_activation and charge==False:
                            storage_dict["charging_value"] = 0
                            return False

                    if storage_dict["charging_value"] >= charging_counter and charge == True:
                        storage_dict["cooldown_high_value"] = cooldown_before_reactivation
                        storage_dict["charging_value"] = 0
                        storage_dict["no_charge_since_trigger"] = 0
                        storage_dict["fired"] += 1
                        return True
                
                else:
                    # cooldown active!

                    if not charge:
                        storage_dict["no_charge_since_trigger"] += 1
                    elif all_times_nocharge_for_reactivation:
                        storage_dict["no_charge_since_trigger"] = 0

                    storage_dict["cooldown_high_value"] -= 1 if storage_dict["cooldown_high_value"] > 0 else 0
        
        return False

    return charge_fct
