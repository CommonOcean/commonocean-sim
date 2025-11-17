__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

from typing import List, Tuple
import numpy as np

"""
File containing various geometrical utilities
"""

def R(alph_k: float) -> np.ndarray:
    """
    Returns 2D rotation matrix to go between path-fixed frame and NED
    :param alph_k: Angle between path tangent and NED x axis
    :return: Rotation matrix
    """
    return np.vstack([
        np.array([np.cos(alph_k), -np.sin(alph_k)]),
        np.array([np.sin(alph_k), np.cos(alph_k)])
    ])



def minkowski_distance(a: np.ndarray, b: np.ndarray, p=2):
    """
    Calculates the minkowski distance between a and b
    :param a: a
    :param b: b
    :param p: minkowski scaling
    :return: Minkowski distance
    """
    return np.sum(np.abs(a - b)**p, axis=1)**(1/p)

def dist(point1: np.ndarray, point2: np.ndarray) -> float:
    """
    Returns Euclidean distance between two locations
    :param point1: First location
    :param point2: Second location
    :return: Distance between locations
    """
    return np.linalg.norm(point1 - point2)

def angle_bet_vecs(vector_1: np.ndarray, vector_2: np.ndarray) -> float:
    """
    Returns angle between two vectors
    :param vector_1: First vector
    :param vector_2: Second vector
    :return: Angle between vectors
    """
    unit_vector_1 = vector_1 / np.linalg.norm(vector_1)
    unit_vector_2 = vector_2 / np.linalg.norm(vector_2)  
    dot_product = np.dot(unit_vector_1, unit_vector_2)
    return np.arccos(dot_product)


def a_is_left_of_b(vector_1: np.ndarray, vector_2: np.ndarray) -> bool:
    """
    Checks if the first vector is left of the second vector
    :param vector_1: The first vector
    :param vector_2: The second vector
    :return: True if first vector is left of second vector
    
    """
    off = vector_2 - vector_1
    rght = np.array([vector_1[1] , - vector_1[0]], dtype=float)
    dot = np.dot(off,rght)

    if dot> 0:
        return True
    else:
        return False

def get_vector_from_orientation(orient):
    """
    Constructs a 1-sized vector with the orientation given
    
    :param orient: The orientation to which a velocity vector of size 1 is constructed
    """
    
    normalvector = np.array([1,0])
    
    res = np.matmul(R(orient), normalvector)
    return res
    

def get_world_orientation_from_vector(vector: np.ndarray):
    """
    Construct the global orientation from a vector.
    Here:
     heading =  0: left
                pi/2 : up
                pi : right
                1.5pi : down
    :param vector: The velocity vector of which the orientation is extracted
    """

    normedvector = vector / np.linalg.norm(vector, 2)
    d = np.dot(normedvector, np.linalg.norm([-1,0]))
    result = np.arccos(d)[0]
    if vector[1] > 0:
        returned_result = result
    else: # vector[1] < 0:
        returned_result = (np.pi-result) + np.pi

    return returned_result

def construct_parallel_waypoint_list(root_position: np.ndarray, 
                                     target_position: np.ndarray, 
                                     new_starting_position: np.ndarray, 
                                     infinityscaling:int) -> List[np.ndarray]:
    """
    Constructs two points a,b.
    a is given, b is constructed by v*(target_position-root_position) + a
    The scaling v is usually an infinity scaling but can be also specified differently.
    With this function we can plot a parallel to a line. This line is given by two points.

    :param root_position: First point of parallel line
    :param target_position: Second point of parallel line
    :param new_starting_position: The startpoint of the newly constructed path.
    :param infinityscaling: The scale by which the parallel path should be sized up to. Should be large so as to
    emulate an 'infinite' traversal.
    :return: Points a,b, in numpyarray, (a,b) is parallel to (root_position, target_position):

    """
    scale = lambda v, f: (v / np.linalg.norm(v)) * f
    direction_vector = target_position - root_position
    new_paypoint = new_starting_position + scale(direction_vector, infinityscaling)
    return [new_starting_position, new_paypoint]


def is_b_behind_a(shipa: np.ndarray, shipb: np.ndarray, velocity_vector_of_a: np.ndarray) -> bool:
    """
    Checks if ship b is behind ship a. The halfspace 'behind' ship a is determined by a vector.
    The vector is rotated by 90 deg and then serves as a line constituting the halfspace line. 
    This halfspace line is placed on shipa. The halfspace goes in the opposite direction of velocity_vector_of_a
    This can for instance be the velocity of ship a

    :param shipa: A position-array of ship a
    :param shipb: A position-array of ship b
    :param velocity_vector_of_a: Directional vector
    :return: If ship b is behind ship a
    """
    vector_1 = velocity_vector_of_a
    vector_2 = shipa - shipb
    unit_vector_1 = vector_1 / np.linalg.norm(vector_1)
    unit_vector_2 = vector_2 / np.linalg.norm(vector_2)
    dot_product = np.dot(unit_vector_1, unit_vector_2)
    if dot_product < 0:
        return False
    else:
        return True

def b_is_behind_a_by_THIS_much_position(positiona: np.ndarray, 
                                        positionb: np.ndarray, 
                                        velocity_vector_of_a: np.ndarray) -> float:
    """
    Checks if ship b is behind ship a. The halfspace 'behind' ship a is determined by a vector.
    The vector is rotated by 90 deg and then serves as a line constituting the halfspace line. 
    This halfspace line is placed on shipa. The halfspace goes in the opposite direction of velocity_vector_of_a
    This can for instance be the velocity of ship a. 
    Additionally this method determines the closest distance of
    ship b to the halfspace line. This distance is returned. If ship b is not behind ship a, 0 is returned.


    :param positiona: A position-array of ship a
    :param positionb: A position-array of ship b
    :param velocity_vector_of_a: Directional vector
    :return: Distance of ship b behind ship a
    """
    if is_b_behind_a(positiona,positionb,velocity_vector_of_a):
        rotated_a_vector = np.array([velocity_vector_of_a[1], -velocity_vector_of_a[0]], dtype=float)
        first_point_a = positiona
        second_point_a = positiona + rotated_a_vector
        first_point_b = positionb
        second_point_b = positionb + velocity_vector_of_a
        p = get_intersect( first_point_a, second_point_a, first_point_b, second_point_b)
        this_much = np.linalg.norm(p - positionb)
        return this_much
    else:
        return 0
    
def is_b_behind_a_by_this_much(shipa: np.ndarray, 
                               shipb: np.ndarray, 
                               velocity_vector_of_a: np.ndarray,
                               distance: float = 0) -> bool:
    """
    Checks if ship b is behind ship a. The halfspace 'behind' ship a is determined by a vector.
    The vector is rotated by 90 deg and then serves as a line constituting the halfspace line. 
    This halfspace line is placed on shipa. The halfspace goes in the opposite direction of velocity_vector_of_a
    This can for instance be the velocity of ship a. 
    Additionally this method determines the closest distance of ship b to the halfspace line. 
    IF this distance is not at least the specified distance, False is returned

    :param shipa: A position-array of ship a
    :param shipb: A position-array of ship b
    :param velocity_vector_of_a: Directional vector
    :param distance: Specified distance behind
    :return: Distance of ship b behind ship a
    """
    if is_b_behind_a(shipa, shipb, velocity_vector_of_a):
        dist = b_is_behind_a_by_THIS_much_position(shipa, shipb, velocity_vector_of_a)
        if dist > distance:
            return True
    return False
    

def get_intersect(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """
    Returns the point of intersection of the lines passing through a2,a1 and b2,b1.
    :param a1: First point along first line
    :param a2: Second point along first line
    :param b1: First point along second line
    :param b2: Second point along second line
    :return: Intersection point
    """
    s = np.vstack([a1, a2, b1, b2])  # bring input into shape (1,4,2)
    h = np.concatenate((s, [[1], [1], [1], [1]]), axis=1)  # adding a 1 column
    l1 = np.cross(h[0], h[1])  # get first line
    l2 = np.cross(h[2], h[3])  # get second line
    x, y, z = np.cross(l1, l2)  # point of intersection
    return np.array([x / z, y / z], dtype=float)

def check_if_point_is_in_interval(a: float, b:float, x:float) -> bool:
    """
    Checks if the point x is in an interval [a,b]
    """
    if b >= a:
        if x <= b and x >= a:
            return True
    else:
        if x >= b and x <= a:
            return True
    return False


def is_intersect_between_direct_routes(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    intersect = get_intersect(a1, a2, b1, b2)
    if check_if_point_is_in_interval( a1[0],a2[0], intersect[0]) and check_if_point_is_in_interval( b1[0],b2[0], intersect[0]) and check_if_point_is_in_interval( a1[1],a2[1], intersect[1]) and check_if_point_is_in_interval( b1[1],b2[1], intersect[1]):
        return True
    return False


def position_is_close_to_existing(eta: np.ndarray, etas_generated: np.ndarray, scale: float) -> bool:
    """
    Returns whether some position (eta) is nearby to a set of positions (etas_generated) depending on a size (scale)
    :param eta: Some position
    :param etas_generated: Set of positions
    :param scale: Size of scenario
    :return: Whether position close to other set of positions
    """
    for eta_generated in etas_generated:
        if dist(eta_generated.initial_state.position, eta) <= scale / 30:
            return True
    return False

def extract_center_point_of_region(region):
    """
    Util to extract the center point of a commonocean region object
    :param region: Region object
    :return center of region:
    """
    center = region.state_list[0].position.center
    return center


def project_onto_waypoints(point: np.ndarray, wp_a: np.ndarray, wp_b: np.ndarray,curvelinear_c = None) -> Tuple[np.ndarray,np.ndarray]: 
    """
    Projects a point on the path between the next waypoint and the last waypoint.
    This method also tries to project the point on the curvelinear path. If this fails for some reason, the second parameter returns None.

    :param point: Point to be projected
    :param wp_a: The first waypoint
    :param wp_b: The second waypoint.
    :param curvelinear_c: A CurveLinear object to be used
    :return: (Point projected on waypoint paths, Point projected on spline path)
    
    """
    lastwp = wp_a
    nextwp = wp_b 
    vector_to_next = nextwp - lastwp
    a_t = point - lastwp
    unit_vector_to_next  = (vector_to_next / np.linalg.norm(vector_to_next,2)) 
    proj_length = np.dot(a_t,unit_vector_to_next)
    proj_point_on_plain_wplist = unit_vector_to_next * proj_length + lastwp
    projectedpoint = None

    if curvelinear_c:
        try:
            # Try to project the input point to the curvelinear Coordinate system
            projectedpoint = curvelinear_c.convert_to_curvilinear_coords(point[0],point[1])
            projectedpoint[1] = 0
        except Exception as e:
            try:
                # Did not work. Now we try to project the earlier projected point as that one might be inside the projection domain.
                projectedpoint = curvelinear_c.convert_to_curvilinear_coords(proj_point_on_plain_wplist[0],proj_point_on_plain_wplist[1])
                projectedpoint[1] = 0
            except Exception as e:
                # Now not giving projectedpoint a value (leaving it as None)
                pass
    
    proj_point_on_curvelin = projectedpoint

    return proj_point_on_plain_wplist, proj_point_on_curvelin