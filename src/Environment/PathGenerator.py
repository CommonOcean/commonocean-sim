__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

from random import randint, uniform
from typing import List
import numpy as np
from Environment.SurfaceVessel import SurfaceVessel
from Util.Geometry import dist, position_is_close_to_existing
from scipy.interpolate import splprep, splev


def construct_diving_in_waypoints(ship: SurfaceVessel, ego_start, enemy_start, distance_before_divein):
    """
    Constructs the "dive-in" path creating a path parallel to the direction the ego is heading.
    This "dive-in" path can then be connected to the original path of the handled vessel.

    :param ship: The ship collision avoiding
    :param ego_start: The original position of the simulator ship at the beginning of the avoidance maneuver.
    :param enemy_start: The original position of the enemy ship at the beginning of the avoidance maneuver.
    :param distance_before_divein: Distance the own ship should travel before diving in.
    :returns: A list of new waypoints
    """

    scale = lambda v, f: (v / np.linalg.norm(v)) * f
    direction_vector = enemy_start - ego_start
    new_starting_position = ship.position
    new_paypoint = new_starting_position + scale(direction_vector, distance_before_divein)
    return [new_starting_position, new_paypoint]


class PathGenerator:
    """
    Class for generating Paths (waypoint lists) for a given Simulation:

    This class has multiple methods for internal use only and four methods accessable from other classes:

    generate_smooth_waypoints generates random paths with near constant waypoint distances.
    generate_smooth_waypoints generates completely random paths

    smooth_waypoints smoothes a given set of waypoints

    It does not handle collision avoidance (generating paths routing around obstacles is handled
    by CollisionAvoidance
    
    """

    def __init__(self, models, obstacles, width, height, dt=0.1):
        """
        Class constructor
        :param models: Array of simulated vessels
        :param obstacles: ..
        :param scale_1: A scale parameter
        :param scale_2: A scale parameter
        """
        self.models = models
        self.width_m = width
        self.height_m = height
        self.obstacles = obstacles
        self.dt = dt

    def smooth_waypoints(self, waypoints, length_of_smoothed=30) -> np.ndarray:
        """
        Smoothes a given list of waypoints

        :param waypoints: Waypoints to be smoothes
        :param length_of_smoothed: Length of the smoothed array. The more waypoints the smoothed path has, the
        shorter the waypoint distances and the smoother the overall path
        :return: A smoothed waypoint list
        """

        tck, u = splprep([waypoints[:, 0], waypoints[:, 1]], s=0)   # creating a B line
        u_new = np.linspace(u.min(), u.max(), length_of_smoothed)   # generate discrete distances
        x_new, y_new = splev(u_new, tck, der=0)  # select discrete distances along the B line => waypoints

        result = np.concatenate((x_new, y_new)).reshape((2, -1)).T  # reshape the waypoints array for output
        return result

    def gen_simple_path(self, start_wp, goal_wp, d):
        """
        Generates a straight path, the CollisionAvoider does the rest
        :param start_wp: Starting waypoint
        :param goal_wp: Goal waypoint
        :param d: Constant which indicates the distance between waypoints
        """
        path = [start_wp]
        v = np.array([goal_wp[0] - start_wp[0], goal_wp[1] - start_wp[1]])
        u = v / np.linalg.norm(v)
        # as long dist between start and next < start goal, create new wps
        next_wp = np.add(start_wp, u * d)
        while np.linalg.norm(np.subtract(next_wp, start_wp)) < np.linalg.norm(np.subtract(goal_wp, start_wp)):
            path.append(next_wp)
            next_wp = np.add(next_wp, u * d)
        path.append(goal_wp)
        return np.array(path)

    def __generate_smooth_waypoint(self, turn: int, ref_pos: np.ndarray, waypoint_pair: np.ndarray, i: int)  -> np.ndarray:
        """
        Generates some waypoint in some quadrant of the scenario, ensuring that the waypoint does not produce a sharp
        path
        :param turn: Produces a waypoint that results in a straight, right leaning or left leaning path
        :param ref_pos: Some position from which the first waypoint will be placed
        :param waypoint_pair: 2 previous waypoints that form the previous path segment
        :param i: The i-th waypoint count in the path
        :return: A single waypoint belonging to a smoother overall path
        """

        waypoint_dist = self.width_m * 2
        waypoint_side = turn
        waypoint_pair = np.array(waypoint_pair)

        if waypoint_side == 0:
            waypoint_angle = uniform(20, 30) * (
                    np.pi / 180)  # waypoint will not produce path that's steeper than these angle ranges
        elif waypoint_side == 1:
            waypoint_angle = uniform(-30, -20) * (np.pi / 180)
        else:
            waypoint_angle = 0

        if i > 1:
            # After establishing the first path segment,
            # randomly placed points that don't exceed the previous range are used
            prev_waypoint_vec = waypoint_pair[1] - waypoint_pair[0]
            prev_waypoint_vec_angle = np.arctan2(prev_waypoint_vec[1], prev_waypoint_vec[0])
            waypoint = waypoint_dist * np.array(
                [np.cos(waypoint_angle + prev_waypoint_vec_angle),
                 np.sin(waypoint_angle + prev_waypoint_vec_angle)]) + waypoint_pair[1]
        elif i == 1:  # No angle is preferred as this is the second point from the start
            waypoint_angle = uniform(0, np.pi * 2)
            waypoint = waypoint_dist * np.array(
                [np.cos(waypoint_angle), np.sin(waypoint_angle)]) + ref_pos
        else:  # Start of path at ref_pos position
            waypoint = ref_pos

        if waypoint[0] > self.height_m * 10.0 or waypoint[0] < -self.height_m * 10.0 or waypoint[1] > self.width_m * 10.0 \
                or waypoint[1] < -self.width_m * 10.0:
            return None  # If a waypoint is generated exceeding the bounds of our scenario, it is discarded

        return waypoint

    def __generate_smooth_waypoint_traj(self, turn: int, vessel_pos: np.ndarray, global_waypoints: np.ndarray,
                                        k: int) -> np.ndarray:
        """
        Returns a path segment made up of any number of waypoints
        :param turn: Produces a path segment which is straight, right leaning or left leaning
        :param vessel_pos: Position of the vessel whose path is being generated
        :param global_waypoints: All the total waypoints of the vessel generated so far
        :param k: k-th waypoint in total path
        :return: Array of waypoints representing a smooth path
        """
        waypoint_num = 5
        waypoints = np.zeros((waypoint_num, 2))

        for j in range(waypoint_num):
            if k == 0:
                if j == 0:
                    waypoint = self.__generate_smooth_waypoint(turn, vessel_pos, [], j + k)
                    # Start of path at vessel pos
                elif j == 1:
                    waypoint = self.__generate_smooth_waypoint(turn, waypoints[0], [],
                                                               j + k)  # Start at next generated waypoint

                    if waypoint is not None:
                        temp = np.copy(waypoints[0])
                        if dist(vessel_pos, temp) > dist(vessel_pos, waypoint):
                            waypoints[0] = waypoint
                            waypoint = temp  # Put closer waypoint first in path
                else:
                    waypoint = self.__generate_smooth_waypoint(turn, [], waypoints[j - 2:j],
                                                               j + k)
                    # Rest of path generated according to prev 2 waypoints
            else:
                if j == 0:
                    waypoint = self.__generate_smooth_waypoint(turn, [], global_waypoints[k - 2:k],
                                                               j + k)
                    # If not first path segment, next segment generated from end of first
                elif j == 1:
                    waypoint = self.__generate_smooth_waypoint(turn, [], [global_waypoints[k - 1], waypoints[0]], j + k)
                else:
                    waypoint = self.__generate_smooth_waypoint(turn, [], waypoints[j - 2:j], j + k)

            if waypoint is None:
                return None
            else:
                waypoints[j] = waypoint
        return waypoints

    def generate_smooth_waypoints(self, vessel_pos: np.ndarray, waypoint_num=20) -> np.ndarray:
        """

        Returns a complete path for a vessel, starting with the vessel position
        :param vessel_pos: Starting vessel position
        :param waypoint_num: Number of vessels rendering the path.
        :return: Smooth vessel path
        """
        waypoints = np.zeros((waypoint_num, 2))
        j = 0
        while j < waypoint_num:
            q = 0
            while True:
                q += 1
                line_bias = randint(0, 2)
                turn = randint(0, 1) if line_bias == 0 else 2  # Decides on leaning of path segment
                if j != 0:
                    waypoint_traj = self.__generate_smooth_waypoint_traj(turn, waypoints[j], waypoints,
                                                                         j)  # Generates path segment
                else:
                    waypoint_traj = self.__generate_smooth_waypoint_traj(turn, vessel_pos, waypoints, j)

                if waypoint_traj is not None:
                    break  # If path segment does not go beyond scenario bounds, it is accepted
                elif q == 5:
                    j = 0
                    waypoints = np.zeros((waypoint_num,
                                          2))
                    # If path segment goes beyond the scenario for 5 trues, another path is tried from the very start
                    break

            c = 0
            if q != 5:
                for k in range(j, j + 5):
                    waypoints[k] = waypoint_traj[c]  # Pieces the segments together into the full path
                    c += 1

                j += 5

        return waypoints

    def generate_waypoints(self, vessel_pos: np.ndarray, waypoint_num=100) -> np.ndarray:
        """
        Returns a full path for the vessel. More randomized than the smooth path methods discussed. Splits the scenario
        into 4 quadrants with vessel as center and randomly selects the quadrant to place the next waypoint.

        :param vessel_pos: Starting vessel position
        :param waypoint_num: The number of waypoints to be used
        :return: Full vessel path
        """
        c = 0
        waypoints = np.zeros((waypoint_num, 2))

        init_side = round(self.list_of_side_areas(vessel_pos)[-1][0])
        side = init_side
        for j in range(waypoint_num):
            if c < 2:
                c += 1
                waypoints[j] = self.__generate_waypoint_on_side(init_side, vessel_pos, waypoints, j)
            else:
                before = (((side - 1) % 4) + 4) % 4
                after = (((side + 1) % 4) + 4) % 4
                ba = randint(0, 1)
                side = before if ba == 0 else after
                waypoints[j] = self.__generate_waypoint_on_side(side, vessel_pos, waypoints, j)
        temp = np.copy(waypoints[0])

        if dist(vessel_pos, temp) > dist(vessel_pos, waypoints[1]):
            waypoints[0] = waypoints[1]
            waypoints[1] = temp

        return waypoints

    def __generate_waypoint_on_side(self, side: int, vessel_pos: np.ndarray, waypoints: np.ndarray, i: int) \
            -> np.ndarray:
        """
        Generates a waypoint on the selected quadrant (side)
        :param side: Any of 0, 1, 2, 3 to reference a quadrant. 0 starts at top right of vessel and increases clockwise
        :param vessel_pos: Initial position of vessel
        :param waypoints: Full path waypoints
        :param i: i-th waypoint
        :return: Full vessel path
        """
        vehicle_radius = self.width_m / 10
        j = 0
        while True:
            if side == 0:
                waypoint = (
                    uniform(vessel_pos[0] + vehicle_radius, self.height_m * 0.9),
                    uniform(vessel_pos[1] + vehicle_radius, self.width_m * 0.9))
            elif side == 1:
                waypoint = (
                    uniform(-self.height_m * 0.9, vessel_pos[0] - vehicle_radius),
                    uniform(vessel_pos[1] + vehicle_radius, self.width_m * 0.9))
            elif side == 2:
                waypoint = (
                    uniform(-self.height_m * 0.9, vessel_pos[0] - vehicle_radius),
                    uniform(-self.width_m * 0.9, vessel_pos[1] - vehicle_radius))
            elif side == 3:
                waypoint = (
                    uniform(vessel_pos[0] + vehicle_radius, self.height_m * 0.9),
                    uniform(-self.width_m * 0.9, vessel_pos[1] - vehicle_radius))
            j += 1
            if i == 0:
                break
            else:
                if not position_is_close_to_existing(waypoint, waypoints[0:i], self.width_m * 2):
                    break
                else:
                    if i != 1 and j == 6:
                        side = randint(0, 3)

        return waypoint

    def list_of_side_areas(self, vessel_pos: np.ndarray) -> float:
        """

        Returns a list of the areas of the 4 scenario quadrants
        :param vessel_pos: Initial vessel position
        :return: List of quadrant areas. A side is: Any of 0, 1, 2, 3 to reference a quadrant.
        0 starts at top right of vessel and increases clockwise

        """
        vehicle_radius = self.width_m / 10
        arr = np.array([(0, abs((vessel_pos[0] + vehicle_radius - self.height_m * 0.8) * (
                vessel_pos[1] + vehicle_radius - self.width_m * 0.8))),
                        (1, abs((vessel_pos[0] - vehicle_radius + self.height_m * 0.8) * (
                                vessel_pos[1] + vehicle_radius - self.width_m * 0.8))),
                        (2, abs((vessel_pos[0] - vehicle_radius + self.height_m * 0.8) * (
                                vessel_pos[1] - vehicle_radius + self.width_m * 0.8))),
                        (3, abs((vessel_pos[0] + vehicle_radius - self.height_m * 0.8) * (
                                vessel_pos[1] - vehicle_radius + self.width_m * 0.8)))])

        arr = arr[np.argsort(arr[:, 1])]
        return arr
