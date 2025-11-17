__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

from Util.Geometry import R
import numpy as np


class Guidance:
    """
    Helper class for vessel guidance
    """
    pass


class LOSGuidance(Guidance):
    """
    Class representing the line-of-sight (LOS) guidance method used to guide vessels along some straight line path.
    """
    def __init__(self, vessel, lookahead_dist: float):
        """
        Class constructor
        :param vessel: Guided surface vessel
        :param lookahead_dist: LOS lookahead distance; the lower it is, the more aggressively the vessel steers toward
        its path
        """
        self.controlled_vessel = vessel
        self.lookahead_dist = lookahead_dist

    def calculate_general_desired_heading_without_LA_with_vec(self, used_next_waypoint):
        """
        Returns the error between the vessel and its path and returns the desired course for the
        vessel to converge on its path
        :param used_next_waypoint: Next waypoint to be used for guidance
        :return: Relative position error, desired heading and the reference vector
        """

        current_position = self.controlled_vessel.position
        passed_waypoint = self.controlled_vessel.passed_waypoint
        next_waypoint = used_next_waypoint

        waypoint_vec = next_waypoint - passed_waypoint
        alph_k = np.arctan2(waypoint_vec[1], waypoint_vec[0])

        position_error = np.transpose(R(alph_k)).dot(current_position - next_waypoint)
        e = position_error[1]

        return position_error, alph_k, waypoint_vec

