__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

from abc import ABC, abstractmethod
from Environment.SurfaceVessel import SurfaceVessel

class InsufficientControl(Exception):
    """
    Exception to be triggered if the controller is unable to come up with any solution
    
    """
    def __init__(self, message):            
        # Call the base class constructor with the parameters it needs
        super().__init__(message)

class HardcodedControlException(Exception):
    """
    Exception to be triggered if the solution of the MPC is unusable, hence a hardcoded solution is to be used instead.
    """
    def __init__(self, message):            
        # Call the base class constructor with the parameters it needs
        super().__init__(message)



class VesselController(ABC):
    """
    Class representing all controllers applied to vessels.
    """
    def __init__(self, vessel: SurfaceVessel):
        """
        Class constructor
        :param vessel: Vessel to be controlled
        """
        self.controlled_vessel = vessel

    @abstractmethod
    def control_input(self):
        """
        Describes the way in which the input will be altered to achieve some control objective
        """
        pass

    @abstractmethod
    def deep_copy(self):
        """Copy
        
        """

    @abstractmethod
    def update_after_waypoint(self):
        """
        Is called when
        """
    
    def set_waypoints(self,inputs):
        pass

    @abstractmethod
    def equals(self, controller):
        """
        Test on equality for two Vessels
        """

