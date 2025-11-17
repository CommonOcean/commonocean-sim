__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

from abc import ABC, abstractmethod

class EventListener(ABC):
    """
    Class representing every object that is informed of state and output changes in the simulated models.
    EventListeners then produce some desired output in reaction to a 'state_change'
    """
    def __init__(self, models):
        """
        Class constructor
        :param models: Array of models whose changes trigger some reaction from the EventListener object
        """
        self.models = models

    @abstractmethod
    def state_change(self, time: float):
        """
        Interface to simulator class that informs the listener object of any change in models' states
        :param time: Simulation time
        """
        pass

    @abstractmethod
    def remove_vessel(self, vessel_id):
        """
        A vessel is removed from the EventListener's attention
        """