__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

from abc import abstractmethod
import copy

from Controller.PIDController import MinimalPIDController
import numpy as np
from Controller.ModelPredictiveController import ModelPredictiveController
from commonocean.scenario import obstacle
from commonocean.scenario.obstacle import ObstacleType
from commonocean.common.solution import VesselModel, VesselType
from commonocean_dc.feasibility.vessel_dynamics import VesselDynamics
from commonocean.scenario.state import State
from Environment.SurfaceVessel import SurfaceVessel
from Util.Utilities import divide_long_waypointpaths

 
class VesselFactory:
    """
    Default Factory for a general SurfaceVessel.

    Creates SurfaceVessels with their vessel dynamics, models and controllers
    """

    vessel_count = 0

    def __init__(self, dt, currentconfiguratoin):
        """
        Initialise a general vessel factory

        :param dt: Sets the time step
        :param currentconfiguratoin: Used in subclasses of VesselFactory
        """
        self.vessel_id = VesselFactory.vessel_count
        VesselFactory.vessel_count = self.vessel_id
        self.dt = dt
        self.scenario = None

    @property
    def vessel_id(self):
        return VesselFactory.vessel_count

    @vessel_id.setter
    def vessel_id(self, id):
        VesselFactory.vessel_id = id

    @abstractmethod
    def get_parameters(self) -> object:
        raise NotImplementedError()

    def _generate_default_parameters(self):
        raise NotImplementedError()

    def _generate_ship_name(self):
        return f"Vessel{VesselFactory.vessel_count}"

    def generate_id(self) -> int:
        """
        Generates a unique id for a vessel
        :return: the unique id for the vessel
        """

        if self.scenario:
            vessel_id = self.scenario.generate_object_id()
        else:
            vessel_id = self.vessel_id + 1
            self.vessel_id = self.vessel_id + 2

        return vessel_id

    @abstractmethod
    def get_vessel(self, init_state: State, waypoints, dt, ship_name=None):
        """
        :param init_state: State (starting point) of the vessel
        :param waypoints: A list of waypoints the vessel is initialized with.
        :param dt: The time step a vessel has to emulate when generating a new state
        :param ship_name: (Optional) A name tag (can optionally be displayed by the Displayer)
        """

class PMMVesselFactory(VesselFactory):
    """
    Factory for a PMM vessel controlled by a PID

    """

    def get_parameters(self) -> object:
        pass


    def __init__(self, dt, current_configuration:dict):
        super().__init__(dt,current_configuration)
        self.current_configuration = copy.deepcopy(current_configuration)
        self.normal_vessels = 0
        self.parameters = None
        self.cargovesselcounter = 0
    
    
    def get_vessel(self, init_state: State, waypoints, dt, ship_name=None, paramid = None, vesselid = None) -> SurfaceVessel:
        """
        Generates a vessel.
        :param init_state: The initial state of the vessel.
        :param waypoints: The waypoints the vessel is supposed to reach. They may be subjected to additional post-processing.
        :param dt: Delta t the vessel is referenced at
        :param ship_name: A string giving the vessels name
        :param paramid: Int 1,2 or 3 specifying vessel parameterset 1 2 or 3 of the installed commonocean vesselmodel repository
        :param vesselid: Proposed vessel id
        :return: The vessel created

        Note the parameter sets with the currently used parameter set repository:
        vesselid == 1: p.l = 175    p.w = 25.4     p.v_max = 16.8      p.a_max = 0.24
        vesselid == 2:                             p.v_max = 7.0150    p.a_max = 0.0127
        vesselid == 3:                             p.v_max = 1         p.a_max = 0.084

        """

        current_configuration = copy.deepcopy(self.current_configuration["controller"]["splinedmpccontroller"])

        # Creating vessel dynamics
        if paramid is None:
            paramid = 1
        
        params_dict = dict(
            {
                "model_name": VesselModel.PM,
                "vessel_params": VesselType.Vessel1,
            }
        )

        scaling_for_desired_v = None
        
        if current_configuration["scaling_for_desired_v"] is None or current_configuration["scaling_for_desired_v"] == "":
            if paramid == VesselType.Vessel1.value:
                params_dict["vessel_params"] = VesselType.Vessel1
                scaling_for_desired_v = 0.5
            elif paramid == VesselType.Vessel2.value:
                scaling_for_desired_v = 1.0
                params_dict["vessel_params"]  = VesselType.Vessel2
            elif paramid == VesselType.Vessel3.value:
                params_dict["vessel_params"]  = VesselType.Vessel3
        else:
            scaling_for_desired_v = current_configuration["scaling_for_desired_v"]
            if paramid == VesselType.Vessel1.value:
                params_dict["vessel_params"] = VesselType.Vessel1
            elif paramid == VesselType.Vessel2.value:
                params_dict["vessel_params"]  = VesselType.Vessel2
            elif paramid == VesselType.Vessel3.value:
                params_dict["vessel_params"]  = VesselType.Vessel3
        
        if scaling_for_desired_v is None or scaling_for_desired_v == "":
            raise ValueError("FAIL: The value scaling_for_desired_v of the configuration.yaml was not configured and vesseltype 3 is selected.")
        
        if current_configuration["scaling_for_desired_v"]:
            scaling_for_desired_v = current_configuration["scaling_for_desired_v"]  
        
        vessel_model = params_dict["model_name"]
        vessel_parameter_set = params_dict["vessel_params"]
        _vessel_dynamics = VesselDynamics.from_model(vessel_model, vessel_parameter_set)

        dynvessel_id = self.generate_id()   # TODO: fix possible vessel id collisions -> make tests for it
        if vesselid:
            while dynvessel_id == vesselid:
                dynvessel_id = self.generate_id()
        
        dynamic_obstacle = obstacle.DynamicObstacle(dynvessel_id,
                                                    ObstacleType.UNKNOWN,
                                                    _vessel_dynamics.shape,
                                                    init_state,
                                                    None)
        
        vessel_id = self.generate_id() if vesselid is None else vesselid  

        # Creating the surface vessel 
        vessel = SurfaceVessel(dynamic_obstacle, _vessel_dynamics, vessel_id, dt)
        vessel.current_configuration = self.current_configuration
        vessel.id = vessel_id

        expected_maximum_ts_per_wp = self.current_configuration["scenario_pre_processing"]["expected_maximum_ts_per_wp"]
        # Create waypoints
        waypoints = divide_long_waypointpaths(waypoints,_vessel_dynamics.parameters.v_max*self.dt*expected_maximum_ts_per_wp)
        vessel.set_waypoints(waypoints)

        # Create ship name
        if ship_name is None:
            vessel.vessel_name = self._generate_ship_name()
        else:
            vessel.vessel_name = ship_name

        # Create MPC controller 
        controller = MinimalPIDController(vessel, dt)

        vessel.set_controller(controller)

        # Supplementary class updates
        VesselFactory.vessel_count += 1
        self.cargovesselcounter += 1

        return vessel



class SControlledYawParamVesselFactory(VesselFactory):
    """
    Factory for a Yaw-Model vessel controlled by an MPC.
    Vessel parameters are parametrised

    """

    def get_parameters(self) -> object:
        pass

    def __init__(self, dt: float, current_configuration:dict):  # TODO: is the Scenario object imported here? for id generate
        """

        :param dt: The delta t for the vessel's steps
        :param current_configuration: The configuration profile necessary for vessel parametrisation

        """

        super().__init__(dt,current_configuration)
        self.current_configuration = copy.deepcopy(current_configuration)
        self.cargovesselcounter = 0
        self.parameters = None

    def get_vessel(self, init_state: State, waypoints, dt, ship_name=None, paramid = None, vesselid = None) -> SurfaceVessel:
        """
        Generates a vessel.
        :param init_state: The initial state of the vessel.
        :param waypoints: The waypoints the vessel is supposed to reach. They may be subjected to additional post-processing.
        :param dt: Delta t the vessel is referenced at
        :param ship_name: A string giving the vessels name
        :param paramid: Int 1,2 or 3 specifying vessel parameterset 1 2 or 3 of the installed commonocean vesselmodel repository
        :param vesselid: Proposed vessel id
        :return: The vessel created

        Note the parameter sets with the currently used parameter set repository:
        vesselid == 1: p.l = 175    p.w = 25.4     p.v_max = 16.8      p.a_max = 0.24
        vesselid == 2:                             p.v_max = 7.0150    p.a_max = 0.0127
        vesselid == 3:                             p.v_max = 1         p.a_max = 0.084

        """

        current_configuration = copy.deepcopy(self.current_configuration["controller"]["splinedmpccontroller"])

        # Creating vessel dynamics
        if paramid is None:
            paramid = 1
        
        params_dict = dict(
            {
                "model_name": VesselModel.YP,
                "vessel_params": VesselType.Vessel1,
            }
        )

        scaling_for_desired_v = None
        
        if current_configuration["scaling_for_desired_v"] is None or current_configuration["scaling_for_desired_v"] == "":
            if paramid == VesselType.Vessel1.value:
                params_dict["vessel_params"] = VesselType.Vessel1
                scaling_for_desired_v = 0.5
            elif paramid == VesselType.Vessel2.value:
                scaling_for_desired_v = 1.0
                params_dict["vessel_params"]  = VesselType.Vessel2
            elif paramid == VesselType.Vessel3.value:
                params_dict["vessel_params"]  = VesselType.Vessel3
        else:
            scaling_for_desired_v = current_configuration["scaling_for_desired_v"]
            if paramid == VesselType.Vessel1.value:
                params_dict["vessel_params"] = VesselType.Vessel1
            elif paramid == VesselType.Vessel2.value:
                params_dict["vessel_params"]  = VesselType.Vessel2
            elif paramid == VesselType.Vessel3.value:
                params_dict["vessel_params"]  = VesselType.Vessel3
        
        if scaling_for_desired_v is None or scaling_for_desired_v == "":
            raise ValueError("FAIL: The value scaling_for_desired_v of the configuration.yaml was not configured and vesseltype 3 is selected.")
            
        
        if current_configuration["scaling_for_desired_v"]:
            scaling_for_desired_v = current_configuration["scaling_for_desired_v"]  
        
        vessel_model = params_dict["model_name"]
        vessel_parameter_set = params_dict["vessel_params"]
        _vessel_dynamics = VesselDynamics.from_model(vessel_model, vessel_parameter_set)

        dynvessel_id = self.generate_id()   # TODO: fix possible vessel id collisions -> make tests for it
        if vesselid:
            while dynvessel_id == vesselid:
                dynvessel_id = self.generate_id()
        
        dynamic_obstacle = obstacle.DynamicObstacle(dynvessel_id,
                                                    ObstacleType.UNKNOWN,
                                                    _vessel_dynamics.shape,
                                                    init_state,
                                                    None)
        
        vessel_id = self.generate_id() if vesselid is None else vesselid  

        # Creating the surface vessel 
        vessel = SurfaceVessel(dynamic_obstacle, _vessel_dynamics, vessel_id, dt)
        vessel.current_configuration = self.current_configuration
        vessel.id = vessel_id

        expected_maximum_ts_per_wp = self.current_configuration["scenario_pre_processing"]["expected_maximum_ts_per_wp"]
        # Create waypoints
        waypoints = divide_long_waypointpaths(waypoints,_vessel_dynamics.parameters.v_max*self.dt*expected_maximum_ts_per_wp)
        vessel.set_waypoints(waypoints)

        # Create ship name
        if ship_name is None:
            vessel.vessel_name = self._generate_ship_name()
        else:
            vessel.vessel_name = ship_name

        # Create MPC controller 
        
        controller = ModelPredictiveController(vessel, dt)
        controller.countdown_to_mpc_prediction_base = current_configuration["countdown_to_mpc_prediction_base"]
        controller.coverage_over_next_wp = current_configuration["coverage_over_next_wp"]
        controller.mpc_dt = current_configuration["mpc_dt"]
        controller.fail_save_mpc_dt = current_configuration["fail_save_mpc_dt"]
        controller.warn_save_mpc_dt = current_configuration["warn_save_mpc_dt"]
        
        controller.num_mpc_steps_base = current_configuration["horizonT"]+2
        controller.scaling_for_desired_v = scaling_for_desired_v
        controller.initialise()
        

        vessel.set_controller(controller)

        # Supplementary class updates
        VesselFactory.vessel_count += 1
        self.cargovesselcounter += 1

        return vessel

    def _generate_default_parameters(self):
        pass

    def _generate_ship_name(self):
        return f"Cargo{self.cargovesselcounter}"



class SControlledYawCargoVesselFactory(SControlledYawParamVesselFactory):
    """
    Factory for a MPC controlled vessel with a predefined vessel parameter selection 


    """

    def __init__(self, dt, current_configuration):
        super().__init__(dt,current_configuration)

    def get_vessel(self, init_state: State, waypoints, dt, ship_name=None, id=None, vesselid = None ):
        """
        Generates a vessel for vesselparameter set 1

        :param init_state: The initial state of the vessel.
        :param waypoints: The waypoints the vessel is supposed to reach. They may be subjected to additional post-processing.
        :param dt: Delta t the vessel is referenced at
        :param ship_name: A string giving the vessels name
        :param vesselid: Proposed vessel id
        :return: The vessel created
        
        """
        
        vessel = super().get_vessel(init_state=init_state, waypoints= waypoints, dt=dt, ship_name=ship_name, paramid=1, vesselid =vesselid)


        VesselFactory.vessel_count += 1
        self.cargovesselcounter += 1
        self.vessel_id = VesselFactory.vessel_count
        return vessel
