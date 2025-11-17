__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

import copy
import os

from commonocean.scenario.scenario import Scenario
from commonroad.geometry.shape import Rectangle, Circle
from numpy.random import uniform
from CollisionHandling.CollisionAvoiderManager import CollisionAvoider
from Environment.SurfaceVessel import SurfaceVessel
from Environment.VesselFactory import SControlledYawCargoVesselFactory, SControlledYawParamVesselFactory, VesselFactory, PMMVesselFactory
from CollisionHandling.CollisionDetector import CollisionDetector
from Environment.PathGenerator import PathGenerator
from Pipeline.Plotter import Plotter
from Simulator.Simulator import Simulator
from Util.Utilities import unzip
from commonocean.planning.planning_problem import *
from commonocean.scenario.obstacle import DynamicObstacle, StaticObstacle, ObstacleType
import numpy as np


def get_biggest_ship_size(models: List[SurfaceVessel]):
    """
    Helper method to get the maximal ship size

    :param models: List of SurfaceVessels
    """
    return max(list(map(lambda m: m.parameters.l, models)))


class SimulatorFactory:
    """
    Class for creating Simulator instances: Handles the proper setup regarding listeners, vessel-creation
    and initial path generations

    This method consists of:
        - A constructor
            - It initialised the factory to default values (which is generating a random scenario)
        - Configuration methods for setting the factories' behaviour.
        - The actual simulator generation function:
            - generate_scenario()
        - IO methods for further configuring the simulator
        - Helper methods
            - for deriving important parameters from imported scenarios

    The class variables of this simulation factory represents the configuration. With this configuration, the
    generate_scenario() method creates new Simulator-instances. Repeatedly calling generate_scenario() gives out
    separate Simulator-instances which are ``equal()`` to each other.


    """

    def __init__(self, dt):
        """
        Constructor for SimulatorFactory: Initializes the default values for the
        creation of a Simulation

        :param dt: Simulation time step
        """
        self.dt = dt
        self.verbose = False # If set to True, more stuff will be logged
        self.scenariodt = dt
        self.traffic_density = 2  # Number of vessels created
        self.with_avoidance = False  # Flag if collision avoider is used
        self.with_collision = False  # Flag if collision detector is used
        self.with_plotting = False  # Flag if simulation is plotted
        self.scenario_will_be_imported = False  # Flag if scenario is to be imported. self.models[] are then ignored.
        self.models = []  # A list of SurfaceVessels. A clone of these instances are deployed in the Simulation
        self.ratio = 6 / 9  # Aspect ratio for Displayer
        self.width_m = 300  # Width for the Displayer
        self.height_m = self.ratio * self.width_m  # Height for the Displayer
        self.obstacle_density = 0  # Number of obstacles
        self.obstacles = []  # Array of Obstacles
        self.dynamic_obstacles = []  # Array of DynamicObstacles
        self.problem_dict = None  # Problem Dictionary (part of an imported scenario)
        self.config_method = None  # Set to a method representing a predefined scenario. These are listed in this class
        # below. Each method for such a predefined scenario follows the regex "configurate_.*"
        self.do_generate_random_obstacle = False  # Flag if random obstacles are created
        self.with_post_processing = False  # Flag if pre-set methods should be executed following a simulation step.
        self.states_rate = None  # Rate at which states are stored in the recorded trajectory for later exporting
        self.instruction_set = dict()  # Instruction set for a structured manipulation of the SimulationFactory
        # configuration. See issue #38
        self.speed_vessel_factory = None  # A stored SpeedVesselFactory
        self.cargo_vessel_factory = None  # A stored CargoVesselFactory
        self.oil_tanker_factory = None  # A stored OiltankerFactory
        self.vesselc_factory = None # A stored vessel factory
        self.paramfactory = None
        self.used_physics_stepper = None  # If not None, contains a commonocean "Action" instance to be used
        # instead of the internal physics stepper
        self.using_displayer = False  # Flag if the Displayer is used
        self.runner = [] # A collection of methods to run after the simulation terminates
        self.collision_methods = []  # Methods to be executed, when the CollisionDetector detects a collision
        
        # By default terminate the scenario:
        def default_collision_reaction(a,b, simref):
            simref.is_running = False
            
        self.collision_methods.append(default_collision_reaction)
        
        self.extra_values_for_dynobst = dict()  # In case an external DynamicObstacle is used, this variable contains
        # additional information about the obstacle, if it is used in the CollisionAvoider. This information include
        # v_max and a_max

        # --- Misc configuration variables ---
        self.config_straight_lines_dist = 300
        self.current_configuration = None
        self.headon_second_angle = 0.0
        self.config_method_executed = False
        self.write_plot_graphs_to_file = False
        self.storepath = None  # Path to store output files
        self.configured = False # in the beginning, this SimulationFactory is not configured.

    def adjust_scenario_to_ship_size(self, max_ship_length: float):
        """
        Adjust the scenario so that it can accommodate the ships

        :param max_ship_length: Maximal possible length of all vessels.
        """
        if max_ship_length * 10 > self.width_m:
            self.width_m = max_ship_length * 10
            self.height_m = self.width_m * 2 / 3

    def generate_subfactories(self, scenario: Scenario, controller_type: str):
        """
        The input scenario is allocated to the generated vessel factories.
        :param scenario: Input scenario
        :param controller_type: Type of controllers to use
        """
        if controller_type == "mpc":
            self.vesselc_factory = SControlledYawParamVesselFactory(self.dt, self.current_configuration)
            self.vesselc_factory.scenario = scenario
        elif controller_type == "pid":
            self.vesselc_factory = PMMVesselFactory(self.dt, self.current_configuration)
            self.vesselc_factory.scenario = scenario
        else:
            raise NotImplementedError("Controller type {} is not implemented".format(controller_type))

    def obtain_save_path(self) -> str:
        """
        :return: Path for saving result graphs
        """

        if not self.write_plot_graphs_to_file:
            return None

        # Determining the save path
        current_configuration = self.current_configuration
        if current_configuration["general_simulator"]["export_to"] and len(current_configuration["general_simulator"]["export_to"]) > 0:
            storepath = current_configuration["general_simulator"]["export_to"]
        else:
            storepath = os.path.dirname(os.path.abspath(__file__))
            storepath = os.path.join(storepath, "../results/")

        # Checking if the path exists. If it does, and it is not empty, abort.
        # If the path does not exist, (so either the /results folder or the export_to-parameter has not been created), we create the path
        try:
            # Trying to create the path
            os.mkdir(storepath)
        except FileExistsError as e:
            # The path already exists
            if len(os.listdir(storepath)) != 0:
                # Path is not empty
                print("\033[91m"+" FAIL: The non-empty output folder "+str(storepath)+" already exists. Please delete it. "+"\033[0m")
                exit(1)
        except Exception as e:
            print("\033[91m"+" FAIL: An unknown problem occurred in the Plotter class while creating the output path: " + str(e) +"\033[0m")
            exit(1)
        self.storepath = storepath
        return storepath

    def update_current_configuration(self, current_configuration: dict):
        """
        Updates the currently used configuration
        :param current_configuration: Dictionary for the configuration as read from the config yaml
        """

        self.current_configuration = current_configuration

    def generate_scenario(self, already_existing_displayer=None) -> Simulator:
        """
        Creates a Simulator instance. The factory has to be configured beforehand.
        This method will create a simulator according to this configuration. Either the configuration consists of
        an imported scenario or an internal configuration method available from the SimulationFactory.

        If no valid configuration has been set, an exception is raised.

        :param already_existing_displayer: If not None, reuses an already existing Displayer instance, and the displayer will be used regardless of the configuration.
        :return: Simulation
        :rtype: Simulator
        """

        # --- Setup work ---
        if not self.is_configured():
            raise ValueError("Configuration is not complete")
        current_configuration = copy.deepcopy(self.current_configuration)
        
        width_m = self.width_m 
        obstacle_density = self.obstacle_density
        with_avoidance = self.with_avoidance
        with_plotting = self.with_plotting
        with_collisions = self.with_collision

        # --- Waypoint and model creation ---

        models = []
        dynamic_obstacles = []
        obstacles = []
        if self.models is not None and np.array(self.models).shape[0] > 0:
            # Through the configuration, SurfaceVessel objects have already been created. They are now duplicated to be used
            # in a simulation instance. The originals are kept in the simulation factory to be duplicated again if needed.
            
            for m in self.models:
                models.append(m.deep_copy())

            for d in self.dynamic_obstacles:
                dynamic_obstacles.append(copy.deepcopy(d))
            
            all_ids = []
            for m in models:
                all_ids.append(str(m.id))
                all_ids.append(str(m.dynamic_obstacle.obstacle_id))
            for m in dynamic_obstacles:
                all_ids.append(str(m.obstacle_id))
            
            assert len(np.unique(np.array(all_ids))) > 0, "Apparently, no unique ids are present"
            all_are_unique = len(np.unique(np.array(all_ids))) == len(np.array(all_ids)) 
            if not all_are_unique:
                raise ValueError("Duplicate ids of vessels have been configured. The current list of ids are: \n" + str(all_ids))
        else:
            raise ValueError("No models are being used")
        
        #  --- Adjust scenario size in relation to the ship size ---
        if models is not None and len(models) > 0:
            max_length_ship = get_biggest_ship_size(models)
        else:
            max_length_ship = 1

        if not self.scenario_will_be_imported:
            if models is not None and len(models) > 0:
                self.adjust_scenario_to_ship_size(
                    max_length_ship)

        else:
            # obstacles have already been imported! (check main.py)
            pass

        # --- Creating the Simulator object ---
        simulation = Simulator(models, self.dt)
        simulation.dynamic_obstacles = dynamic_obstacles
        simulation.maximum_runtime = int(current_configuration["general_simulator"]["maximum_runtime"])
        simulation.verbose = self.verbose
        if self.used_physics_stepper:
            simulation.set_action_method(self.used_physics_stepper)
            simulation.using_external = True
        
        for model in models:    
            model.controller.sim = simulation


        # --- Adding various listeners and end run functions ---
        using_displayer_p = current_configuration["general_simulator"]["using_displayer"]
        if using_displayer_p is None or type(using_displayer_p) != bool:
            self.using_displayer = False
        else:
            self.using_displayer = using_displayer_p


        if already_existing_displayer is None:
            if self.using_displayer:
                try:
                    from Simulator.Displayer import Displayer
                except Exception as e:
                    print('\033[91m' + "Warning: Displayer was activated with " + \
                          "apparently no display environment present. This happens e.g. " + \
                          "if this application is started in a server environment. \n A way to fix this is to set using_displayer = False." +'\033[0m')
                    print(str(e))
                    exit(1)
                self.adjust_scenario_to_ship_size(
                    max_length_ship)
                displayer = Displayer(models, obstacles, dynamic_obstacles, self.width_m, self.height_m)
                displayer.sim = simulation
                displayer.mark_mpc_states = current_configuration["general_simulator"]["mark_mpc_states"]
                simulation.add_event_listener(displayer)
                simulation.add_displayer_reference(displayer)
        else:
            # assuming that we use the Displayer, because we already have one
            displayer = already_existing_displayer
            displayer.sim = simulation
            displayer.models = models
            displayer.obstacles = obstacles
            displayer.time = 0
            displayer.time_label = None
            displayer.legend_label = None
            displayer.init_vessels()
        
        runner = self.runner
        if with_plotting:
            plotter = Plotter(simulation, obstacles, width_m, self.dt)
            plotter.dynamic_obstacles = dynamic_obstacles
            self.storepath = spath = self.obtain_save_path()
            plotter.write_plot_graphs_to_file = current_configuration["general_simulator"]["plotting"]["write_plot_graphs_to_file"]
            plotter.using_displayer = self.using_displayer
            plotter.storepath = spath
            simulation.add_event_listener(plotter)
            
            plotstoadd = current_configuration["general_simulator"]["plotting"]["listofplots"]
            if plotstoadd is None:
                runner.append(plotter.plot_mpc_divergence)
                runner.append(plotter.plot_velocities)
                runner.append(plotter.list_times)
                runner.append(plotter.output_time_stats)
                runner.append(plotter.plot_rainbow_spur)
                runner.append(plotter.plot_rainbow_spur_with_colavoid_states)
                runner.append(plotter.plot_control_signal)
                runner.append(plotter.plot_cross_error_control_waypointpath)
                runner.append(plotter.plot_rainbow_spur_with_timelines)
                runner.append(plotter.plot_rainbow_spur_with_waypoint_path_connections)
                runner.append(plotter.plot_acc_control_signal_forall_vessels)
                runner.append(plotter.plot_yaw_control_signal_forall_vessels)
            else: 
                for p in plotstoadd:
                    if p == "plot_mpc_divergence":        
                        runner.append(plotter.plot_mpc_divergence)
                    elif p == "plot_velocities":
                        runner.append(plotter.plot_velocities)
                    elif p == "list_times":
                        runner.append(plotter.list_times)
                    elif p == "output_time_stats":
                        runner.append(plotter.output_time_stats)
                    elif p == "plot_rainbow_spur":
                        runner.append(plotter.plot_rainbow_spur)
                    elif p == "plot_rainbow_spur_with_colavoid_states":
                        runner.append(plotter.plot_rainbow_spur_with_colavoid_states)
                    elif p == "plot_control_signal":
                        runner.append(plotter.plot_control_signal)
                    elif p == "plot_cross_error_control_waypointpath":
                        runner.append(plotter.plot_cross_error_control_waypointpath)
                    elif p == "plot_rainbow_spur_with_timelines":
                        runner.append(plotter.plot_rainbow_spur_with_timelines)
                    elif p == "plot_rainbow_spur_with_waypoint_path_connections":
                        runner.append(plotter.plot_rainbow_spur_with_waypoint_path_connections)
                    elif p == "plot_acc_control_signal_forall_vessels":
                        runner.append(plotter.plot_acc_control_signal_forall_vessels)
                    elif p == "plot_yaw_control_signal_forall_vessels":
                        runner.append(plotter.plot_yaw_control_signal_forall_vessels)
                    else:
                        raise ValueError("Invalid plot string given ")

        # --- Creating collision listeners ----

        if with_collisions:
            if (self.obstacles is not None) or (len(simulation.dynamic_obstacles) != 0):
                collision_detector = CollisionDetector(models, obstacles)
                collision_detector.sim = simulation
                collision_detector.dynamic_obstacles = dynamic_obstacles    
                simulation.add_event_listener(collision_detector)
                if self.using_displayer:
                    collision_detector.add_displayer_link(displayer)
                collision_detector.collision_methods = self.collision_methods
        if with_avoidance:
            collisionavoider = CollisionAvoider(models, obstacles, self.dt, current_configuration)
            collisionavoider.sim = simulation
            collisionavoider.dynamic_obstacles = dynamic_obstacles
            collisionavoider.extra_values_for_dynobst = self.extra_values_for_dynobst
            collisionavoider.init_concrete_collision_avoider()
            if self.using_displayer:
                collisionavoider.displayer = displayer
            simulation.add_event_listener(collisionavoider)

        simulation.set_end_run_function(runner)
        simulation.set_record_step(self.states_rate)  # Sets the rate at which the states are documented
        print("Created simulation")
        return simulation
    
    def configure_simulation_factory(self, models: List[SurfaceVessel] = None, 
                                     dynObsts: List[DynamicObstacle] = None, 
                                     obsts: List[StaticObstacle] = None,
                                     runnerlist = None, 
                                     states_rate = 1,
                                     current_configuration = None):
        """
        Configuration method for the simulation factory.
        Calling this method will overwrite a currently present configuration with a new configuration with the parameters given.
        The list of parameters given constitute the new configuration of the simulation factory. Subsequently calling generate_scenario() will
        create a simulation instance according to this configuration. The configuration will stay the same after calling generate_scenario(), 
        which means that calling generate_scenario() multiple times will produce separate simulator instances all of which will behave identically,
        provided the configuration of the simulator factory has not been altered in between the simulator generations.

        NOTE: Note that some more general configuration parameters such as the used simulation delta t or controller parameters such as the mpc prediction horizon
        are defined in the configuration.yaml i.e. the dictionary passed to the SimulationFactory when calling generate_scenario(). On the other hand, 
        complex objects such as vessels, DynamicObstacles or functions (passed in runnerlist) have to be passed explicitly to the configuration.

        NOTE: Passing one parameter as empty (None) will not prevent that specific configuration element to be overwritten. A new configuration
        needs to also have all the parameters passed which are not intended to be changed. Leaving one parameter as None will delete this parameter 
        from the current configuration if it was present before.

        The configuration of the simulation factory defines a simulation instance as a whole and consists of:
        :param obsts: List of static obstacles
        :param models: A list of SurfaceVessels
        :param dynObsts: A list of DynamicObstacles
        :param runnerlist: A list of functions called by the simulator after the simulation terminates. 
        :param states_rate: Frequency of recording states
        :param current_configuration: If nonempty, the current configuration will be overwritten by this. current_configuration is a dictionary in the format of the configuration.yaml
        The signature of an element of the :param runnerlist: is runner(sim), with sim being a reference to the simulation instance.

        """

        assert not( models is None or len(models) == 0 )
        
        copiedmodels = []
        
        
        self.models = models
        self.dynamic_obstacles = dynObsts
        self.runner = runnerlist
        self.obstacles = obsts
        assert not(current_configuration is None)

        self.current_configuration = copy.deepcopy(current_configuration)
        self.states_rate = states_rate
        self.with_avoidance = current_configuration["general_simulator"]["using_collision_avoider"]
        self.with_collision = current_configuration["general_simulator"]["using_collision_detection"]
        self.with_plotting = current_configuration["general_simulator"]["plotting"]["do_plotting"]
        self.write_plot_graphs_to_file = current_configuration["general_simulator"]["plotting"]["write_plot_graphs_to_file"]

        self.width_m = current_configuration["general_simulator"]["width_m"] 
        self.height_m = current_configuration["general_simulator"]["height_m"] 
        self.dt = current_configuration["general_simulator"]["dt"]
        self.verbose = current_configuration["general_simulator"]["verbose"]

        self.configured = True
    
    def is_configured(self) -> bool:
        """
        Returns True iff the SimulationFactory has been configured successfully.
        """
        configured = True
        if self.current_configuration is None:
            configured = False
        if self.models is None or len(self.models) == 0:
            configured = False
        if self.current_configuration is None or self.with_avoidance is None or self.with_collision is None or  self.with_plotting is None or  self.write_plot_graphs_to_file is None:
            configured = False
        if self.width_m is None or self.height_m is None:
            configured = False
        if "general_simulator" not in self.current_configuration.keys():
            configured = False
        if "scenario_selection" not in self.current_configuration.keys():
            configured = False
        
        if self.configured ==False and configured == False:
            print("SimulationFactory has not been configured through the configure_simulation_factory().\n This should not be the case")
            self.configured = True
        return configured

    def __str__(self):
        if self.is_configured():
            stringbuilding = "Configured SimulationFactory\n"
            stringbuilding += "It has "+str(np.array(self.models).size()[0]) + " SurfaceVessels"

        else:
            stringbuilding = "Unconfigured SimulationFactory\n"
        
        return stringbuilding

        pass