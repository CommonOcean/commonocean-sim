__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

import copy
import math
import os
from typing import List, Tuple, Union
from commonroad.common.util import make_valid_orientation
from Environment.SurfaceVessel import SurfaceVessel
from Util.Utilities import map_to_new_scale
from commonocean.planning.goal import GoalRegion
from commonocean.planning.planning_problem import PlanningProblem, PlanningProblemSet
from commonocean.prediction.prediction import TrajectoryPrediction
from commonocean.scenario.state import YPState, State, YPStateSIM, PMStateSIM, PMState, InitialState
from commonocean.scenario.trajectory import Trajectory
from matplotlib import pyplot as plt
import numpy as np
from commonroad.geometry.shape import Rectangle
from Util.SimulationProfiles import configurate_avoider_crossing, configurate_avoider_headon_test_cargo_diagonal, configurate_avoider_headon_variational_test_mpc_guided, configurate_avoider_overtaking, configurate_big_s_shaped, configurate_demo_4, configurate_more_or_less_straight_line_spline, configurate_random_scenario, configurate_avoider_crossing_with_dynamic_obs, configurate_straight_line_with_PMM_PID_controlled, configure_busy
from Simulator.SimulatorFactory import SimulatorFactory
from commonocean.scenario.obstacle import DynamicObstacle, StaticObstacle
from commonocean.scenario.scenario import Scenario, ScenarioID, Tag
from commonocean.common.file_writer import CommonOceanFileWriter
from commonocean.common.file_reader import CommonOceanFileReader
from commonocean.common.solution import VesselModel, VesselType
import enum
from commonocean.visualization.MPRenderer import MPRenderer

from Util.Geometry import extract_center_point_of_region
import vesselmodels.parameters_vessel_1 as p1


@enum.unique
class ObstacleType(enum.Enum):
    """ Enum containing all possible obstacle types defined in CommonOcean."""
    UNKNOWN = "unknown"
    BUOY = "buoy"
    LAND = "land"
    MOTORVESSEL = "motorvessel"
    SAILINGVESSEL = "sailingvessel"
    FISHINGVESSEL = "fishingvessel"
    MILITARYVESSEL = "militaryvessel"
    CARGOSHIP = "cargoship"
    VESSELNOTUNDERCOMMAND = "vesselNotUnderCommand"
    RESTRICTEDMANEUVERABILITYVESSEL = "restrictedManeuverabilityVessel"
    ANCHOREDVESSEL = "anchoredvessel"
    WINDFARM = "windfarm"
    OILRIG = "oilrig"


def input_mode_handler(current_configuration: dict):
    """

    Verifying validity of imported configuration dictionary.
    This method raises an exception if the configuration is not ok.

    :param current_configuration: The configuration to check
    """

    using_collision_avoider = current_configuration["general_simulator"]["using_collision_avoider"]
    using_collision_detection = current_configuration["general_simulator"]["using_collision_detection"]
    do_plotting = current_configuration["general_simulator"]["plotting"]["do_plotting"]

    if using_collision_avoider is None or type(using_collision_avoider) != bool:
        raise ValueError("Check configuration.yaml: Missing/invalid value for using_collision_avoider")

    if using_collision_detection is None or type(using_collision_detection) != bool:
        raise ValueError("Check configuration.yaml: Missing/invalid value for using_collision_detection")

    if do_plotting is None or type(do_plotting) != bool:
        raise ValueError("Check configuration.yaml: Missing/invalid value for do_plotting")

    write_plot_graphs_to_file = current_configuration["general_simulator"]["plotting"]["write_plot_graphs_to_file"]
    if write_plot_graphs_to_file is None or type(write_plot_graphs_to_file) != bool:
        raise ValueError("Check configuration.yaml: Missing/invalid value for write_plot_graphs_to_file")


def export_to_gif_rendering(savingpath_of_previous_save, store_path: str, models: List[SurfaceVessel], scenario:Scenario, frame_count:int):
    """
    Rendering a GIF animation of the simulation.

    TODO: ensure that both SurfaceVessel and Dynobst are animated

    """

    # We create a planning problem set
    pps = []
    from commonroad.common.util import Interval, AngleInterval
    for model in models:
        
        # Creating the initial_state
        initial_state = YPState(**{'position': model.waypoints[0], 'orientation': model._state_list[0].orientation, 'time_step': model._state_list[0].time_step, 'velocity': model._state_list[0].velocity})

        # Creating the goal_state
        goal_position = Rectangle(**{'length': 10, 'width': 10,'orientation': 0, 'center': model.state.position})
        goal_orientation = AngleInterval(**{'start':0, 'end': 1})
        goal_state = YPState(**{'position': model.state.position , 'time_step': model.state.time_step, 'orientation': goal_orientation,'velocity':model.state.velocity})
        goal_state.position = goal_position
        goal_state.orientation = goal_orientation
        try:
            goal_state.time_step = Interval(goal_state.time_step,goal_state.time_step)
        except Exception as e:
            pass
        try:
            goal_state.velocity = Interval(goal_state.velocity,goal_state.velocity)
        except Exception as e:
            pass

        # Creating a goal region
        goal_region = GoalRegion(state_list= [goal_state])

        # Creating a PlanningProblem
        planning_problem_id = scenario.generate_object_id()
        planning_problem = PlanningProblem(planning_problem_id,initial_state,goal_region)
        pps.append(planning_problem)
    planning_problem_set = PlanningProblemSet(pps)

    try:
        
        scenario, planning_problem_set = CommonOceanFileReader(savingpath_of_previous_save).open()
        plt.figure(figsize=(25, 10))
        rnd = MPRenderer()
        scenario.draw(rnd)
        planning_problem_set.draw(rnd)
        rnd.render(show=True)
        
        plt.figure(figsize=(9, 4))
        plt.gca().set_aspect('equal')
        plt.savefig(os.path.join(store_path, 'scenario_static.png'))
        
    except Exception as e:
        print("Failed to render scenario as gif: Reason: "+ str(e))
    

def adding_models_as_dynamic_obstacles(scenario: Scenario, models: List[SurfaceVessel]):
    """
    Helper function which adds all models to the scenario object
    :param scenario: The scenario
    :param models: The models to be added

    """
    for model in models:
        dynobst = model.dynamic_obstacle
        scenario.add_objects(dynobst)


def remap_dynamic_obstacles(scenariodt:float, systemdt:float, dynobst: DynamicObstacle):
    """
    Builds a new dynamic obstacle with interpolated states between its determined planned trajectory

    :param scenariodt: Delta t of the DynamicObstacle defined by the scenario
    :param systemdt: Systemwide delta t for the simulation
    :param dynobst: The DynamicObstacle which state_list is modified to also include steps inbetween its trajectory states
    """

    if scenariodt <= systemdt:
        # We only add trajectory states inbetween
        return dynobst

    old_state_list = dynobst.prediction.trajectory.state_list
    new_state_list = []
    last_original_state = old_state_list[-1]
    last_original_timestep = last_original_state.time_step * scenariodt

    current_timestep = old_state_list[0].time_step

    while current_timestep < last_original_timestep-1:

        #selected_state = old_state_list[int(current_timestep)]
        #projected_time_dts = (selected_state.time_step * systemdt) / scenariodt

        projected_time_dts = (current_timestep * systemdt) / scenariodt

        if projected_time_dts > old_state_list[-1].time_step or projected_time_dts +1 > old_state_list[-1].time_step:
            break

        try:
            lower_projected_time_dts = math.floor(projected_time_dts)            # old scale 1
            upper_projected_time_dts = math.floor(projected_time_dts) + 1        # old scale 2

            lowerstate = dynobst.state_at_time(lower_projected_time_dts)
            upperstate = dynobst.state_at_time(upper_projected_time_dts)
            if (lowerstate is None) or (upperstate is None):
                ValueError("Failed to obtain state")

            statea_comp = lowerstate.position[0]
            stateb_comp = upperstate.position[0]
            scaled_state_comp = map_to_new_scale(lower_projected_time_dts, upper_projected_time_dts, statea_comp, stateb_comp,   projected_time_dts)
            new_state_position_0 = scaled_state_comp

            statea_comp = lowerstate.position[1]
            stateb_comp = upperstate.position[1]
            scaled_state_comp = map_to_new_scale(lower_projected_time_dts, upper_projected_time_dts, statea_comp, stateb_comp,   projected_time_dts)
            new_state_position_1 = scaled_state_comp

            statea_comp = lowerstate.orientation
            stateb_comp = upperstate.orientation
            scaled_state_comp = map_to_new_scale(lower_projected_time_dts, upper_projected_time_dts, statea_comp, stateb_comp,   projected_time_dts)
            new_state_orientation = scaled_state_comp

            statea_comp = lowerstate.velocity
            stateb_comp = upperstate.velocity
            scaled_state_comp = map_to_new_scale(lower_projected_time_dts, upper_projected_time_dts, statea_comp, stateb_comp,   projected_time_dts)
            new_state_velocity = scaled_state_comp

            new_state_acceleration = None
            try:
                statea_comp = lowerstate.acceleration
                stateb_comp = upperstate.acceleration
                scaled_state_comp = map_to_new_scale(lower_projected_time_dts, upper_projected_time_dts, statea_comp, stateb_comp,   projected_time_dts)
                new_state_acceleration = scaled_state_comp
            except Exception as e:
                pass

            new_state = YPState(position=np.array([new_state_position_0,new_state_position_1], dtype='float64'),
                                        velocity=new_state_velocity,
                                        orientation=new_state_orientation,
                                        time_step=int(current_timestep)
                                        )

            last_added = new_state

            current_timestep += systemdt
            current_timestep = int(current_timestep)

            new_state_list.append(new_state)

        except ValueError as e:
            break

    trajectory_pp = Trajectory(dynobst.prediction.trajectory.initial_time_step, new_state_list)
    trajectory_p = TrajectoryPrediction(trajectory=trajectory_pp,
                                        shape=dynobst.obstacle_shape)
    return DynamicObstacle(obstacle_id = dynobst.obstacle_id,
                           obstacle_type = dynobst.obstacle_type,
                           obstacle_shape = dynobst.obstacle_shape,
                           initial_state= dynobst.initial_state,
                           prediction = trajectory_p)


def check_tags(in_tags, tag_list):
    """
    Checks if any tags have been specified.
    :param in_tags: input tags
    :param tag_list: list of all possible tags
    """
    if not in_tags:
        print("Tags can not be empty!")
        return False
    for t in in_tags:
        if not (t in tag_list):
            print("Invalid tag(s)!")
            return False
    return True


def estimate_file_size(simulator) -> float:
    """
    Calculates the estimated size of the resulting XML-File
    :param simulator: the simulator after termination
    :return: Size
    """
    # calcs byte size of to be written XML
    bytenum = 0
    for model in simulator.models:
        bytenum += len(model._state_list) * 450
    bytenum += 100000
    bytenum = bytenum / 1000000
    return bytenum


class SimulationIO:
    """
    Class for handling the importing and exporting of simulation scenarios.
    Also handles the relevant terminal dialog for that job
    """

    def load_simulator(self, sim):
        """
        Sets the simulator
        """
        self.simulator = sim

    def get_imported_setup(self) -> Tuple[PlanningProblemSet, List[DynamicObstacle| StaticObstacle]]:
        """
        Getter for imported elements.
        :return: the PlanningProblem set which is equivalent with a vessel set for us and static obstacles
        """
        return self.planing_problem_set.planning_problem_dict, self.static_obstacles

    def __init__(self, simfac=None):
        """"
        Constructor for SimulationIO. 
        If a SimulationFactory is passed, then an imported scenario imported through this IO class
        will configurate the passed SimulationFactory
        
        :param simfac: SimulationFactory to be used as an import target.
        """
        self.current_configuration = None # The dictionary holding the current configuration of the referenced simulation factory
        self.sim_fac = simfac    # Reference to simulation factory
        self.simulator = None   # Reference to simulator
        self.benchmark_id = None   # Imported or exported benchmark id
        self.scenario = None      # Scenario object which is last imported or exported 
        self.planing_problem_set = None   # Planning problem set of the scenario object which is last imported or exported 
        self.static_obstacles = None  # Any set of static obstacles which are imported
        self.author = None      # Author of the used scenario
        self.affiliation = None # Affiliation of the used scenario
        self.source = None      # Source of the used scenario
        self.tags = None        # Tags of the used scenario
        self.location = None    # Location of the used scenario
        self.distancebetweenwaypoints = 100   # When importing an obstacle from comonocean-RL context into commonocean-SIM context, generated waypoints have at least distancebetweenwaypoints [m] of distance
        self.scenario = None  # A scenario reference. This reference will be filled when ever (1) a scenario is created from a preconfigured scenario or (2) if a scenario is imported.

    def export_scenario(self,current_configuration = None):
        """
        Handles the exporting of scenarios.

        Creates an XML file, and a GIF animation of the scenario in which the movements of the vessels of the planning problem are also visible.
        
        Regarding the XML:
        We create a XML scenario file by (only) taking the SIM controlled vessel and crafting a DynamicObstacle
        which has the trajectory constisting of the path the SIM controlled vessel took.
        Also, the created DynamicObstacle has the same id as the SIM vessel.
        These DynamicObstacles (corresponding to all SIM vessels) are then added into the scenario to be exported to XML.

        Regarding the GIF:
        The gif will show (if successfully generated) the movement of obstacles and SIM controlled vessel.

        :param current_configuration: Optional configuration which defines where to export
        """

        current_configuration = current_configuration if (not current_configuration is None) else (self.sim_fac.current_configuration if (not self.sim_fac is None) else None)

        # Checking if we have access to an output path
        if current_configuration is None:
            if self.sim_fac:
                store_path = self.sim_fac.store_path
                if (store_path is None) or len(store_path) != 0:
                    store_path = self.sim_fac.storepath
        elif current_configuration["general_simulator"]["export_to"] and len(current_configuration["general_simulator"]["export_to"]) > 0:
            file_path = os.path.dirname(os.path.abspath(__file__))
            store_path = os.path.join(file_path,  current_configuration["general_simulator"]["export_to"])
        else:
            store_path = os.path.dirname(os.path.abspath(__file__))
            store_path = os.path.join(store_path, "../results")
        if store_path is None or len(store_path) == 0:
            raise ValueError("The method export_scenario() has been called with no export path specified anywhere. Also, no path could be created.")
        
        # Creating export path if not already existing
        if not os.path.exists(store_path):
            os.makedirs(store_path)

        # Creating a scenario object
        if self.scenario is None: 
            print("Creating scenario object...")
            scenario = Scenario(self.simulator.dt, "ZAM_AAA-3_20250129_T-1", None, None, None, None)
        else:
            scenario = copy.deepcopy(self.scenario)

        scenario.author = "Homer Simpson"
        scenario.affiliation = "University of Universal Studios"
        scenario.source = "Imagination"

        scenario.dt = self.simulator.dt
        scenario.tags = {Tag.OPENSEA}  # add something like Tag.Simulation

        # adding trajectory of simulated SurfaceVessels as dynamic obstacles to the scenario
        models = self.simulator.models
        for model in models:
            used_dynobst = model.dynamic_obstacle
            
            # doing some non-conventional manipulation such as changing obstacle_id: So, a copy is safer.
            used_dynobst = copy.deepcopy(used_dynobst) 

            # Turning the dynamic obstacle assigned to the SurfaceVessel model into the model: 
            used_dynobst.prediction = model.get_end_traj_pred_object()
            used_dynobst.initial_state = model.init_state
            used_dynobst._obstacle_id = model.id
            scenario.add_objects(used_dynobst)
        
        # adding (interpolated) trajectory of dynamic obstacles to the scenario
        dynamicobstacles = self.simulator.dynamic_obstacles
        for dynobst in dynamicobstacles:
            copiedobst = copy.deepcopy(dynobst)
            scenario.remove_obstacle(dynobst)
            scenario.add_objects(copiedobst)
        
        print("Created scenario object!")
        
        # Now exporting to XML file
        print("Now exporting to XML file...")
        sizeb = estimate_file_size(self.simulator)
        print("Exporting the XML takes approximatedly " + str(sizeb)+ " MB")
        file_writer = CommonOceanFileWriter(scenario, self.planing_problem_set)  # solved ProblemSet.
        savingpath = os.path.join(store_path, str(scenario.scenario_id) + "_simulation.xml")
        file_writer.write_scenario_to_file(savingpath)
        print("Wrote scenario to file")
        
        export_to_gif_rendering(savingpath, store_path, models, scenario,10)

    def convert_rl_ship_object_to_dynamic_obstacle(self, rl_ship):
        """
        This method will convert RL ship objects (gym_commonroad.action.Vehicle) to
        DynamicObstacle objects, so they can be used by the co_sim
        
        It then allocates the DynamicObstacle to the Simulation Factory

        :param rl_ship: A reference to the ego vessel in the commonocean_rl context
        """
        
        assert not (self.sim_fac is None), "Requires the SimulationFactory to be passed to IO"

        # Emulate the shape of the RL vessel to be a dynamic obstacle shape
        new_shape = Rectangle(length=rl_ship.parameters.l,
                              width=rl_ship.parameters.w,
                              center=None,
                              orientation=rl_ship.state.orientation)
        id = self.scenario.generate_object_id()
        # Create the RL obstacle
        new_dyn_obst = DynamicObstacle(obstacle_id=id,
                                       obstacle_type=ObstacleType.CARGOSHIP,
                                       obstacle_shape=new_shape,
                                       initial_state=rl_ship.state,
                                       prediction=None,
                                       )
        # Add RL obstacle to the simulation factory for later use
        self.sim_fac.extra_values_for_dynobst[id] = rl_ship.parameters
        self.sim_fac.dynamic_obstacles_rl.append(new_dyn_obst)


    def convert_scenario_pp_to_surface_vessels(self, 
                                               initialstate: State, 
                                               wplist: np.ndarray, 
                                               goal: np.ndarray, 
                                               dt: float,
                                               vesselparams: int, 
                                               vesselid: int,
                                               controller_type: str) -> SurfaceVessel:
        """
        Converts a Planning Problem to a SurfaceVessel object (commonocean_sim).
        The occupancy states of the Dynamic Obstacle are used to create a waypoint list.
        The SurfaceVessel is then returned.

        :param initialstate: First state for the SurfaceVessel
        :param wplist: Waypoints for the SurfaceVessel. These waypoints will be further processed if needed.
        If the waypoints are None, waypoints will be generated based on initialstate and goal.
        :param goal: Goal position for the vessel to reach.
        :param dt: Time dt
        :param vesselparams: Vessel parameter set: 1,2 or 3 
        :param vesselid: A suggested id for the surface vessel.

        :return: A SurfaceVessel

        """
        assert not (self.sim_fac is None), "Requires the SimulationFactory to be passed to IO"
        assert not (self.current_configuration is None), "Requires a configuration dictionary to be assigned the self.current_configuration attribute of the IO"
        
        # We may change the initialstate, hence we only work with a copy of it
        copyof_initial_state = copy.deepcopy(initialstate)

        pre_a_max = p1.parameters_vessel_1().a_max
        pre_v_max = p1.parameters_vessel_1().v_max
        
        if controller_type == "mpc":
            if type(copyof_initial_state) is YPState or type(copyof_initial_state) is InitialState:
                YPStateSIM(position=copyof_initial_state.position, orientation=copyof_initial_state.orientation, velocity=copyof_initial_state.velocity, acceleration=0.0, yaw_rate=0.0)
            elif type(copyof_initial_state) is PMState:
                YPStateSIM(position=copyof_initial_state.position, orientation=make_valid_orientation(np.arctan2(copyof_initial_state.velocity_y, copyof_initial_state.velocity)),
                           velocity=np.sqrt(copyof_initial_state.velocity**2 + copyof_initial_state.velocity_y**2), acceleration=0.0, yaw_rate=0.0)
            else:
                try:
                    YPStateSIM(position=copyof_initial_state.position, orientation=copyof_initial_state.orientation,
                               velocity=copyof_initial_state.velocity, acceleration=0.0, yaw_rate=0.0)
                except:
                    raise ValueError("Transformation to YPStateSIM class for given state not specified")
        elif controller_type == "pid":
            if type(copyof_initial_state) is PMState or type(copyof_initial_state) is InitialState:
                PMStateSIM(position=copyof_initial_state.position, orientation=copyof_initial_state.orientation, velocity=copyof_initial_state.velocity, velocity_y=copyof_initial_state.velocity_y, acceleration=0.0, acceleration_y=0.0)
            elif type(copyof_initial_state) is YPState:
                PMStateSIM(position=copyof_initial_state.position, velocity=copyof_initial_state.velocity*np.cos(copyof_initial_state.orientation), velocity_y=copyof_initial_state.velocity*np.sin(copyof_initial_state.orientation), acceleration=0.0, acceleration_y=0.0)
            else:
                try:
                    PMStateSIM(position=copyof_initial_state.position, orientation=copyof_initial_state.orientation, velocity=copyof_initial_state.velocity, velocity_y=copyof_initial_state.velocity_y, acceleration=0.0, acceleration_y=0.0)
                except:
                    raise ValueError("Transformation to PMStateSIM class for given state not specified")
        else:
            raise ValueError("State class for selected controller type not specified")
        # Generate waypoint list for the vessel.
        if wplist is None or len(wplist) == 0:
            goal_wp = goal #wplist[-1] copy.deepcopy(final_state.position)
            start_wp = initialstate.position # copyof_initial_state.position
            v = np.array([goal_wp[0] - start_wp[0], goal_wp[1] - start_wp[1]], dtype='float64')
            # No waypoint list has been passed. So we build our own waypoint list given the start and goal state
            time_to_desired_vel = pre_v_max / pre_a_max
            wpdist = 0.5 * np.square(time_to_desired_vel) * pre_a_max
            n = np.max([int(np.linalg.norm(v, 2) / wpdist) , 20])   # number of waypath parts
            
            waypoints =  [] # [copyof_initial_state.position]
            
            u = v / np.linalg.norm(v,2)
            totaldistance = np.linalg.norm(v,2)
            distanceperwp = totaldistance / n
            for i in range(n):
                waypoints.append(np.add(start_wp, u * distanceperwp * i))
        else:
            # We use the given waypoint list
            waypoints = wplist

        waypoints = np.array(waypoints, dtype='float64')

        # Selecting parameter sets for the vessel
        vessel_factory = self.sim_fac.vesselc_factory
        
        # Creating vessel
        new_vessel = vessel_factory.get_vessel(copyof_initial_state,
                                            waypoints,
                                            dt=dt,
                                            paramid=vesselparams,
                                            ship_name = "V_"+str(vesselid)+"_SIM",
                                            vesselid = vesselid) 
        
        return new_vessel


    def convert_dynamic_obstacles_to_surface_vessels(self, dynobst: DynamicObstacle, vesselparams:dict = None):
        """
        Converts a DynamicObstacle to a SurfaceVessel object (commonocean_sim).
        Uses the occupancy states of the Dynamic Obstacle to create a waypoint list.
        The SurfaceVessel is then added to the Simulation Factory

        :param dynobst: The dynamic obstacle which is converted to a controlled surface vessel (by this simulator)
        :param vesselparams: Dictionary datastructure, specifying the used parameter set for the vessel dynamics. If None, a default parameter set is used.

        """
        assert not (self.sim_fac is None), "Requires the SimulationFactory to be passed to IO"
        
        # Distance between waypoints
        d = self.distancebetweenwaypoints

        # Ascertain the first and last state 
        final_state = dynobst.prediction.trajectory.state_list[-1]
        copyof_initial_state = copy.deepcopy(dynobst.initial_state)
        copyof_initial_state.velocity_y = 0

        # Constructing first and last waypoint
        path = [copyof_initial_state.position]
        goal_wp = copy.deepcopy(final_state.position)
        start_wp = copyof_initial_state.position
        v = np.array([goal_wp[0] - start_wp[0], goal_wp[1] - start_wp[1]], dtype='float64')
        u = v / np.linalg.norm(v)

        # Constructing a list of waypoints between start waypoint and end waypoint
        next_wp = np.add(start_wp, u * d)
        while np.linalg.norm(np.subtract(next_wp, start_wp)) < np.linalg.norm(np.subtract(goal_wp, start_wp)):
            path.append(next_wp)
            next_wp = np.add(next_wp, u * d)
        path.append(goal_wp)
        path = np.array(path, dtype='float64')
        
        # Creating vessel
        if not vesselparams is None:
            vessel_factory = self.sim_fac.vesselc_factory
            vessel_factory.vessel_type = vesselparams["vesseltype"]
            vessel_factory.vessel_model = vesselparams["vesselmodel"]
            new_vessel = vessel_factory.get_vessel(copyof_initial_state,
                                                path,
                                                dt=self.sim_fac.dt,
                                                ship_name=str(dynobst.obstacle_id)+"-SIM",
                                                id=dynobst.obstacle_id)
        else:
            vessel_factory = self.sim_fac.vesselc_factory
            new_vessel = vessel_factory.get_vessel(copyof_initial_state,
                                                path,
                                                dt=self.sim_fac.dt,
                                                ship_name=str(dynobst.obstacle_id)+"-SIM",
                                                id=dynobst.obstacle_id)

        self.sim_fac.models.append(new_vessel)


    def import_rl_scenario(self, scenario, rl_ship, artificial_action, interactive_dynamic_obstacles, controller_type):
        """
        Imports a scenario in the wrapper context for commonocean_rl.

        In RL context, this requires a social vessel to be controlled by the simulator and the ego vessel controlled
        by the RL. The RL vessel is rl_ship. The social vessel may be controlled by the same stepper as the RL ego,
        thus artificial_action contains the stepper for the social vessel which will be used instead of the simulator's.

        :param scenario: The imported scenario
        :param rl_ship: A Vehicle instance of commonocean_RL
        :param artificial_action: An Action instance which hosts the stepper for the social vessel
        :param interactive_dynamic_obstacles: A list of DynamicObstacles to be imported
        """

        self.scenario = scenario
        self.sim_fac.states_rate = 1
        self.sim_fac.generate_subfactories(scenario, controller_type=controller_type)

        # Getting DynamicObstacle objects
        dynamic_obstacles = []
        for structures in interactive_dynamic_obstacles:
            dynamic_obstacles.append(structures['object'])

        if dynamic_obstacles is None or len(dynamic_obstacles) == 0:
            raise ValueError("No social vessel has been imported")

        
        # Adding dynamic obstacles to simulator factory as new models:
        for dynobs in interactive_dynamic_obstacles:
            vesselparams = {'vesseltype': VesselType(dynobs['vesseltype']), 'vesselmodel': VesselModel(dynobs['vesselmodel'])}
            self.convert_dynamic_obstacles_to_surface_vessels(dynobs["object"], vesselparams=vesselparams)
        
        # Adding the RL ego vessel to the simulator factory as a dynamic obstacle
        self.convert_rl_ship_object_to_dynamic_obstacle(rl_ship)

        # Adding static obstacles to simulator factory
        self.sim_fac.obstacle = []
        for staticobst in scenario.static_obstacles:
            self.sim_fac.obstacles.append(staticobst)
        
        # Initialize the initial state
        artificial_action.reset(self.sim_fac.models[0].state, self.sim_fac.dt)

        # Override commonocean-RL stepper of its obstacles with the SIM stepper.
        def physics_stepper_wrapper(signal):
            artificial_action.step(signal)
            new_state = artificial_action.vehicle.state
            return new_state

        self.sim_fac.used_physics_stepper = physics_stepper_wrapper

    def import_scenario(self, path: str, vesselparams: Union[int, dict], controller_type: str) -> Tuple[List[SurfaceVessel], List[DynamicObstacle], List[StaticObstacle], List]:
        """
        Imports a scenario from the commonocean XML file format into a configuration of the simulator factory.
        Calling this function returns the necessary parameters in order to configure the simulation factory.

        :param path: The absolute path to the XML-File the user wants to import
        :param vesselparams: The parameter set (number 1,2,3) of the vessel used
        :return: List of SurfaceVessels ,  DynamicObstacles , StaticObstacles , and a list of end-run-methods.  
        """

        print("Reading file.")
        file = CommonOceanFileReader(path)
        self.scenario, self.planing_problem_set = file.open()
        scenario = self.scenario
        scenariodt = scenario.dt

        # Check if all the necessary attributes of imported scenario are filled!
        self.check_scenario_for_missing_values()

        # Preparing the simulation factory for configuration
        dt = self.sim_fac.dt  # NOTE: We overwrite the dt of the imported scenario with the dt given by the sim configuration yaml
        self.static_obstacles = self.scenario.static_obstacles
        self.sim_fac.models = []
        self.sim_fac.states_rate = 1

        # Generating all vessel factories
        self.sim_fac.generate_subfactories(scenario, controller_type=controller_type)

        # Reading the planning problems and using the vessel factories to convert them to SurfaceVessel objects
        models = []
        for id_and_pp in self.planing_problem_set._planning_problem_dict.values():
            if id_and_pp.waypoints:
                waypoints = id_and_pp.generate_reference_points_from_waypoint()
            else:
                waypoints = None

            goalposition = extract_center_point_of_region(id_and_pp.goal)
            if waypoints:
                waypoints.append(goalposition)
            if type(vesselparams) is int:
                vesselparams_used = vesselparams
            elif type(vesselparams) is dict:
                try:
                    vesselparams_used = vesselparams[str(id_and_pp.planning_problem_id)]
                except KeyError:
                    raise KeyError("ID for Vessel not found in planning problem")
            else:
                raise ValueError("vesselparams must be an int or a dict")
            new_vessel = self.convert_scenario_pp_to_surface_vessels(id_and_pp.initial_state, waypoints, goalposition, dt,vesselparams_used,id_and_pp._planning_problem_id, controller_type)
            models.append(new_vessel)
        
        # Adding the obstacles
        dynamic_obstacles = []
        assert not (self.sim_fac is None), "Requires the SimulationFactory to be passed to IO"
        for dynobst in self.scenario.dynamic_obstacles:
            toaddeddynobst = dynobst
            if scenariodt != dt:
                toaddeddynobst = remap_dynamic_obstacles(scenariodt=scenariodt, systemdt=dt, dynobst = dynobst)
            dynamic_obstacles.append(toaddeddynobst)

        # Adding static obstacles to simulator factory
        obstacles = []
        self.sim_fac.obstacle = []
        for staticobst in scenario.static_obstacles:
            obstacles.append(staticobst)
        
        runnerlist = []

        return  models ,  dynamic_obstacles , obstacles , runnerlist  
        

    def check_scenario_for_missing_values(self):
        """
        Checks wether the imported scenario has missing values, which have to be filled.
        """
        if self.scenario.source is None:
            raise ValueError("Scenario import check: Your scenario source is missing.")
        if self.scenario.author is None:
            raise ValueError("Scenario import check: The author of your scenario is missing.")
        if self.scenario.affiliation is None:
            raise ValueError("Scenario import check: Your scenario affiliation is missing. ")
        if self.scenario.tags is None:
            tag_valid = False
            while not tag_valid:
                raise ValueError("Scenario import check: Your scenario is missing tags! ")

    def configure_simfac_from_config_dict(self, current_configuration_input: dict):
        """
        Checks if the passed configuration dictionary is valid. 
        Then, the simulation factory is configured accordingly  When called, it requires some console IO user input to complete
        missing parameters from the given configuration.

        :param current_configuration_input: The given configuration. If incomplete, this method will ask the user via
        console IO queries to give the missing configuration values.
        """
        
        # The configuration parameters might have to be adjusted (e.g. when generating the random scenario).
        # We do not want the inputted configuration dictionary to be affected by this 
        current_configuration = copy.deepcopy(current_configuration_input)
        self.current_configuration = current_configuration
        

        states_rate = 1
        
        ######## Get scenario selection (also generates the model arrays) #######
        use_imported_scenario = current_configuration["scenario_selection"]["import_scenario"]["use_imported_scenario"]
        scenario_filepath = current_configuration["scenario_selection"]["import_scenario"]["scenario_filepath"]
        handcrafted_scenario_id = current_configuration["scenario_selection"]["handcrafted_scenario_selection"]["handcrafted_scenario_id"]
        input_angle = current_configuration["scenario_selection"]["handcrafted_scenario_selection"]["input_angle"]
        
        obstacles = [] # Array holding static obstacles
        
        self.sim_fac.current_configuration = current_configuration

        if use_imported_scenario is None:
            raise ValueError("Check configuration yaml: use_imported_scenario is not set")
        if not use_imported_scenario:
            y_n = 'n'
        else:
            y_n = 'y'

        if y_n == 'y':
            # -------- A scenario will be imported from XML format ------------
            self.sim_fac.scenario_will_be_imported = True
            print("Importing scenario...")
            if scenario_filepath is None:
                raise ValueError("Check configuration: Scenario import file path is empty despite use_imported_scenario=True")
            elif type(scenario_filepath) == str and len(scenario_filepath) > 3:
                base_path = os.path.dirname(os.path.abspath(__name__))# assuming that a scenario file has an ".xml" extension
                path = base_path + "/" + scenario_filepath
            else: 
                raise ValueError("Check configuration: Scenario import file path is erroneous.")
            if current_configuration["scenario_selection"]["import_scenario"]["vessel_type_by_id"] is None:
                vesselparams = int(current_configuration["scenario_selection"]["import_scenario"]["vessel_type"])
            else:
                vesselparams = current_configuration["scenario_selection"]["import_scenario"]["vessel_type_by_id"]
            controller_type = current_configuration["scenario_selection"]["import_scenario"]["controller_type"]
            assert controller_type == "mpc" or current_configuration["general_simulator"][
                "using_collision_avoider"] == False, "The selected controller cannot be combined with the CollisionAvoider."

            models ,  dynObsts , obstacles , runnerlist = self.import_scenario(path, vesselparams, controller_type)  # self.scenario is filled
            assert not self.scenario is None, "The scenario object has not been assigned to the class attribute"
            self.sim_fac.problem_dict,_ = self.get_imported_setup()
            
        elif not y_n or y_n == 'n':
            # ------------ A scenario will not be imported from XML format ------------
            
            # A pseudo scenario object is created:
            self.scenario = Scenario(1.0, "DEU_MEC-1_20190129_T-42", None, None, None, None) 
            # We will now pass this scenario object to the various vessel factories to use its generate_id method
            if handcrafted_scenario_id is None or type(handcrafted_scenario_id) != int:
                raise ValueError("Check configuration: Value for handcrafted_scenario_id is erroneous.")
            else:
                selection = handcrafted_scenario_id

            if not 0 < selection < 13 and not selection in [1,2,3,4,5,6,7,8,9,10,11,12]:
                raise ValueError("The selected scenario id "+str(selection)+" is not valid.")

            if selection == 1:
                models ,  dynObsts ,  runnerlist , current_configuration = configurate_random_scenario(current_configuration, self.scenario)
            elif selection == 2:
                models ,  dynObsts ,  runnerlist , current_configuration = configurate_more_or_less_straight_line_spline(current_configuration, self.scenario)
            elif selection == 3:
                models ,  dynObsts ,  runnerlist , current_configuration = configurate_avoider_crossing(current_configuration, self.scenario)
            elif selection == 4:
                fval = 0.0
                if input_angle is None or type(input_angle) != float or not (0 < input_angle < 3):
                    raise ValueError("Check configuration: Invalid input angle "+str(fval))
                fval = input_angle
                models ,  dynObsts ,  runnerlist , current_configuration = configurate_avoider_headon_variational_test_mpc_guided(current_configuration, self.scenario, fval)
            elif selection == 5:
                models ,  dynObsts ,  runnerlist , current_configuration = configurate_avoider_overtaking(current_configuration, self.scenario)
            elif selection == 7:
                models ,  dynObsts ,  runnerlist , current_configuration = configurate_demo_4(current_configuration, self.scenario)
            elif selection == 8:
                models ,  dynObsts ,  runnerlist , current_configuration = configurate_avoider_headon_test_cargo_diagonal(current_configuration, self.scenario)
            elif selection == 9:
                models ,  dynObsts ,  runnerlist , current_configuration = configurate_big_s_shaped(current_configuration, self.scenario)
            elif selection == 10:
                models ,  dynObsts ,  runnerlist , current_configuration = configurate_avoider_crossing_with_dynamic_obs(current_configuration, self.scenario)
            elif selection == 11:
                 models ,  dynObsts , runnerlist , current_configuration = configurate_straight_line_with_PMM_PID_controlled(current_configuration, self.scenario)
            elif selection == 12:
                 models ,  dynObsts , runnerlist , current_configuration = configure_busy(current_configuration, self.scenario)
            else:
                raise ValueError("Unknown scenario selection.")

        ######## Validate additional parameters for simulator behaviour #######
        input_mode_handler(current_configuration)

        ######## Configure the simulation factory ############
        self.sim_fac.configure_simulation_factory(models,
                                                  dynObsts,
                                                  obstacles,
                                                  runnerlist,
                                                  states_rate,
                                                  current_configuration)


