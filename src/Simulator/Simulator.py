__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

from typing import List
from commonocean.scenario.obstacle import DynamicObstacle
import numpy as np
import time

from Simulator.EventListener import EventListener

class Simulator:
    """
    This class keeps track of all simulated objects, their listeners and their controllers. It advances the simulation
    time, calculating the next outputs of each model's controllers and calculating each model's states and outputs, and
    informing the listeners of these changes.
    """

    def __init__(self, models, dt: float):
        """
        Class Constructor
        :param models: A list of all children objects of Atomic class representing the physical objects to be simulated.
        :param dt: The time increment with which the simulation will advance each computation cycle; affects both
        integration of object dynamics and controller time increment
        """
        self.models = models # A list of SurfaceVessels assigned to the simulator.
        # The vessels are updated in the order of this list.

        self.dynamic_obstacles = None   # The control module of the simulation does not control these
        self.time = 0  # Total simulation time passed
        self.time_arr = np.array([0])  # Array of all time steps up to the total time passed
        self.dt = dt # Delta t
        self.n = 0  # Tracks current simulation cycle
        self.output_up_to_date = False  # Tracks whether the current output has been output by simulator
        self.listeners = []  # List of all simulator listeners; initially empty
        self.controllers = []  # List of all simulator controllers; initially empty

        self.total_control_time = 0 # Benchmarking: Controller
        self.total_model_time = 0 # Benchmarking: Models
        self.total_model_stepping = 0 # Benchmarking: Model stepping
        self.total_listener_time = 0 # Benchmarking: Listeners
        self.total_simulation_time = 0 # Benchmarking: Simluation in total
        self.postprocessingtime = 0  # Benchmarking post process
        self.update_waypointtime = 0   # Benchmarking update waypoints
        self.set_current_statetime = 0 # Benchmarking update state
        self.correct_statetime = 0 # Benchmarking correct state

        self.tuner = None # Reference to the Tuner. (Look into the "Tuner" to see the possible uses of this class)
        self.along_track_error = None # Tracked along track error
        self.cross_track_error = None # Tracked cross track error
        self.end_run_function = None
        self.record_step = 1
        self.save_state_counter = 0   # Internal helper variable
        self.displayer = None   # Reference to the Displayer instance
        self.using_external = False # If True, then the SurfaceVessels are controlled by an outside model.
        self.is_running = True # Is set to False as soon as the simulation terminates
        self.verbose = False
        self.debuggingstate = True
        self.maximum_runtime = None  # Maximum runtime
        self.sucessful_run = None # Indicates whether the simulation was terminated unnormally.

        # benchmarking time variables.
        self.controllertime = 0

    def set_dynamic_obstacles(self, dynamic_obstacles: List[DynamicObstacle]):
        """
        Sets the list of dynamic obstacles for this simulation

        :param dynamic_obstacles: List of dynamic obstacles
        """
        self.dynamic_obstacles = dynamic_obstacles

    def compute_next_state(self):
        """
        Performs one simulation step. 
        
        For every vessel 
            - a control signal is generated aimed at following the waypoints
            - the control signal is fed into the model of the vessel and a new state is generated
            - the new state updated
            
        Additionally, the event listeners are informed. They are responsible for displaying, collision avoidance and collision detection
        
        """
        start_time_m = time.time_ns()
        for model in self.models:
            if not model.journey_finished:
                pass
                # perform logic below
            else:
                continue

            # Getting the controller assigned to the model
            controller = model.get_controller()
            
            # Generating a new signal
            start_time = time.time_ns()
            signal = controller.control_input(model.next_waypoint, model.state)  # [acc_x, acc_y]
            self.total_control_time += (time.time_ns() - start_time)
            
            # Constraining and rescaling signal
            start_time = time.time_ns()
            signal = model.post_process_signal(signal)
            self.postprocessingtime += (time.time_ns() - start_time)

            # Stepping the model
            start_time = time.time_ns()
            new_state = model.get_new_state(signal)
            self.total_model_stepping += (time.time_ns() - start_time)
            
            # Before updating the model, we first check the state such that it conforms to vessel dynamic boundaries.
            start_time = time.time_ns()
            model.correct_state(new_state)
            self.correct_statetime += (time.time_ns() - start_time)

            # After the state has been corrected, we update the model's state to it
            start_time = time.time_ns()
            model.set_current_state(new_state)
            self.set_current_statetime += (time.time_ns() - start_time)

            # Update waypoints (if necessary)
            start_time = time.time_ns()
            model.update_waypoint()
            self.update_waypointtime += (time.time_ns() - start_time)

        if self.time >= self.save_state_counter:
            self.save_state_counter += self.record_step
        self.total_model_time += (time.time_ns() - start_time_m)
        
        # We now update all the EventListeners. One of them is the CollisionAvoider
        start_time = time.time_ns()
        for listener in self.listeners:
            listener.state_change(None) 
        self.total_listener_time += (time.time_ns() - start_time)

        self.time = round(self.time + self.dt, 2)  # Simulation time advanced
        self.n += 1  # Simulation cycle incremented
        self.time_arr = np.append(self.time_arr, self.time)  # New time added to time array

        # We check for one of the termination conditions: All vessels have reached their destination
        all_ships_finished = True
        for idx, model in enumerate(self.models):
            if model.journey_finished:
                if not model.is_removed:
                    for listener in self.listeners:
                        listener.remove_vessel(model._id)
                    model.is_removed = True
            else:
                all_ships_finished = False
                # vessel disappears as soon as it reaches final waypoint

        # closes simulation window as soon as all vessels reach final waypoints
        if all_ships_finished:
            if self.verbose:
                print("\033[92m" + "Commonocean_sim: All SurfaceVessels have finished their journey" + "\033[0m")
            self.is_running = False

    def run_end(self):
        """
        Executes postprocessing tasks. These can be allocated by the SimulationFactory.

        Postprocessing functions receive in their method signature a reference to the Simulator.
        """
        for function in self.end_run_function:
            try:
                function(self)
            except Exception as e:
                print("Failed to fun function "+str(function)+". Reason: "+str(e))

    def display_run(self):  # TODO: refactor to run_simulation()
        """
        Displays the scenario and runs it
        """
        end_time = None
        start_time = time.time_ns()
        self.sucessful_run = True
        if self.displayer:
            displayer = self.displayer
            if self.verbose:
                print("Using displayer instance: " + str(displayer))

        try:
            while (not self.displayer or self.displayer.is_displaying) and self.is_running and self.n < self.maximum_runtime:
                self.compute_next_state()
        except KeyboardInterrupt: 
            end_time = time.time_ns() 
            self.sucessful_run = False
            if self.displayer:
                self.displayer.close()
        finally:
            if self.displayer:
                self.displayer.close()
            if self.models[0].state.time_step >= self.maximum_runtime:
                print("Simulation cancelled due to exceeding maxmimum simulation time of "+ str(self.maximum_runtime))
                self.sucessful_run = False
            if not end_time:
                end_time = time.time_ns() 
            if self.verbose:            
                print("Executing the end run functions...")
            self.total_simulation_time = end_time - start_time
            print("Performing final evaluation functions...")
            self.run_end()
            # TODO if self.models[0].state.time_step >= self.maximum_runtime:
            #    raise ValueError("Simulation cancelled due to exceeding maxmimum simulation time of "+ str(self.maximum_runtime))

    def get_time(self) -> float:
        """
        Returns current simulation time
        :return: Current simulation time
        """
        return self.time

    def set_end_run_function(self, end_runner):
        """
        Adds the functions to be run at cancellation of the simulation
        :param end_runner:
        """
        self.end_run_function = end_runner

    def set_record_step(self, record_step):
        self.record_step = record_step * self.dt

    def add_event_listener(self, event_listener: EventListener):
        """
        Adds new event listener to simulator
        :param event_listener: An object informed of the outputs and states of each model each cycle
        """
        self.listeners.append(event_listener)

    def add_displayer_reference(self, displayer):
        """
        Adds a reference specificely to the Displayer listener as to facilitate
        :param displayer:
        :return:
        """
        self.displayer = displayer

    def add_model(self, model):
        """
        Adds new model to simulator

        :param model: An object representing some real world physical object with inputs, outputs and a relationship
        that maps between them.
        
        """
        self.models.append(model)

    def equals(self, sim):
        """
        Checks if sim has been created with the exact same initialisation configuration of SimulatorFactory
        To check if this is the case after the Simulation is running it is recommended to reset each Simulation and then
        test on equality

        :param sim:
        """
        if isinstance(sim, Simulator):
            if len(self.models) != len(sim.models):
                return False
            for idx, model in enumerate(self.models):
                if not model.equal(sim.models[idx]):
                    return False
            if len(self.dynamic_obstacles) != len(sim.dynamic_obstacles):
                return False

            for idx, controller in enumerate(self.controllers):
                if not controller.equals(sim.controllers[idx]):
                    return False

            if len(self.end_run_function) != len(sim.end_run_function):
                return False
            
            for idx, fcts in enumerate(self.end_run_function):
                if fcts.__name__ != sim.end_run_function[idx].__name__:
                    return False

            for idx, dynobst in enumerate(self.dynamic_obstacles):
                if str(dynobst) != str(sim.dynamic_obstacles[idx]):
                    return False
                
                dynobst.prediction.__eq__(sim.dynamic_obstacles[idx].prediction)

            if self.time != sim.time:
                return False
            if self.dt != sim.dt:
                return False
            if self.n != sim.n:
                return False

            if len(self.listeners) != len(sim.listeners):
                return False
            for idx, listener in enumerate(self.listeners):
                if not listener.equals(sim.listeners[idx]):
                    return False
            if len(self.controllers) != len(sim.controllers):
                return False
            for idx, controller in self.controllers:
                if str(controller) != str(sim.controllers[idx]):
                    return False
                if not controller.equals(sim.controllers[idx]):
                    return False

            if self.record_step != sim.record_step:
                return False
            if self.using_external != sim.using_external:
                return False
            if self.is_running != sim.is_running:
                return False
        else:
            return False
        return True
