__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

from typing import Dict, List
from Simulator.Simulator import Simulator
from Util.Utilities import issue_warning
from commonocean.common.solution import VesselModel
from commonocean.scenario.obstacle import StaticObstacle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import inspect
from Controller.ModelPredictiveController import ModelPredictiveController
from CollisionHandling.CollisionDetector import CollisionDetector
from CollisionHandling.CollisionAvoiderManager import CollisionAvoider
from Environment.SurfaceVessel import SurfaceVessel
from Util.Geometry import dist
from Util.graphing import savitzky_golay
import os
from commonocean.scenario.state import State
from rules.common.helper import load_yaml
import matplotlib.text as text
import matplotlib.lines as lines

class ZOrders:
    # Map
    LANELET_POLY = 9.0
    INCOMING_POLY = 9.1
    CROSSING_POLY = 9.2
    CENTER_BOUND = 10.0
    LIGHT_STATE_OTHER = 10.0
    LIGHT_STATE_GREEN = 10.05
    DIRECTION_ARROW = 10.1
    SUCCESSORS = 11.0
    STOP_LINE = 11.0
    RIGHT_BOUND = 12.0
    LEFT_BOUND = 12.0
    # Obstacles
    OBSTACLES = 20.0
    CAR_PATCH = 20.0
    # Labels
    LANELET_LABEL = 30.2
    STATE = 100.0
    LABELS = 1000.0
    # Values added to base value from drawing parameters
    INDICATOR_ADD = 0.2
    BRAKING_ADD = 0.2
    HORN_ADD = 0.1
    BLUELIGHT_ADD = 0.1


def build_line_markings(p1, p2, onepercentofwindowsize, ax):
    """
    Helper function for constructing time difference markings for the rainbow plot
    """

    # We construct the marker line by taking a line in direction of the vessel.
    markerline = np.array([p1[0], p1[1]]) -  np.array([p2[0], p2[1]])
    # Then we rotate the line to be perpendicular to the direction of the vessel.
    rotmat = np.array([[ 0 , 1], [-1,0] ])
    rotated_line = rotmat @ markerline

    # Then we scale the line to be visible in the plot. We opt for 1% of the windowsize
    rotated_line_normed = rotated_line / np.linalg.norm(rotated_line, 2)
    constructed_edgepoint_1 = p1  + rotated_line_normed * onepercentofwindowsize
    constructed_edgepoint_2 = p1  - rotated_line_normed * onepercentofwindowsize
    ax.add_line(lines.Line2D(xdata=[constructed_edgepoint_1[0],constructed_edgepoint_2[0]], ydata=[constructed_edgepoint_1[1],constructed_edgepoint_2[1]], color='red'))


def fix_array_lengths(value_array: List | np.ndarray, time_arr: List | np.ndarray):
    """
    Motify 2 arrays with un-equal length to have the same length by cutting the longer array down to the shorter one.
    This is to ensure that the arrays can be plotted against each other.

    :param value_array: First array
    :param time_arr: Second array
    """

    # The following lines exist because a clean exit from the simultation loop is not guaranteed
    if len(value_array) > len(time_arr):
        value_array = value_array[:len(time_arr)]
    elif len(value_array) < len(time_arr):
        time_arr = time_arr[:len(value_array)]
    return value_array


class Plotter:
    """
    Class for plotting information about the simulation.
    Selected methods of this class are run after the simulation terminates. The methods of this class plot some aspects of the simulation instance.

    Note also that this class is an EventListener. This means that the state_change method is called every timestep.
    """

    def __init__(self, simulator: Simulator, obstacles: List[StaticObstacle], width: float, dt: float):
        """
        Class constructor
        :param simulator: Simulator to be plotted
        :param obstacles: Static obstacles
        :param width: Scenario width
        :param dt: Time increment the Plotter as a listener gets called
        """
        self.width_m = width
        self.simulator = simulator
        self.models = simulator.models
        self.time_arr = simulator.time_arr
        self.dt = dt
        self.obstacles = obstacles
        self.dynamic_obstacles = []
        self.closest_dist_arr = [[self.width_m * 2] for _ in range(len(self.models))]
        self.closest_dists = []

        
        self.write_plot_graphs_to_file = False
        self.using_displayer = True
        self.first_state_changed = False
        self.storepath = None

    def remove_vessel(self, vessel_id):
        """
        A vessel is removed from the EventListener's attention.
        This is required by the interface of EventListener
        """
        pass

    def equals(self, plotter):
        if isinstance(plotter, Plotter):
            if self.width_m == plotter.width_m:
                return True
        return False
    
    def store_and_plot_graphs(self, title: str):
        """
        Helper method to store the plot and show it.

        :param title: Path name for saving the plot
        """
        title = title.replace(' ', '')
        if self.write_plot_graphs_to_file and self.storepath:
            plt.savefig(os.path.join(self.storepath,title))
        if self.using_displayer:
            plt.show()
        plt.clf()

    def state_change(self, time: float):
        """
        For tracking simulated states
        """
        pass

    @staticmethod
    def build_all_line_markings(tm_statemarkers, states, ax, onepercentofwindowsize):
        """
        Helper function constructing all time difference markings for all vessels
        """
        if tm_statemarkers == []:
            return
        tm_statemarkers_idx = 0
        for idx, st in enumerate(states):
            try:
                if idx > len(states)-5:
                    break
                if tm_statemarkers[tm_statemarkers_idx][0] == idx:
                    if tm_statemarkers[tm_statemarkers_idx][1] == False:
                        # paint a normal line
                        pos1 = st.position
                        pos2 = states[idx+1].position
                        build_line_markings(pos1,pos2,onepercentofwindowsize,ax)
                    else:
                        # paint a bold line
                        pos1 = states[idx-2].position
                        pos2 = states[idx-1].position
                        build_line_markings(pos1,pos2,onepercentofwindowsize,ax)
                        pos1 = states[idx-1].position
                        pos2 = states[idx].position
                        build_line_markings(pos1,pos2,onepercentofwindowsize,ax)
                        pos1 = states[idx].position    
                        pos2 = states[idx+1].position
                        build_line_markings(pos1,pos2,onepercentofwindowsize,ax)
                        pos1 = states[idx+1].position
                        pos2 = states[idx+2].position
                        build_line_markings(pos1,pos2,onepercentofwindowsize,ax)
                    tm_statemarkers_idx += 1
                    if tm_statemarkers_idx >= len(tm_statemarkers):
                        break
                    #if len(tm_statemarkers)-5 <= tm_statemarkers_idx:
                    #    break
            except Exception as e:
                print("Error in build_all_line_markings caused by: "+str(e))
                print("Error in build_all_line_markings: " +str(tm_statemarkers)+","+str(idx)+","+str(len(states))+","+str(len(tm_statemarkers)))
                break

    def plot_rainbow_spur_with_state_markers(self, statemarkers: Dict, title = "rainbowcurves.png"): # TODO: refactor to plot_rainbow_spur_with_annotations
        """
        Plots the states of all the SurfaceVessels referenced by the Plotter.
        Additionally, specific timesteps are furthermore marked. These specific timesteps are specified 
        through a given list.

        :param statemarkers: A dictionary of markings. The dictionary supports:
            - For key 'markedcrosses': The list List[List[int]] which is a list of list of state indices 
            specifying the timesteps to mark. The list lists all the statelists for all vessels, 
            beginning with the first statelist of the first vessel in the model list of the simulator.
            - For key 'timemarks' a list of tuples of the form (ts, bold) with ts of type int indicating the timestep 
            to mark and bold of type bool indicating whether this should be done in bold colors
            - For key 'desiredpath' a list of tupels of the form (p0, p1) indicates the expected path the vessel is supposed
             to take. Here p0 and p1 are np.ndarray coordinates specifying the start and end coordinate for each line segment.
        :param title: Path name for saving the plot
        """

        print("Plotting rainbow curves...")
        
        def generate_rbg(currentstate_no, totalnumberofstates):
            rbg = [0,0,255]
            boundaries = totalnumberofstates / 3
            if currentstate_no < boundaries:
                rbg[0] = int(255 * (currentstate_no / boundaries))
            elif currentstate_no >= boundaries and currentstate_no < boundaries*2:
                rbg = [255,0,255]
                rbg[2] = 255 - int(255 * ((currentstate_no-boundaries) / boundaries))
                rbg[1] = int(210 * ((currentstate_no-boundaries) / boundaries))
            else:
                rbg = [255,210,0]
                rbg[2] = int(230 * ( (currentstate_no- 2*boundaries) / boundaries))
            return rbg

        # Preprocessing information about the states
        sizes = []
        for model in self.models:
            sizes.append(len(model._state_list))
        for dynobst in self.dynamic_obstacles:
            sizes.append(len(dynobst.prediction.trajectory.state_list))

        fig = plt.figure()
        ax = fig.add_subplot(111)
        xes = []
        yes = []
        allstates = []
        allstatesmodel = []
        allstatesdynobst = []
        if np.array(self.models).shape[0] != 0:
            allstatesmodel = [model.get_state_list() for model in self.models]
        if self.dynamic_obstacles != []:
            allstatesdynobst = [dynobst.prediction.trajectory.state_list for dynobst in self.dynamic_obstacles]
            allstates = allstatesmodel[0] + allstatesdynobst[0]
            for alstam in allstatesmodel:
                allstates = allstates + alstam
                
            for alstam in allstatesdynobst:
                allstates = allstates + alstam
            
        else:
            for alstam in allstatesmodel:
                allstates = allstates + alstam
            
        maxtime = int(np.max([stt.time_step for stt in allstates]))

        allposition = [x.position for x in allstates if isinstance(x, State)]
        onepercentofwindowsize = 0.03 * np.max( [            
            np.max( [pos[0] for pos in allposition ]  )
            - np.min( [pos[0] for pos in allposition ]) ,

            np.max([pos[1] for pos in allposition ])
            - np.min([pos[1] for pos in allposition ])
        ]
        )

        ## Rendering models
        modeli = 0
        
        for model in self.models:
            
            states = model._state_list
            rbg = [0,0,255]
            
            for idx, state in enumerate(states):
                
                #rbg = generate_rbg(idx, len(states))
                rbg = generate_rbg(int(state.time_step),maxtime)

                if idx == len(states)-1:
                    break
                p1 = state.position
                p2 = states[idx+1].position
                used_rbg = (rbg[0]/255, rbg[1]/255, rbg[2]/255)
                xes.append(p1[0])
                xes.append(p2[0])
                yes.append(p1[1])
                yes.append(p2[1])
                ax.add_line(lines.Line2D(xdata=[p1[0],p2[0]], ydata=[p1[1],p2[1]], color=used_rbg))

            waypoint_size = 10

            for waypoint in model.waypoints:
                if not (model.reference_to_collisionstate is None):
                    if np.all(waypoint==  model.reference_to_collisionstate.infinite_waypoint) or np.all(waypoint ==  model.reference_to_collisionstate.infinite_waypoint):
                        continue
                
                ax.add_line(lines.Line2D(xdata=[waypoint[0]-waypoint_size, waypoint[0]+waypoint_size],
                                         ydata=[waypoint[1]+waypoint_size, waypoint[1]-waypoint_size],
                                         color=(0,0,0)))
                ax.add_line(lines.Line2D(xdata=[waypoint[0] - waypoint_size, waypoint[0] + waypoint_size],
                                         ydata=[waypoint[1] - waypoint_size, waypoint[1] + waypoint_size],
                                         color=(0, 0, 0)))
                xes.append(waypoint[0])
                yes.append(waypoint[1])
            modeli += 1
        
        ## Rendering collision state markings
        if "markedcrosses" in statemarkers.keys():
            mc_statemarkers = statemarkers["markedcrosses"]
            statemarkings_keys = mc_statemarkers.keys()
            for key in statemarkings_keys:
                for statemark in mc_statemarkers[key]:

                    positions = statemark[1]
                    
                    position = positions[0]
                    p0 = np.array(position) + np.array([-onepercentofwindowsize,-onepercentofwindowsize])*0.5
                    p0p = np.array(position) + np.array([onepercentofwindowsize,-onepercentofwindowsize])*0.5
                    p1 = np.array(position) + np.array([-onepercentofwindowsize,onepercentofwindowsize])*0.5
                    p1p = np.array(position) + np.array([onepercentofwindowsize,onepercentofwindowsize])*0.5

                    ax.add_line(lines.Line2D(xdata=[p0[0],p0p[0]], ydata=[p0[1],p0p[1]], color='red'))
                    ax.add_line(lines.Line2D(xdata=[p1[0],p1p[0]], ydata=[p1[1],p1p[1]], color='red'))
                    ax.add_line(lines.Line2D(xdata=[p0[0],p1[0]], ydata=[p0[1],p1[1]], color='red'))
                    ax.add_line(lines.Line2D(xdata=[p0p[0],p1p[0]], ydata=[p0p[1],p1p[1]], color='red'))
                    label = statemark[0]
                    labelpos = np.array(position) + np.array([onepercentofwindowsize,onepercentofwindowsize])
                    if len(label) > 8:
                        labelpos[1] += onepercentofwindowsize*0.5
                    textobj = text.Text(labelpos[0], labelpos[1], str(label), clip_on=True,
                                                            zorder=ZOrders.LABELS, horizontalalignment='left')
                    ax.add_artist(textobj)
                    
                    if len(positions) == 2:
                        position = positions[1]
                        p0 = np.array(position) + np.array([-onepercentofwindowsize,-onepercentofwindowsize])*0.5
                        p0p = np.array(position) + np.array([onepercentofwindowsize,-onepercentofwindowsize])*0.5
                        p1 = np.array(position) + np.array([-onepercentofwindowsize,onepercentofwindowsize])*0.5
                        p1p = np.array(position) + np.array([onepercentofwindowsize,onepercentofwindowsize])*0.5
                        ax.add_line(lines.Line2D(xdata=[p0[0],p0p[0]], ydata=[p0[1],p0p[1]], color='red'))
                        ax.add_line(lines.Line2D(xdata=[p1[0],p1p[0]], ydata=[p1[1],p1p[1]], color='red'))
                        ax.add_line(lines.Line2D(xdata=[p0[0],p1[0]], ydata=[p0[1],p1[1]], color='red'))
                        ax.add_line(lines.Line2D(xdata=[p0p[0],p1p[0]], ydata=[p0p[1],p1p[1]], color='red'))
                    
                        label = statemark[0]
                        labelpos = np.array(position) + np.array([onepercentofwindowsize,onepercentofwindowsize])
                        textobj = text.Text(labelpos[0], labelpos[1], str(label), clip_on=True,
                                                            zorder=ZOrders.LABELS, horizontalalignment='left')
                        ax.add_artist(textobj)        
        if "timemarks" in statemarkers.keys():
            tm_statemarkers = statemarkers["timemarks"]
            for vessel in self.simulator.models:
                states = vessel._state_list
                self.build_all_line_markings(tm_statemarkers,states,ax,onepercentofwindowsize)
            for dynobst in self.dynamic_obstacles:
                states = dynobst.prediction.trajectory.state_list
                self.build_all_line_markings(tm_statemarkers,states,ax,onepercentofwindowsize)
        if "predicateintervals" in statemarkers.keys():  # TODO: finish this plotting feature
            interval_markings = statemarkers["predicateintervals"]
            dynobst_ids = interval_markings.keys()
            for dynobst in self.dynamic_obstacles:
                intervals_of_dynobst = interval_markings[str(dynobst.id)]
                states = dynobst.prediction.trajectory.state_list

                for itv in intervals_of_dynobst:
                    start_time_idx = itv[0]
                    end_time_idx = itv[1]
                    predicate = itv[2]
                    if predicate == "collisionpossibletrue":
                        colorcode = (0.9,0.2,0.2)
                        alpha = 0.5
                        linewidth = 15
                    elif predicate == "maneuvertrue":
                        colorcode = (0.2,0.8,0.3)
                        alpha = 0.5
                        linewidth = 10
                    elif predicate == "crossingtrue":
                        colorcode = (0.2,0.1,0.9)
                        alpha = 0.7
                        linewidth = 5
                    else:
                        raise ValueError("The passed predicate for the plotting parameter is invalid.")

                    for idx in range(start_time_idx,end_time_idx,1):
                        
                        p0 = states[idx].position
                        p1 = states[idx+1].position
                        ax.add_line(lines.Line2D(xdata=[p0[0], p1[0]], 
                                                 ydata = [p0[1],p1[1]], 
                                                 color=colorcode, 
                                                 alpha=alpha,
                                                 linewidth=linewidth ))
        
        if "desiredpath" in statemarkers.keys():
            waypoint_lines = statemarkers["desiredpath"]
            for line in waypoint_lines:
                p0 = line[0]
                p1 = line[1]
                ax.add_line(lines.Line2D(xdata=[p0[0],p1[0]], ydata=[p0[1],p1[1]], color='gray', alpha=0.5))

        ## Rendering dynamic obstacles
        for dynobst in self.dynamic_obstacles:
            
            states = dynobst.prediction.trajectory.state_list
            rbg = [0,0,255]
            current_mark_idx = 0
            
            for idx, state in enumerate(states):
                if state.time_step <= maxtime:

                    rbg = generate_rbg(int(state.time_step), maxtime) 

                    if idx == len(states)-1:
                        break
                    p1 = state.position
                    p2 = states[idx+1].position
                    used_rbg = (rbg[0]/255, rbg[1]/255, rbg[2]/255)
                    xes.append(p1[0])
                    xes.append(p2[0])
                    yes.append(p1[1])
                    yes.append(p2[1])
                    ax.add_line(lines.Line2D(xdata=[p1[0],p2[0]], ydata=[p1[1],p2[1]], color=used_rbg))        


        xintervalm = - min(xes)-100 +  max(xes)+100
        yintervalm = - min(yes)-100 + max(yes)+100
        desired_y_balance = 0
        desired_x_balance = 0
        if xintervalm > yintervalm:
            overcut = xintervalm - yintervalm
            desired_y_balance = overcut
        elif xintervalm < yintervalm:
            overcut = - xintervalm + yintervalm
            desired_x_balance = overcut

        ax.set_xlim(min(xes)-20- (desired_x_balance/2), max(xes)+20 + (desired_x_balance/2))
        ax.set_ylim(min(yes)-20- (desired_y_balance/2),max(yes)+20 + (desired_y_balance/2))

        maxx = np.max([xes for pos in allposition] )
        minx = np.min([xes for pos in allposition] )

        plt.title("Vessel trajectories")
        plt.xlabel('X in meters')
        plt.ylabel('Y in meters')

        # Render rainbow legend  # TODO: finish this feature
        #for i in range(1,101,1):
        #    rbg = generate_rbg(i,100)
        #    used_rbg = (rbg[0]/255, rbg[1]/255, rbg[2]/255)
        #    xpos_base = (maxx+minx) / 2
        #    xpos_end = (maxx+minx) / 2 + (maxx-minx)/3

        #    x_a = (((xpos_end - xpos_base) / 100) * i) + xpos_base
        #    x_b = (((xpos_end - xpos_base) / 100) * (i+1)) + xpos_base
        #    y_ab = max(yes)+20 + desired_y_balance - 20  #maxy - (maxy-miny)*0.0001

        #    ax.add_line(lines.Line2D(xdata=[x_a, x_b],
        #                                 ydata=[y_ab,y_ab],
        #                                 color=used_rbg))


        self.store_and_plot_graphs(title)


    def plot_rainbow_spur(self, *kwargs):
        """
        Plots the states of all the SurfaceVessels referenced by the Plotter.
        The plot uses a rainbow gradient to display the time dimension.
        """
        self.plot_rainbow_spur_with_state_markers(statemarkers={}, title="rainbow_curve.png")
        
    def plot_rainbow_spur_with_colavoid_states(self, sim):
        """
        Plots the states of all the SurfaceVessels referenced by the Plotter.
        The plot uses a rainbow gradient to display the time dimension.
        Important steps in an existing avoidance maneuver are marked
        """
        avoider = None
        for listener in sim.listeners:
            if isinstance(listener, CollisionAvoider):
                avoider = listener

        colstates = avoider.collisionavoider.values()
        
        if avoider is None:
            issue_warning(" Skipping colstate_rainbowcurve.png as no avoider is used. Can not plot a rainbow plot with unknown collision avoidance states")
            return
        
        timemarkers = avoider.timemarkers
        for colstate in colstates:
            ego = colstate
            model = ego.ego
            if ego.sim_controlled:
                # model is SurfaceVessel
                if ego in timemarkers.keys():
                    timemarkers[ego].append((""+str(model)+"" , [model._state_list[0].position]))
                else:
                    timemarkers[ego] = []
                    timemarkers[ego].append((""+str(model)+"" , [model._state_list[0].position]))
            else:
                # model is DynamicObstacle
                if ego in timemarkers.keys():
                    timemarkers[ego].append((""+str(model)+"" , [model.initial_state.position]))
                else:
                    timemarkers[ego] = []
                    timemarkers[ego].append((""+str(model)+"" , [model.initial_state.position]))


        self.plot_rainbow_spur_with_state_markers({"markedcrosses":timemarkers}, "colstate_rainbowcurve.png")
    

    def plot_rainbow_spur_with_waypoint_path_connections(self, sim):
        
        lines = []
        models = sim.models
        for model in models:
            for wpidx in range(np.array(model.waypoints).shape[0]-1):
                if not (model.reference_to_collisionstate is None):
                    if np.all(model.waypoints[wpidx] ==  model.reference_to_collisionstate.infinite_waypoint) or np.all(model.waypoints[wpidx+1] ==  model.reference_to_collisionstate.infinite_waypoint):
                        continue
                    
                p0 = model.waypoints[wpidx]
                p1 = model.waypoints[wpidx+1]
                lines.append((p0,p1))

        self.plot_rainbow_spur_with_state_markers({'desiredpath': lines}, "desiredpaths_rainbowcurve.png")


    def plot_rainbow_spur_with_timelines(self, sim):
        """
        Plots the states of all the SurfaceVessels referenced by the Plotter.
        The plot uses a rainbow gradient to display the time dimension.
        In an interval of 50 timesteps markings will be visible.
        """
        numberofstates = np.max([np.array(model._state_list).shape[0] for model in sim.models])
        timemarkers = [ ( (i,True) if (i % 200 == 0) else (i,False) ) for i in range(0,numberofstates,50)]
        timemarkers = timemarkers[1:]
        self.plot_rainbow_spur_with_state_markers({"timemarks":timemarkers}, "timings_rainbowcurve.png")


    def show_graphs_with_smoothening(self, 
                                     time_array: List | np.ndarray, 
                                     target: List| np.ndarray, 
                                     y_label: str, 
                                     title: str):
        """
        Draws a graph the passed graph being returned smoothened.

        :param time_array: An array constituting elements of the x-axis
        :param target: The graph to be smoothened
        :param y_label: The label the y-axis should carry
        :param title: The title for the plotted graph
        """
        target = np.array(target)
        dual_mode = False

        def smoothed_target(_target, smoothening_factor):
            if smoothening_factor == 0:
                return _target
            if dual_mode:
                print(_target.shape)
                smoothed_graph1 = savitzky_golay(_target[:,0], 191, smoothening_factor)
                smoothed_graph2 = savitzky_golay(_target[:,1], 191, smoothening_factor)
                return smoothed_graph1,smoothed_graph2
            else:
                smoothed_graph = savitzky_golay(_target, 191, smoothening_factor)
            return smoothed_graph

        # Define initial parameters
        init_f = 0

        # Create the figure and the line that we will manipulate
        fig, ax = plt.subplots()
        plt.title(f"{title} with Savitzky-Golay filter applied")
        if len(target.shape) > 1 and target.shape[1] == 2:
            dual_mode = True
            line1, line2 = plt.plot(time_array[:len(target)], smoothed_target(target, init_f))
        else:
            line , = plt.plot(time_array[:len(target)], smoothed_target(target, init_f))
        ax.set_xlabel('Time [s]')
        ax.set_ylabel(f"{y_label}")
        plt.title(f"{title}")

        # adjust the main plot to make room for the sliders
        plt.subplots_adjust(left=0.25, bottom=0.25)

        # Make a horizontal slider to control the frequency.
        axfreq = plt.axes([0.25, 0.1, 0.65, 0.03])
        freq_slider = Slider(
            ax=axfreq,
            label='Order of Polynomial:',
            valmin=0,
            valmax=4,
            valinit=init_f,
            valstep=1
        )
        # The function to be called anytime a slider's value changes
        def update(val):
            if dual_mode:
                result1, result2 = smoothed_target(target, freq_slider.val)
                line1.set_ydata(result1)
                line2.set_ydata(result2)
            else:
                line.set_ydata(smoothed_target(target, freq_slider.val))
            fig.canvas.draw_idle()

        # register the update function with each slider
        freq_slider.on_changed(update)

        # Create a `matplotlib.widgets.Button` to reset the sliders to initial values.
        resetax = plt.axes([0.8, 0.025, 0.1, 0.04])
        button = Button(resetax, 'Reset', hovercolor='0.975')

        def reset(event):
            freq_slider.reset()

        button.on_clicked(reset)
        self.store_and_plot_graphs("smoothed_"+title+".png")

    def plot_cross_error_control_waypointpath(self, *kwargs):
        """
        Method to plot control output signals and the cross track error in reference to the waypoint path. 

        """
        time_arr = self.simulator.time_arr

        plt.title("Cross-track error respective to waypoint paths")
        plt.xlabel('Time (s)')
        plt.ylabel('Cross-track error (m)')
        for model in self.simulator.models:

            cross_track_error = np.array(model.get_controller().cross_track_error)

            cross_track_error = fix_array_lengths(cross_track_error, time_arr)

            label_v = repr(model).split("_")[-1]
            plt.plot(time_arr[:len(cross_track_error)], cross_track_error, label = "Vessel "+ str(label_v))

        plt.legend()
        self.store_and_plot_graphs(f"Cross_track_error_waypointpath.png")


    def plot_control_signal(self, *kwargs):
        """
        Method to plot control output signals and the cross track error in reference to the waypoint path. 

        """
        time_arr = self.simulator.time_arr

        for model in self.simulator.models:
            if model.vessel_dynamics.vessel_model == VesselModel.PM:
                
                signal_tracker = np.array(model.get_controller().signal_tracker)
                plt.xlabel('Time (s)')
                plt.ylabel('Control signal')
                label_v = repr(model).split("_")[-1]
                plt.title("Signal over time for vessel "+ label_v)
                plt.plot(time_arr[:len(signal_tracker)], signal_tracker[:,0], label='Acceleration in X (m/s^2)')
                plt.plot(time_arr[:len(signal_tracker)], signal_tracker[:,1], label='Acceleration in Y (m/s^2)')
                plt.legend()
            else:
                # YP
                signal_tracker = np.array(model.get_controller().signal_tracker)

                plt.xlabel('Time (s)')
                plt.ylabel('Control signal')
                label_v = repr(model).split("_")[-1]
                plt.title("Signal over time for vessel "+ label_v)
                plt.plot(time_arr[:len(signal_tracker)], signal_tracker[:,0], label='Acceleration (m/s^2)')
                plt.plot(time_arr[:len(signal_tracker)], signal_tracker[:,1], label='Yaw (rad/s)')
                plt.legend()
        
            self.store_and_plot_graphs(f"{model.vessel_name}_signalovtim.png")
            
            
    def plot_mpc_divergence(self, *kwargs):
        """
        Tracks the convergence of the control signals produced by the MPC. 
        """
        
        for model in self.simulator.models:
            if isinstance(model.get_controller(), ModelPredictiveController):
                plt.xlabel('Timestep')
                plt.ylabel('Minkowski difference among timestep i and timestep i-1')

                plt.title("Difference of the MPC control output for any two consecutive timesteps")
                divergences = model.get_controller().mpc_divergence
                plt.plot(divergences, label=f"Velocity of {repr(model)}")
                plt.legend()
                self.store_and_plot_graphs(str(repr(model)) + "_mpc_divergences.png")

    def plot_mpc_loss_over_time(self, *kwargs):
        """
        Plots the MPC loss for each model for each timestep the MPC was solved.
        Additionally, we print the cumulative loss of each model over its total simulation.
        """

        for model in self.simulator.models:
            if isinstance(model.get_controller(), ModelPredictiveController):    
                lossvalues = model.get_controller().debugging_detailedlosses
                cummulativeloss = np.sum(np.array(lossvalues))
                print("*** For model " +str(repr(model)) + ": Cumulative Loss of MPC: " + str(cummulativeloss))

        plt.xlabel('Timestep')
        plt.ylabel('Loss')

        plt.title("Loss of the MPC Optimisation Objective for every timestep where MPC was solved")
        
        for model in self.simulator.models:
            if isinstance(model.get_controller(), ModelPredictiveController):    
                lossvalues = model.get_controller().debugging_detailedlosses
                plt.plot(lossvalues, label=f"Loss of {repr(model)}")
            else:
                plt.clf()
                return  # If just one vessel is not controlled by MPC, we do not plot this figure

        plt.legend()
        self.store_and_plot_graphs(f"mpc_losses.png")
        

    def plot_velocities(self,  *kwargs):
        """
        Tracks the velocities of the vessels over time
        """
        plt.xlabel('Time (s)')
        plt.ylabel('Velocity (m/s)')
        top_velocities = []

        plt.title("Velocities of controlled vessels")
        for model in self.simulator.models:
            top_velocity = 0
            vel_list = []
            along_vel_list = []
            used_time = []
            list_i = model.get_state_list()
            for i, state in enumerate(list_i):

                vel = state.velocity
                #else: 
                
                if vel > top_velocity:
                    top_velocity = vel
                vel_list.append(vel)
                along_vel_list.append(state.velocity)
                used_time.append(state.time_step)
                
            top_velocities.append(top_velocity)
            label_v = repr(model).split("_")[-1]

            plt.plot(used_time, vel_list, label=f"Vessel {label_v}")
        plt.legend()
        self.store_and_plot_graphs(f"velocitiesofmodels.png")

    def plot_acc_control_signal_forall_vessels(self, *kwargs):
        """
        Method to plot the acceleratrion control output signal of the Yaw model. 

        """
        time_arr = self.simulator.time_arr

        for model in self.simulator.models:
            if model.vessel_dynamics.vessel_model == VesselModel.YP:
                signal_tracker = np.array(model.get_controller().signal_tracker)

                plt.xlabel('Time (s)')
                plt.ylabel('Acceleration (m/s^2)')
                plt.title("Acceleration signals")
                label_v = "Vessel " + repr(model).split("_")[-1]
                plt.plot(time_arr[:len(signal_tracker)], signal_tracker[:,0], label=label_v)
                #plt.plot(time_arr[:len(signal_tracker)], signal_tracker[:,1], label='Yaw rate [RAD]')

        plt.legend()
        self.store_and_plot_graphs(f"acceleration_for_models.png")
            
    def plot_yaw_control_signal_forall_vessels(self, *kwargs):
        """
        Method to plot the yaw control output signal of the Yaw model. 

        """
        time_arr = self.simulator.time_arr

        for model in self.simulator.models:
            if model.vessel_dynamics.vessel_model == VesselModel.YP:
                signal_tracker = np.array(model.get_controller().signal_tracker)

                plt.xlabel('Time (s)')
                plt.ylabel('Yaw (rad/s)')
                plt.title("Yaw signals")
                #plt.plot(time_arr[:len(signal_tracker)], signal_tracker[:,0], label='Acceleration (m/s^2)')
                label_v = "Vessel " + repr(model).split("_")[-1]
                plt.plot(time_arr[:len(signal_tracker)], signal_tracker[:,1], label=label_v)

        plt.legend()
        self.store_and_plot_graphs(f"yaw_for_models.png")


    def list_times(self, *kwargs):
        """
        Prints how long vessels are undertaking the vessels
        """
        models = self.simulator.models
        for model in models:
            end_time = model.get_state_list()[-1].time_step
            print(f"{repr(model)} travelled for {end_time*self.dt} simulated seconds.")

 
    def output_time_stats(self, *kwargs):
        """
        Display time in seconds taken for various components of simulators to be processed
        """
        sim = self.simulator
        total_display_time = 0
        total_colav_time = 0
        total_coldet_time = 0
        for listener in sim.listeners:
            if sim.displayer is not None:
                from Simulator.Displayer import Displayer
                if isinstance(listener, Displayer):
                    from Simulator.Displayer import Displayer
                    total_display_time = listener.total_display_time
            elif isinstance(listener, CollisionAvoider):
                total_colav_time = listener.total_colav_time
            elif isinstance(listener, CollisionDetector):
                total_coldet_time = listener.total_coldet_time
        
        print("---- Calculation times ----")
        print("Total simulation ran for " +str(sim.total_simulation_time / (10**9))[:7] + " s")
        print("\t \t Controller:\t\t" + str(sim.total_control_time / (10**9))[:7] + "s \t\t " + str((sim.total_control_time / (10**9)) /  sim.n)+ "s/step")
        print("\t \t Avoider:  \t\t" + str(total_colav_time / (10**9))[:7] + "s \t\t " + str( (total_colav_time / (10**9)) / sim.n) + "s/step")
        print("\t \t ColDet:  \t\t" + str(total_coldet_time / (10**9))[:7] + "s \t\t " + str( (total_coldet_time / (10**9)) / sim.n) + "s/step")
        print("\t \t Displayer:  \t\t" + str(total_display_time / (10**9))[:7] + "s \t\t " + str( total_display_time / sim.n) + "s/step")
        print("\t \t Additional model steppings:")
        print("\t \t\t\t Postprocess control signal:\t" + str(sim.postprocessingtime / (10**9))[:7] + "s \t\t " + str( (sim.postprocessingtime / (10**9)) / sim.n) + "s/step")
        print("\t \t\t\t Updating target waypoint:\t" + str(sim.update_waypointtime / (10**9))[:7] + "s \t\t " + str( (sim.update_waypointtime / (10**9)) / sim.n) + "s/step")
        print("\t \t\t\t Set current state:\t" + str(sim.set_current_statetime / (10**9))[:7] + "s \t\t " + str( (sim.set_current_statetime / (10**9)) / sim.n) + "s/step")
        print("\t \t\t\t Correct current state:\t" + str(sim.correct_statetime / (10**9))[:7] + "s \t\t " + str( (sim.correct_statetime / (10**9)) / sim.n) + "s/step")
        print(" ------------ ")
        print("Average time per simulation step: " + str( ( sim.total_simulation_time / (10**9)) / sim.n)[:7])
        

