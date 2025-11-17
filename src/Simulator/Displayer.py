__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"

from Controller.ModelPredictiveController import ModelPredictiveController
import pyglet
from pyglet.gl import *
from pyglet.window import key
from Environment.SurfaceVessel import SurfaceVessel
from commonocean.scenario.obstacle import StaticObstacle
from typing import List
import numpy as np
import time as systime

# Color constants
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
PURPLE = (255, 0, 255)
GREEN = (0, 255, 0)
YELLOW = (255, 255, 0)
BROWN = (165, 42, 42)
ORANGE = (255, 153, 0)
DARK_GREEN = (25, 150, 0)
DARK_BLUE = (9, 0, 89)
WP_REACHED =(96,96,127)
WP_NEXT = (0,0,255)
DESIRED_POS =(149,30,149)
PREDICTED_POS =(225,108,192)
SHIP_FRONT = (95, 75, 68)
SHIP_BODY = (95, 75, 68)
GRAY_1 = (92, 92, 92)
GRAY_2 = (125, 125,125)
GRAY_3 = (151, 151, 151)
GRAY_4 = (102, 102, 131)
GRAY_5 = (133, 133, 156)
GRAY_6 = (157, 157, 176)
#line_colors = (PURPLE, GREEN, YELLOW, BROWN, DARK_GREEN, DARK_BLUE)
line_colors = (GRAY_1, GRAY_4, GRAY_2, GRAY_5, GRAY_3, GRAY_6)
# RED for obstacles
R2D = 180 / np.pi  # Radians to degrees
HEADING_C = 270 * np.pi / 180  # heading constant to convert heading to proper direction


class Displayer(pyglet.window.Window):
    """
    This is the renderer for the simulation.
    The state_changed method gets called every simulation cycle and updated the graphical display of the simulation
    object.
    """

    def __init__(self, models: List[SurfaceVessel], obstacles = [], dynamic_obstacles = [], width_m = 1, height_m=1):
        """
        Class constructor
        :param models: Environment objects representing real world objects (vessels)
        :param obstacles: Array of static obstacles
        :param width_m: Width of scenario in meters
        :param height_m: Height of scenario in meters
        """
        self.WIDTH_px = 1200
        self.HEIGHT_px = 800
        self.is_displaying = True
        self.total_display_time = 0     # track duration
        self.models = models
        self.obstacles = obstacles
        self.dynamic_obstacles = dynamic_obstacles
        self.time = 0
        self.sim = None

        # Generates the window with those Settings:
        super().__init__(self.WIDTH_px, self.HEIGHT_px, "Simulator", resizable=True)
        self.camera = Camera(size=(self.WIDTH_px, self.HEIGHT_px))
        # Background color
        glClearColor(161 / 255, 215 / 255, 232 / 255, 1)
        # desired legend height:
        self.dh = self.HEIGHT_px - (self.HEIGHT_px / 20)
        # zoom factor, the canvas is only scaled proportionally on X-axis and Y-axis:
        self.zoom = 1
        # Ratios and units:
        self.WIDTH_m = width_m
        self.HEIGHT_m = height_m
        self.m2px_width_ratio = self.WIDTH_px / self.WIDTH_m  # meter to pixel ratio for width
        self.m2px_height_ratio = self.HEIGHT_px / self.HEIGHT_m  # meter to pixel ratio for height
        self.ratios = (self.m2px_width_ratio, self.m2px_height_ratio)
        self.ratio_array = np.array([self.m2px_width_ratio, self.m2px_height_ratio])
        self.l_size_zoom = 0  # legend size with zoom applied

        # Initialize batches (batches are for efficient group-rendering in pyglet):
        self.legend_batch = pyglet.graphics.Batch()  # elements that will are not transformed and part of the legend
        self.main_batch = pyglet.graphics.Batch()   # all the other elements

        # rendering hierarchy
        self.vessel_group = pyglet.graphics.OrderedGroup(1)
        self.waypoint_group = pyglet.graphics.OrderedGroup(0)
        self.obst_group = pyglet.graphics.OrderedGroup(2)

        # Lists that hold the rendered objects:
        self.model_images = []
        self.dynobstimages = []
        self.collision_dict = dict()

        # for proper rendering of Labels:
        self.time_label = None
        self.legend_label = None
        self.init_vessels()
        self.mark_mpc_states = False

    def equals(self, listener):
        if isinstance(listener, Displayer):
            return True

    def state_change(self, time: float):
        """
        This method informs the Displayer about changes from Simulator.py inside the main-loop
        :param time: time passed down from Simulator.py
        """
        
        start_time = systime.time()
        event = self.dispatch_events()
        self.time = time
        self.render()
        endtime = systime.time()
        self.total_display_time += (endtime - start_time)



    def on_draw(self):
        pass

    def render(self):
        """
        Main method that is triggered by state_change, it calls all the necessary components of Displayer.
        """

        self.clear()  # clears the "old" screen
        self.render_elements()  # renders the main elements
        self.enable()  # enables a clean OpenGL context (resets all transformations)
        self.render_legend()  # render the legend in clean context
        self.disable()  # disables the context and switches back to the old one
        self.flip()  # flips the buffer

    def on_close(self):
        """
        Event-listener for closing the Simulation window
        """
        self.is_displaying = False
        self.close()

    def enable(self):
        """
        Enables clean transformation context, necessary for elements that should not be affected by zoom and pan.
        """
        glPushMatrix()
        glLoadIdentity()

    def disable(self):
        """
        Disables clean transformation context, necessary for elements that should not be affected by zoom and pan.
        """
        glPopMatrix()

    def on_key_press(self, symbol, modifiers):
        """
        Event-listener for zooming functionality
        :param symbol: pyglet symbol
        :param modifiers: pyglet modifiers
        """
        if symbol == key.UP:
            if self.zoom >= 32:
                print("Maximal Zoom Limit reached!")
            else:
                self.zoom += self.zoom
                self.camera.zoom_in()
        elif symbol == key.DOWN:
            if self.zoom <= 1:
                print("Minimal Zoom Limit reached!")
            else:
                self.zoom -= self.zoom/2
                self.camera.zoom_out()
        elif symbol == key.F:

            if self.camera.focused_on_index == -1 or self.camera.focused_on_index >= len(self.dynamic_obstacles) + len(self.models):
                self.camera.focused_on_index = 0
            
            i = self.camera.focused_on_index

            if i >= len(self.models):
                # using dynamic obstacles
                currentstate = None
                try:
                    currentstate = self.dynamic_obstacles[i-len(self.models)].state_at_time(int(self.time))
                except Exception as e:
                    print("The targeted DynamicObstacle does currently not have a state")
                
                if currentstate:
                    coords = currentstate.position
                    coords = self.convert_real_to_px_pos(coords)
                    xcoord = coords[0]
                    ycoord = coords[1]
                    self.camera.pan(self.camera.offset[0] + xcoord , self.camera.offset[1] + ycoord )
            else:
                # using SurfaceVessels
                coords = self.convert_real_to_px_pos(self.models[i].position)
                xcoord = coords[0]
                ycoord = coords[1]
                self.camera.pan(self.camera.offset[0] + xcoord , self.camera.offset[1] + ycoord )
            
            self.camera.focused_on_index = (i + 1) % np.max([1,(len(self.models) + len(self.dynamic_obstacles))])

    def on_mouse_press(self, x, y, button, modifiers):
        """
        Event-listener for the pan functionality
        :param x: screen coordinate x
        :param y: screen coordinate y
        :param button: detects which mouse button was pressed
        :param modifiers: pyglet modifiers
        """
        if button == 1:
            self.camera.pan(x, y)

    def vessel_collision(self, target_vessel: SurfaceVessel):
        """
        Event-listener for collision detection. This vessel can be used to inform the Displayer
        which vessel had a collision.

        :param target_vessel: a SurfaceVessel
        """
        if isinstance(target_vessel, SurfaceVessel):
            for vessel in self.model_images:
                if target_vessel is vessel.vessel:
                    vessel.set_collision_timer()
        else:
            # In a collision with a DynamicObstacle, we do not mark the DynamicObstacle
            pass

    def vessel_signal(self, target_vessel: SurfaceVessel):
        """
        Signals a vessel
        :param target_vessel: a SurfaceVessel
        """
        if isinstance(target_vessel, SurfaceVessel):
            for vessel in self.model_images:
                if target_vessel is vessel.vessel:
                    vessel.signal_on()
        else:
            raise ValueError("vessel should be of type SurfaceVessel")
            
    def init_vessels(self):
        """
        Centers and maps waypoint and vessel images to the right size
        """
        for model in self.models:
            boat = Vessel(model, self.vessel_group, self.ratios)
            self.model_images.append(boat)
        
        for dynobst in self.dynamic_obstacles:
            dynostboat = DynamicObstDraw(dynobst, self.obst_group, self.ratios)
            self.dynobstimages.append(dynostboat)

    def remove_vessel(self, boat_id):
        """
        Removes vessel image from the simulation
        """
        i = 0
        for model in self.models:
            if model.id == boat_id:
                self.models = np.delete(self.models, i)
                break
            i = i + 1

        self.model_images = np.concatenate((self.model_images[:i],self.model_images[i+1:]))

    def render_legend(self):
        """
        Prints out a Legend on the canvas. Including a line to indicate the tenth of the scenario width in scale of to
        pixels and the time steps of the simulation
        """

        self.legend_batch = pyglet.graphics.Batch()

        # Printing a line that indicates size on the canvas
        legend_content = []
        l_size = (self.WIDTH_m / 10)  # tenth of width of the actual scenario in meters
        self.l_size_zoom = (self.WIDTH_m / 10) / self.zoom
        line_color = BLACK
        unit = self.m2px_width_ratio * l_size  # tenth of width of the screen
        self.legend_label = pyglet.text.Label('{}  m in px:'.format(self.l_size_zoom),
                                              font_name='Helvetica',
                                              color=(0, 0, 0, 255),
                                              font_size=10,
                                              x=10, y=self.dh,
                                              anchor_x='left', anchor_y='center', batch=self.legend_batch)

        l_mid = pyglet.shapes.Line(10, self.dh - 10, 10 + unit, self.dh - 10,
                                   batch=self.legend_batch, color=line_color)
        l_left = pyglet.shapes.Line(10, self.dh - 15, 10, self.dh - 6,
                                    batch=self.legend_batch, color=line_color)
        l_right = pyglet.shapes.Line(10 + unit, self.dh - 15, 10 + unit,
                                     self.dh - 6, batch=self.legend_batch, color=line_color)
        legend_content.extend([l_mid, l_left, l_right])

        # Display the time
        timestring = str(self.sim.n * self.sim.dt)
        self.time_label = pyglet.text.Label('Elapsed Time: {} '.format(timestring),
                                            font_name='Helvetica',
                                            color=(0, 0, 0, 255),
                                            font_size=10,
                                            x=200, y=self.dh,
                                            anchor_x='left', anchor_y='center', batch=self.legend_batch)  # hm
        self.legend_batch.draw()

    def render_elements(self):
        """
        Renders all elements excluding the legend.
        """
        # necessary for the pyglet objects to stay in context
        refs = []
        # batch for more efficient rendering
        self.main_batch = pyglet.graphics.Batch()
        centerpoint = CWaypoint(self.main_batch, self.waypoint_group, True, True).get_waypoint(np.array([0.0,0.0]))
        refs.append(centerpoint)
        for n, model in enumerate(self.models):
            # For each model we:

            # 1. Render the predicted states of the MPC controller
            try:
                if self.mark_mpc_states and isinstance(model.get_controller(),ModelPredictiveController)  and not (model.get_controller().read_xe is None):
                    splinex = model.get_controller().read_xe[:,2:][0]
                    spliney = model.get_controller().read_xe[:,2:][1]
                else:
                    splinex = []
                
                for idx, splinepoint in enumerate(splinex):
                    wpx = splinex[idx]
                    wpy = spliney[idx]
                    wp = np.array([wpx,wpy])
                    p1 = self.convert_real_to_px_pos(wp)
                    # create waypoint
                    wp_img = SymbolPoint(PREDICTED_POS, self.main_batch, self.waypoint_group,'B').get_point(p1)
                    refs.append(wp_img)
            except Exception as e:
                pass

            # 2. Render the desired states for the MPC controller
            try:
                spline = model.get_controller().pred_reachstates
                for idx, splinepoint in enumerate(spline):
                    wp = splinepoint
                    p1 = self.convert_real_to_px_pos(wp)
                    # create waypoint
                    wp_img = SymbolPoint(DESIRED_POS, self.main_batch, self.waypoint_group).get_point(p1)
                    refs.append(wp_img)
                    if idx < len(splinepoint) - 1:  # draw lines between wps unless the last one
                        p2 = self.convert_real_to_px_pos(spline[idx + 1])
                        line = Line(model.id, self.main_batch, self.waypoint_group).get_line(p1, p2)
                        refs.append(line)
            except Exception as e:
                pass


            # 3. draw waypoints ....
            # ...before current waypoint
            separator = model.next_waypoint_index
            for wp_idx in range(separator):
                wp = model.waypoints[wp_idx]
                p1 = self.convert_real_to_px_pos(wp)
                wp_img = Waypoint(self.main_batch, self.waypoint_group, True, False).get_waypoint(p1)
                refs.extend(wp_img)
                if wp_idx < model.waypoints.shape[0] - 1:  # draw lines between wps unless the last one
                    p2 = self.convert_real_to_px_pos(model.waypoints[wp_idx + 1])
                    line = Line(model.id, self.main_batch, self.waypoint_group).get_line(p1, p2)
                    refs.append(line)
            # ... current waypoint
            wp = model.waypoints[separator]
            p1 = self.convert_real_to_px_pos(wp)
            wp_img = Waypoint(self.main_batch, self.waypoint_group, True, True).get_waypoint(p1)
            refs.extend(wp_img)
            if separator < model.waypoints.shape[0] -1:
                p2 = self.convert_real_to_px_pos(model.waypoints[separator + 1])
                line = Line(model.id, self.main_batch, self.waypoint_group).get_line(p1, p2)
                refs.append(line)
            # ... after current waypoint
            for wp_idx in range(separator+1, len(model.waypoints), 1):
                wp = model.waypoints[wp_idx]
                p1 = self.convert_real_to_px_pos(wp)
                wp_img = Waypoint(self.main_batch, self.waypoint_group, False, False).get_waypoint(p1)
                refs.extend(wp_img)
                if wp_idx < model.waypoints.shape[0] - 1:  # draw lines between wps unless the last one
                    p2 = self.convert_real_to_px_pos(model.waypoints[wp_idx + 1])
                    line = Line(model.id, self.main_batch, self.waypoint_group).get_line(p1, p2)
                    refs.append(line)
            
            # 4. Draw the surface vessel
            pos = self.convert_real_to_px_pos(model.position)
            vessel = self.model_images[n]
            vessel.update(pos, model.heading)
            # add vertex lists to the batch (which renders all elements at once)
            t, r = vessel.get_vessel_image()
            self.main_batch.add(*t)
            self.main_batch.add(*r)
            vessel.mark_vessel_collision()
            vessel.mark_vessel_signal()
            # if vessel smaller than quarter of legend mark it on screen
            if model.parameters.l < self.l_size_zoom / 4:
                t, r = vessel.mark_vessel_arrow()
                # add vertex lists to the batch (which renders all elements at once)
                self.main_batch.add(*t)
                self.main_batch.add(*r)
            # Marks the id
            r = vessel.mark_vessel_id(self.main_batch)

        for dynobst in self.dynobstimages:
            # draw the Dynamic obstacle
            
            if int(self.sim.n) > dynobst.vessel.prediction.trajectory.initial_time_step + len(dynobst.vessel.prediction.trajectory.state_list):
                continue
            
            currentstate = None
            # obtain state
            try:
                currentstate = dynobst.vessel.state_at_time(int(self.sim.n))
            except Exception as e:
                pass
            if currentstate: 
                pos = currentstate.position
                pos = self.convert_real_to_px_pos(pos)
                heading = currentstate.orientation
                dynobst.update(pos, heading)
            
            # add vertex lists to the batch (which renders all elements at once)
            t, r = dynobst.get_vessel_image()
            self.main_batch.add(*t)
            self.main_batch.add(*r)
            # if vessel smaller than quarter of legend mark it on screen
            if dynobst.vessel.obstacle_shape.length < self.l_size_zoom / 4:
                t, r = dynobst.mark_vessel_arrow()
                # add vertex lists to the batch (which renders all elements at once)
                self.main_batch.add(*t)
                self.main_batch.add(*r)
            # Marks the id
            #r = dynobst.mark_vessel_id(self.main_batch)


        # TODO: add static obstacles
        self.main_batch.draw()

    def convert_real_to_px_pos(self, pos):
        """
        Converts a position given in meters to a position in the Pyglet window given in pixels
        :param pos: Position in meters
        :return: Position in pixels
        """
        pos[0] = pos[0]
        result = np.add(np.multiply(self.ratio_array, np.array(pos)), np.array([self.WIDTH_px/2, self.HEIGHT_px/2]))
        return result

class DynamicObstDraw:
    """
    Artificial dynamic obstacle representation
    """
    def __init__(self, vessel, group, ratio):
        """
        Class constructor
        :param vessel: reference to the dynamic obstacle that the image is created for
        :param group: pygle - self.collision_timert group
        :param ratio: meters to pixel ratios
        """
        self.vessel_id = vessel.obstacle_id
        self.x = vessel.initial_state.position[0]
        self.y = vessel.initial_state.position[1]
        self.width = vessel.obstacle_shape.width * ratio[0]
        self.length = vessel.obstacle_shape.length * ratio[1]
        self.rotation = 0
        self.collision_timer = 0
        self.rad_coll_marking = np.maximum(self.width, self.length) / 2
        self.group = group
        self.is_signal = False
        self.vessel = vessel
        self.surface_vessel_id = vessel.obstacle_id

    def mark_vessel_arrow(self):
        """
        Generates the dynamic obstacle marking if vessel is too small to be properly seen
        :return: parameters for a vertex list that can be added to a batch
        """
        a = 4
        color = line_colors[self.vessel_id % len(line_colors)]
        x = self.x
        y = self.y + a
        triangle = 3, GL_TRIANGLES, self.group, ('v2f', (x - a, y + a, x, y, x + a, y + a)), ('c3B', color*3)
        rectangle = 4, GL_QUADS, self.group, ('v2f', (x-a/2, y + a, x+a/2, y + a, x+a/2, y+a*3, x-a/2, y+a*3)), ('c3B', color*4)
        return triangle, rectangle

    def mark_vessel_id(self, main_batch):
        """
        Generates the vessel id label above the vessel
        :return: parameters for a vertex list that can be added to a batch
        """
        a = self.width
        color = line_colors[self.vessel_id % len(line_colors)]
        x = self.x
        y = self.y + a
        triangle = 3, GL_TRIANGLES, self.group, ('v2f', (x - a, y + a, x, y, x + a, y + a)), ('c3B', color * 3)
        rectangle = 4, GL_QUADS, self.group, (
        'v2f', (x - a / 2, y + a, x + a / 2, y + a, x + a / 2, y + a * 3, x - a / 2, y + a * 3)), ('c3B', color * 4)

        legend_label = pyglet.text.Label('{}'.format("Dynamic Obstacle"),
                                              font_name='Helvetica',
                                              color=(0, 0, 0, 255),
                                              font_size=10,
                                              x=x, y=y,
                                              anchor_x='left', anchor_y='center', batch=main_batch)

        return legend_label

    def get_vessel_image(self):
        """
        Generates the images for the obstacle (trianlge and rectangle)
        :return: parameters for a vertex list that can be added to a batch
        """
        width, length = self.width, self.length  # Boats total length and width
        x, y = self.x, self.y  # assumption: center of vessel
        # Triangle construction
        t_upper = [x, y + length * (1 / 2)]
        t_lower_left = [x - width / 2, y + length * (1 / 4)]
        t_lower_right = [x + width / 2, y + length * (1 / 4)]
        # Square construction:
        s_upper_left = t_lower_left
        s_upper_right = t_lower_right
        s_lower_left = [x - width / 2, y - length * (1 / 2)]
        s_lower_right = [x + width / 2, y - length * (1 / 2)]
        # because GL_POLYGON mode does not work properly we construct a triangle and a renctangle
        verts = self.rotate_point_by_heading(t_upper + t_lower_left + t_lower_right
                                             + s_upper_left + s_lower_left + s_lower_right + s_upper_right,
                                             x, y)
        verts_rectangle = tuple(verts[0:6])
        verts_triangle = tuple(verts[6:])
        # Pyglet has rather slow rotation, that's why rotate ourselves
        triangle = 3, GL_TRIANGLES, self.group, ('v2f', verts_rectangle), ('c3B', SHIP_FRONT*3)  # lighter triangle
        rectangle = 4, GL_QUADS, self.group, ('v2f', verts_triangle), ('c3B', SHIP_BODY*4)  # darker triangle
        return triangle, rectangle

    def rotate_point_by_heading(self, pos_list, o_x, o_y):
        """
        Rotates a single point according to a self.rotation
        :return: ratate point
        """
        orig = np.array([o_x, o_y])
        rot = self.rotation
        # Subtract ref point from point
        for i in range(0, len(pos_list)-1, 2):
            dif = np.subtract(np.array([pos_list[i], pos_list[i+1]]), orig)
            # Rotate as if rotate by origin
            rot_mat = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
            rotated_matrix = np.matmul(rot_mat, dif)
            # Add back ref point
            res = np.add(rotated_matrix, orig)
            pos_list[i] = res[0]
            pos_list[i+1] = res[1]
        return pos_list

    def update(self, position, rotation):
        """
        Informs the Vessel class about changes in position and rotation
        :param position: [x,y]
        :param rotation: rotation in radians
        """
        self.x, self.y = position[0], position[1]
        self.rotation = (rotation + HEADING_C)


class Vessel:
    """
    Artificial vessel representation
    """
    def __init__(self, vessel: SurfaceVessel, group, ratio):
        """
        Class constructor
        :param vessel: vessel that the image is created for
        :param group: pygle - self.collision_timert group
        :param ratio: meters to pixel ratios
        """
        self.vessel_id = vessel.id
        self.x = vessel.init_state.position[0]
        self.y = vessel.init_state.position[1]
        self.width = vessel.parameters.w * ratio[0]
        self.length = vessel.parameters.l * ratio[1]
        self.rotation = 0
        self.collision_timer = 0
        self.rad_coll_marking = np.maximum(self.width, self.length) / 2
        self.group = group
        self.is_signal = False
        self.vessel = vessel
        self.surface_vessel_id = vessel.id

    def set_collision_timer(self):
        """
        Sets the timer for the marking
        """
        self.collision_timer = 100  # how long the marking will blink for in dt

    def mark_vessel_collision(self):
        """
        Marks the vessel that had a collision
        """
        x, y = self.x, self.y
        if self.collision_timer > 0 and np.floor(self.collision_timer / 10) % 2 == 0:  # when should the marking blink
            marking = pyglet.shapes.Circle(x, y, self.rad_coll_marking,
                                           # gradually changing color
                                           color=(255, 150 - self.collision_timer, 150 - self.collision_timer),
                                           batch=None, group=None)
            marking.draw()
        self.collision_timer -= 1
    
    def signal_on(self):
        self.is_signal = True

    def mark_vessel_signal(self):
        x, y = self.x, self.y
        if self.is_signal:
            marking = pyglet.shapes.Circle(x, y, self.rad_coll_marking,
                                           # gradually changing color
                                           color=(100, 150 , 150),
                                           batch=None, group=None)
            marking.draw()
        self.is_signal = False

    def mark_vessel_arrow(self):
        """
        Generates the vessel marking if vessel is too small to be properly seen
        :return: parameters for a vertex list that can be added to a batch
        """
        a = 4
        color = line_colors[self.vessel_id % len(line_colors)]
        x = self.x
        y = self.y + a
        triangle = 3, GL_TRIANGLES, self.group, ('v2f', (x - a, y + a, x, y, x + a, y + a)), ('c3B', color*3)
        rectangle = 4, GL_QUADS, self.group, ('v2f', (x-a/2, y + a, x+a/2, y + a, x+a/2, y+a*3, x-a/2, y+a*3)), ('c3B', color*4)
        return triangle, rectangle

    def mark_vessel_id(self, main_batch):
        """
        Generates the vessel id label above the vessel
        :return: parameters for a vertex list that can be added to a batch
        """
        a = self.width
        color = line_colors[self.vessel_id % len(line_colors)]
        x = self.x
        y = self.y + a
        triangle = 3, GL_TRIANGLES, self.group, ('v2f', (x - a, y + a, x, y, x + a, y + a)), ('c3B', color * 3)
        rectangle = 4, GL_QUADS, self.group, (
        'v2f', (x - a / 2, y + a, x + a / 2, y + a, x + a / 2, y + a * 3, x - a / 2, y + a * 3)), ('c3B', color * 4)

        labelname = str(self.surface_vessel_id)
        if self.vessel.vessel_name:
            labelname += " : "+str(self.vessel.vessel_name)
        legend_label = pyglet.text.Label('{}'.format(labelname),
                                              font_name='Helvetica',
                                              color=(0, 0, 0, 255),
                                              font_size=10,
                                              x=x, y=y,
                                              anchor_x='left', anchor_y='center', batch=main_batch)

        return legend_label

    def get_vessel_image(self):
        """
        Generates the vessels images (trianlge and rectangle)
        :return: parameters for a vertex list that can be added to a batch
        """
        width, length = self.width, self.length  # Boats total length and width
        x, y = self.x, self.y  # assumption: center of vessel
        # Triangle construction
        t_upper = [x, y + length * (1 / 2)]
        t_lower_left = [x - width / 2, y + length * (1 / 4)]
        t_lower_right = [x + width / 2, y + length * (1 / 4)]
        # Square construction:
        s_upper_left = t_lower_left
        s_upper_right = t_lower_right
        s_lower_left = [x - width / 2, y - length * (1 / 2)]
        s_lower_right = [x + width / 2, y - length * (1 / 2)]
        # because GL_POLYGON mode does not work properly we construct a triangle and a renctangle
        verts = self.rotate_point_by_heading(t_upper + t_lower_left + t_lower_right
                                             + s_upper_left + s_lower_left + s_lower_right + s_upper_right,
                                             x, y)
        verts_rectangle = tuple(verts[0:6])
        verts_triangle = tuple(verts[6:])
        # Pyglet has rather slow rotation, that's why rotate ourselves
        triangle = 3, GL_TRIANGLES, self.group, ('v2f', verts_rectangle), ('c3B', SHIP_FRONT*3)  # lighter triangle
        rectangle = 4, GL_QUADS, self.group, ('v2f', verts_triangle), ('c3B', SHIP_BODY*4)  # darker triangle
        return triangle, rectangle

    def rotate_point_by_heading(self, pos_list, o_x, o_y):
        """
        Rotates a single point according to a self.rotation
        :return: ratate point
        """
        orig = np.array([o_x, o_y])
        rot = self.rotation
        # Subtract ref point from point
        for i in range(0, len(pos_list)-1, 2):
            dif = np.subtract(np.array([pos_list[i], pos_list[i+1]]), orig)
            # Rotate as if rotate by origin
            rot_mat = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
            rotated_matrix = np.matmul(rot_mat, dif)
            # Add back ref point
            res = np.add(rotated_matrix, orig)
            pos_list[i] = res[0]
            pos_list[i+1] = res[1]
        return pos_list

    def update(self, position, rotation):
        """
        Informs the Vessel class about changes in position and rotation
        :param position: [x,y]
        :param rotation: rotation in radians
        """
        self.x, self.y = position[0], position[1]
        self.rotation = (rotation + HEADING_C)


class Obstacle:
    def __init__(self, obstacle: StaticObstacle):
        pass
    def get_obstacle(self):
        return


class CWaypoint:
    """
    Artifical waypoint
    """
    def __init__(self, batch, group, passed, is_next):
        """
        Class constructor
        :param batch: pyglet batch
        """
        self.batch = batch
        self.group = group
        if not passed:
            self.color = WP_NEXT
        elif is_next:
            self.color = (100, 50, 236)
        else:
            self.color = WP_REACHED

    def get_waypoint(self, wp):
        """
        Creates a waypoints from two lines
        :return: list with two lines
        """
        x, y = wp[0], wp[1]
        line1 = pyglet.shapes.Line(x-6, y-6, x+6, y+6, color=(90, 90, 90), batch=self.batch, group=self.group)
        line2 = pyglet.shapes.Line(x-6, y+6, x+6, y-6, color=(90, 90, 90), batch=self.batch, group=self.group)
        return [line1, line2]


class SymbolPoint:
    """
    Marker for showing important positions
    """
    def __init__(self, altcolor, batch, group,Itype='A'):
        """
        Class constructor
        :param batch: pyglet batch
        """
        self.batch = batch
        self.group = group
        self.color = altcolor if altcolor else (249, 10, 5) 
        self.Itype = Itype
        


    def get_point(self, wp):
        """
        Creates a waypoints from two lines
        :return: list with two lines
        """
        x, y = wp[0], wp[1]
        if self.Itype=='A':
            circ = pyglet.shapes.Circle(x-2, y-2, 5,color=self.color, batch=self.batch, group=self.group)
        else:
            circ = pyglet.shapes.Ellipse(x-2, y-2, 8,4,color=self.color, batch=self.batch, group=self.group)
        return circ


class Waypoint:
    """
    Artifical waypoint
    """
    def __init__(self, batch, group, passed, is_next):
        """
        Class constructor
        :param batch: pyglet batch
        """
        self.batch = batch
        self.group = group
        if not passed:
            self.color = WP_NEXT
        elif is_next:
            self.color = (100, 50, 236)
        else:
            self.color = WP_REACHED

    def get_waypoint(self, wp):
        """
        Creates a waypoints from two lines
        :return: list with two lines
        """
        x, y = wp[0], wp[1]
        line1 = pyglet.shapes.Line(x-2, y-2, x+2, y+2, color=self.color, batch=self.batch, group=self.group)
        line2 = pyglet.shapes.Line(x-2, y+2, x+2, y-2, color=self.color, batch=self.batch, group=self.group)
        return [line1, line2]


class Line:
    """
    Artificial line
    """
    def __init__(self, vessel_id, batch, group):
        """
        Class constructor
        :param vessel_id: vessel id (for the line color)
        :param batch: pyglet batch
        """
        self.vessel_id = vessel_id
        self.batch = batch
        self.group = group

    def get_line(self, p1, p2):
        """
        Creates a line for the specified two points
        :return: line
        """
        x1, y1, x2, y2 = p1[0], p1[1], p2[0], p2[1]
        line = pyglet.shapes.Line(x1, y1, x2, y2, color=line_colors[self.vessel_id % len(line_colors)], batch=self.batch,
                                  group=self.group)
        return line

class CLine:
    """
    Artificial line with color
    """
    def __init__(self, vessel_id, batch, group):
        """
        Class constructor
        :param vessel_id: vessel id (for the line color)
        :param batch: pyglet batch
        """
        self.vessel_id = vessel_id
        self.batch = batch
        self.group = group

    def get_line(self, p1, p2, color):
        """
        Creates a line for the specified two points
        :return: line
        """
        x1, y1, x2, y2 = p1[0], p1[1], p2[0], p2[1]
        line = pyglet.shapes.Line(x1, y1, x2, y2, color=color, batch=self.batch,
                                  group=self.group)
        return line

class Camera(object):
    """
    Class that is responsible for camera movement.
    """
    def __init__(self, size=(900, 600)):
        """
        Class constructor
        :param size: current window size in pixels
        """
        self.size = size
        self.focused_on_index = -1
        self.center = self.size[0]/2, self.size[1]/2
        self.zoom_counter = 1
        self.offset = [0, 0]
        self.has_panned = False
        self.has_zoomed = False

    def zoom_in(self):
        """
        Zoom in the camera.
        """
        # Correction back to actual center
        if self.has_panned:
            glTranslatef(-self.offset[0], -self.offset[1], 0)
            self.has_panned = False
        # Scaling and panning to center
        glScalef(2, 2, 0)
        glTranslatef(-(self.size[0]/4), -(self.size[1]/4), 0) # was wenn gl Translate
        # Translate back to the correct
        if self.has_zoomed:
            glTranslatef(self.offset[0] / 2, self.offset[1] / 2, 0)
        else:
            glTranslatef(self.offset[0], self.offset[1], 0)
        self.zoom_counter += self.zoom_counter  # analog to *2
        self.has_zoomed = True

    def zoom_out(self):
        """
        Zoom out the camera.
        """
        # Scaling back
        glScalef(0.5, 0.5, 0)
        # arranging world so it is visible on screen (re-centering)
        glTranslatef((self.size[0] / 2), (self.size[1] / 2), 0)
        # adjusting to pan used before, does not work properly
        glTranslatef(-self.offset[0], -self.offset[1], 0)
        self.zoom_counter /= 2  # decreasing zoom_counter

    def deep_pan(self, px, py):

        glTranslatef(px/self.zoom_counter, px/self.zoom_counter, 0)
        self.offset[0] = px
        self.offset[1] = py

    def pan(self, x, y):
        """
        Move the camera.
        """
        # recenter around clicked coord
        self.has_panned = True
        self.has_zoomed = False
        dx, dy = self.center[0] - (x), self.center[1] - (y)
        glTranslatef(dx/self.zoom_counter, dy/self.zoom_counter, 0)

        self.offset[0] += dx/self.zoom_counter
        self.offset[1] += dy/self.zoom_counter


    def set_bg_color(self, r, g, b, a):
        """
        Set background color.
        """
        glClearColor(r, g, b, a)


