"""GPU offscreen MuJoCo viewer with a lightweight OpenCV window.

Why this exists
---------------
On remote desktops (xrdp, VNC, Xvfb) the X server usually has no hardware
OpenGL: a GLFW/GLX window then falls back to Mesa ``llvmpipe``, which costs
hundreds of milliseconds per frame.  This viewer instead renders with MuJoCo's
EGL *device* backend, which talks to the GPU directly, and uses X11 only to put
the finished RGB image on screen (``cv2.imshow``).  On an RTX 4090 a 1400x1000
frame costs ~3 ms instead of ~400 ms.

It implements the small part of ``MuJoCoMinimalViewer``'s interface that
``MuJoCoParserClass`` and ``SimpleEnv`` rely on, so no other code has to change.

Keyboard
--------
The state of the physical keyboard is read with ``XQueryKeymap``, so keys work
without the OpenCV window having focus and press/release/repeat semantics match
what the GLFW callbacks used to provide.  Note that this captures the keys
globally: while the teleop window is open, typing elsewhere in the session also
drives the robot.

Selecting this viewer
---------------------
It is used when ``MUJOCO_GL=egl``.  ``tutorial_v3.py`` sets that by default; run
with ``MUJOCO_GL=glfw`` to get the old GLFW window back.

Notes
-----
* Import OpenCV *before* ``lerobot.datasets`` (which loads PyAV): the first
  ``cv2.namedWindow`` otherwise deadlocks inside Qt's X11 plugin.
* Debug markers (``plot_sphere``/``plot_T``/...) are drawn into the renderer's
  scene each frame.  Their target slot in the reused scene contains leftovers
  from the previous frame, so every field is initialised explicitly.
* Line plots added with ``add_line`` are not drawn; the figures the GLFW viewer
  collected are not part of this viewer.
"""

from __future__ import annotations

import os

import cv2
import glfw
import mujoco
import numpy as np

try:  # python-xlib is available in the tutorial environment
    from Xlib import XK as _XK
    from Xlib import display as _xdisplay
except Exception:  # pragma: no cover - keep importing so the app can report it
    _XK = None
    _xdisplay = None


# GLFW key code -> X11 keysym name.  The teleop code uses GLFW constants, so we
# keep those identifiers and only change where the pressed/released state comes
# from.  Shift state is deliberately irrelevant: a keycode is down or it is not.
_GLFW_TO_XK = {
    glfw.KEY_A: 'a',
    glfw.KEY_D: 'd',
    glfw.KEY_E: 'e',
    glfw.KEY_F: 'f',
    glfw.KEY_Q: 'q',
    glfw.KEY_R: 'r',
    glfw.KEY_S: 's',
    glfw.KEY_W: 'w',
    glfw.KEY_Z: 'z',
    glfw.KEY_SPACE: 'space',
    glfw.KEY_LEFT: 'Left',
    glfw.KEY_RIGHT: 'Right',
    glfw.KEY_UP: 'Up',
    glfw.KEY_DOWN: 'Down',
    glfw.KEY_ESCAPE: 'Escape',
}


class EGLViewer:
    """Render with EGL (GPU) and display the result in an OpenCV window."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        width: int = 1400,
        height: int = 1000,
        title: str = 'MuJoCo',
        maxgeom: int = 50000,
        fontscale: int = mujoco.mjtFontScale.mjFONTSCALE_150.value,
        **_unused,
    ):
        self.model = model
        self.data = data
        self._width = int(width)
        self._height = int(height)
        self._title = title
        self._maxgeom = int(maxgeom)

        # The offscreen framebuffer must be at least as large as the window.
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), self._width)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), self._height)

        # Camera / options / scene, exposed under the same names the parser uses.
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, self.cam)
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.vopt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self.viewport = mujoco.MjrRect(0, 0, self._width, self._height)

        self._main = mujoco.Renderer(
            model, height=self._height, width=self._width, max_geom=self._maxgeom,
            font_scale=mujoco.mjtFontScale(fontscale),
        )
        self.scn = self._main.scene
        self.ctx = self._main._mjr_context
        self._cam_renderers = {}
        self._fixed_cams = {}
        # Creating a Renderer costs ~1 s (new EGL context).  Do it now, at
        # startup, instead of freezing the first teleop frame.
        self._camera_renderer(640, 480)
        # That just made the camera context current.  MuJoCoParserClass calls
        # mjr_changeFont() on self.ctx right after construction, and doing that
        # while a different context is current leaves the font state corrupt
        # (later text labels crash mjr_render), so switch back.
        gl_context = getattr(self._main, '_gl_context', None)
        if gl_context is not None:
            gl_context.make_current()

        self._markers = []
        self._overlays = []
        self._rgb_overlays = {}

        self.is_alive = True
        self._frames_shown = 0
        self._closed = False

        # Keyboard / mouse state, mirroring MinimalCallbacks so the parser's
        # helpers (pause, drag, key queries) keep working unchanged.
        self._key_pressed_set = set()
        self._key_repeated_set = set()
        self._key_pressed = None
        self._is_key_pressed = False
        self._down = set()
        self._paused = False
        self._last_mouse_x = 0
        self._last_mouse_y = 0
        self._left_double_click_pressed = False
        self._right_double_click_pressed = False
        self._xdisplay = None
        self._keycodes = {}
        self._init_keyboard()

        cv2.namedWindow(self._title, cv2.WINDOW_AUTOSIZE)
        cv2.waitKey(1)

    # ------------------------------------------------------------------ keys
    def _init_keyboard(self):
        if _xdisplay is None or not os.environ.get('DISPLAY'):
            raise RuntimeError(
                'EGLViewer needs python-xlib and a DISPLAY to read the keyboard. '
                'Install python-xlib or use a desktop session.'
            )
        self._xdisplay = _xdisplay.Display()
        for key, name in _GLFW_TO_XK.items():
            keysym = _XK.string_to_keysym(name)
            keycode = self._xdisplay.keysym_to_keycode(keysym) if keysym else 0
            if keycode:
                self._keycodes[key] = keycode

    def _window_visible(self):
        try:
            return cv2.getWindowProperty(self._title, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def _poll_events(self):
        if self._frames_shown > 2 and not self._window_visible():
            self.is_alive = False

        if self._xdisplay is None:
            return
        keymap = self._xdisplay.query_keymap()
        down = {
            key for key, code in self._keycodes.items()
            if keymap[code // 8] & (1 << (code % 8))
        }
        pressed = down - self._down
        self._key_pressed_set = pressed
        self._key_repeated_set = set(down)
        self._key_pressed = next(iter(pressed), None)
        self._is_key_pressed = bool(pressed)
        self._down = down
        if glfw.KEY_ESCAPE in down:
            self.is_alive = False

    # --------------------------------------------------------------- render
    def _camera_renderer(self, width, height):
        key = (int(width), int(height))
        if key not in self._cam_renderers:
            self._cam_renderers[key] = mujoco.Renderer(
                self.model, height=key[1], width=key[0], max_geom=self._maxgeom,
            )
        return self._cam_renderers[key]

    def _fixed_camera(self, cam_name):
        if cam_name not in self._fixed_cams:
            cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            if cam_id < 0:
                raise ValueError(f'Camera {cam_name!r} does not exist')
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid = cam_id
            self._fixed_cams[cam_name] = cam
        return self._fixed_cams[cam_name]

    def get_camera_rgb(self, cam_name, width=640, height=480):
        """Replacement for MuJoCoParserClass.get_fixed_cam_rgb (EGL path)."""
        renderer = self._camera_renderer(width, height)
        renderer.update_scene(self.data, self._fixed_camera(cam_name), scene_option=self.vopt)
        return renderer.render()

    # -------------------------------------------------------------- markers
    def _add_marker_to_scene(self, marker):
        """Same as MuJoCoMinimalViewer._add_marker_to_scene, on our scene."""
        scn = self._main.scene
        if scn.ngeom >= scn.maxgeom:
            raise RuntimeError(f'Ran out of geoms. maxgeom: {scn.maxgeom}')
        g = scn.geoms[scn.ngeom]
        # This slot holds whatever the previous mjv_updateScene left behind
        # (the scene is reused frame after frame).  Every field mjr_render
        # reads must be initialised: a stale matid/segid/texcoord made
        # settexture() in libmujoco segfault intermittently.
        g.dataid = -1
        g.objtype = mujoco.mjtObj.mjOBJ_UNKNOWN
        g.objid = -1
        g.category = mujoco.mjtCatBit.mjCAT_DECOR
        g.matid = -1
        g.emission = 0
        g.specular = 0.5
        g.shininess = 0.5
        g.reflectance = 0
        g.texcoord = 0
        g.segid = 0
        g.camdist = 0
        g.modelrbound = 0
        g.transparent = 0
        g.label = ''
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size[:] = np.ones(3) * 0.1
        g.pos[:] = 0
        g.mat[:] = np.eye(3)
        g.rgba[:] = np.ones(4)
        for key, value in marker.items():
            if isinstance(value, (int, float, mujoco.mjtGeom)):
                setattr(g, key, value)
            elif isinstance(value, (tuple, list, np.ndarray)):
                attr = getattr(g, key)
                attr[:] = np.asarray(value).reshape(attr.shape)
            elif isinstance(value, str):
                g.label = value
            elif hasattr(g, key):
                raise ValueError(f'mjtGeom has attr {key} but type {type(value)} is invalid')
            else:
                raise ValueError(f"mjtGeom doesn't have field {key}")
        scn.ngeom += 1

    def _add_markers_to_scene(self, scn):
        for marker in self._markers:
            self._add_marker_to_scene(marker)

    def render(self):
        if not self.is_alive:
            return
        # Closing the window is handled by Qt, but imshow() would silently
        # recreate a destroyed window, so check before drawing anything.
        if self._frames_shown > 2 and not self._window_visible():
            self.is_alive = False
            return
        self._main.update_scene(self.data, self.cam, scene_option=self.vopt)
        self._add_markers_to_scene(self._main.scene)
        self._markers = []
        img = self._main.render()
        self._compose(img)
        cv2.imshow(self._title, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)
        self._frames_shown += 1
        self._poll_events()

    def _compose(self, img):
        # Camera thumbnails.  Each is scaled to a third of the window width and
        # pinned to its corner, so all of them stay on screen.
        height, width = img.shape[:2]
        margin = 6
        thumb_w = width // 3
        for loc, rgb in self._rgb_overlays.items():
            if rgb is None or rgb.size == 0:
                continue
            h_raw, w_raw = rgb.shape[:2]
            thumb_h = max(1, int(round(thumb_w * h_raw / w_raw)))
            # These thumbnails run every frame; INTER_AREA is ~6x slower here
            # (~2.8 ms vs ~0.4 ms per image) and at a 0.7x scale the difference
            # is invisible.
            thumb = cv2.resize(rgb, (thumb_w, thumb_h), interpolation=cv2.INTER_LINEAR)
            if thumb.ndim == 2:
                thumb = cv2.cvtColor(thumb, cv2.COLOR_GRAY2RGB)
            x = margin if 'left' in loc else width - thumb_w - margin
            y = margin if 'top' in loc else height - thumb_h - margin
            img[y:y + thumb_h, x:x + thumb_w] = thumb

        # Text overlays (sim time, wall time, key state, ...).
        lines = []
        for _loc, text1, text2 in self._overlays:
            line = ' '.join(part for part in (text1, text2) if part)
            if line:
                lines.append(line)
        y = height - 10
        for line in reversed(lines):
            cv2.putText(img, line, (margin + 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1, cv2.LINE_AA)
            y -= 18

        self._rgb_overlays.clear()
        self._overlays.clear()

    # ------------------------------------------------ viewer-compatible API
    def add_overlay(self, loc='bottom left', gridpos=None, text1='', text2=''):
        if text1 or text2:
            self._overlays.append((str(loc), str(text1), str(text2)))

    def plot_rgb_overlay(self, rgb=None, loc='top right'):
        if rgb is not None:
            self._rgb_overlays[loc] = rgb

    def add_marker(self, **_marker_params):
        # Markers are debug drawings (TCP sphere/capsule); teleop does not need
        # them and they would require a second render pass.
        self._markers.append(_marker_params)

    def add_line(self, **_line_params):
        pass

    def is_viewer_alive(self):
        return self.is_alive

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.is_alive = False
        try:
            cv2.destroyWindow(self._title)
            cv2.waitKey(1)
        except cv2.error:
            pass
        for renderer in list(self._cam_renderers.values()):
            renderer.close()
        self._cam_renderers.clear()
        self._main.close()
        if self._xdisplay is not None:
            self._xdisplay.close()
            self._xdisplay = None
