"""Run on a private Xvfb: real EGL workers, Qt IPC, and dataset alignment."""
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tutorial_v3 as tutorial
from mujoco_env.egl_viewer import EGLViewer


class AsyncPreviewTests(unittest.TestCase):
    def test_latest_preview_uses_immutable_snapshot_and_closes(self):
        env = tutorial.make_env(robot='piper_x', seed=42)
        viewer = env.env.viewer
        gate = threading.Event()
        entered = threading.Event()
        complete = threading.Event()
        original = EGLViewer.render_scene_rgb
        wanted = {'id': -1}

        def stalled(obj):
            if threading.current_thread().name == 'mujoco-preview-render' and not gate.is_set():
                entered.set()
                if not gate.wait(10):
                    raise RuntimeError('Test preview gate timed out')
            return original(obj)

        def observed(packet, _at):
            np.testing.assert_allclose(packet['tcp'], packet['rendered_tcp'], atol=1e-10)
            if packet['id'] == wanted['id']:
                complete.set()

        try:
            viewer.enable_async_preview()
            pipe = viewer._async_preview
            viewer._preview_ready_callback = observed
            with patch.object(EGLViewer, 'render_scene_rgb', stalled):
                env.grab_image();env.render(teleop=True)
                self.assertTrue(entered.wait(10))
                for index in range(1, 9):
                    q = env.q[:6].copy();q[0] += index*.003
                    env.env.forward(q=q, joint_names=env.joint_names, increase_tick=False)
                    env.grab_image();env.render(teleop=True)
                self.assertFalse(gate.is_set())
                self.assertEqual(pipe.requests.qsize(), 1)
                wanted['id'] = pipe.submitted - 1
                expected_image = env.rgb_agent.copy()
                qpos = env.env.data.qpos.copy()
                env.rgb_agent[:] = 0  # Submitted previews own their camera pixels.
                gate.set()
                self.assertTrue(complete.wait(10))
                pipe.check_error()
                np.testing.assert_array_equal(pipe.last_packet['images']['top right'], expected_image)
                np.testing.assert_array_equal(env.env.data.qpos, qpos)
                self.assertLess(pipe.rendered, pipe.submitted)
        finally:
            gate.set()
            env.env.close_viewer()
        self.assertFalse(pipe.thread.is_alive())
        self.assertIsNotNone(pipe._process.poll())

    def test_slow_preview_keeps_recorded_camera_state_pairs_after_reset(self):
        make_env = tutorial.make_env
        real_add = tutorial.LeRobotDataset.add_frame
        real_resize = tutorial.observation_image
        real_render = EGLViewer.render_scene_rgb
        expected = {'capture': None, 'state': None}
        observed = []
        holder = {}

        def factory(*a, **kw):
            env = make_env(*a, **kw);holder['env'] = env
            grab = env.grab_image
            capture_id = 0
            ticks = 0
            def capture():
                nonlocal capture_id
                agent, wrist = grab();capture_id += 1
                agent[:] = capture_id % 120
                wrist[:] = 128 + capture_id % 120
                expected['capture'] = capture_id
                expected['state'] = env.get_ee_pose().copy()
                return agent, wrist
            def teleop():
                nonlocal ticks
                ticks += 1
                if ticks > 100:
                    raise AssertionError('Collector did not save')
                if ticks == 2:
                    return np.zeros(7), True
                if ticks == 4:
                    plate = np.array([.35, .1, .807])
                    env.set_obj_pose(plate+[0,0,.05],plate)
                return np.array([.0001 if ticks in (1,3) else 0,0,0,0,0,0,0]), False
            env.grab_image = capture
            env.teleop_robot = teleop
            return env

        def add(dataset, frame):
            self.assertEqual(int(frame['observation.images.agent'][0,0,0]), expected['capture'] % 120)
            self.assertEqual(int(frame['observation.images.wrist'][0,0,0]), 128 + expected['capture'] % 120)
            np.testing.assert_array_equal(frame['observation.state'], expected['state'])
            observed.append(expected['capture'])
            return real_add(dataset, frame)

        def slow_resize(*a, **kw):
            time.sleep(.01)
            return real_resize(*a, **kw)

        def slow_render(obj):
            if threading.current_thread().name == 'mujoco-preview-render':
                time.sleep(.15)
            return real_render(obj)

        with tempfile.TemporaryDirectory(prefix='async_alignment_test_') as folder:
            root = Path(folder)/'dataset'
            with patch.object(tutorial, 'make_env', factory), \
                 patch.object(tutorial.LeRobotDataset, 'add_frame', add), \
                 patch.object(tutorial, 'observation_image', slow_resize), \
                 patch.object(EGLViewer, 'render_scene_rgb', slow_render):
                tutorial.collect(root=root, robot='piper_x', episodes=1, seed=42)
            self.assertEqual(tutorial.dataset_robot(root), 'piper_x')
            dataset = tutorial.open_dataset(tutorial.repo_id_for('piper_x'), root=root)
            self.assertGreater(len(dataset), 10)
            self.assertGreater(len(observed), len(dataset))  # First attempt was discarded.
            pipe = holder['env'].env.viewer._async_preview
            self.assertLess(pipe.rendered, pipe.submitted)
            self.assertFalse(pipe.thread.is_alive())


    def test_real_space_edges_reset_and_child_window_close(self):
        from Xlib import X, XK, display, protocol
        from Xlib.ext import xtest
        env = tutorial.make_env(robot='piper_x', seed=42)
        viewer = env.env.viewer
        connection = display.Display()
        keys = []
        def key(name, down):
            code = connection.keysym_to_keycode(XK.string_to_keysym(name))
            xtest.fake_input(connection, X.KeyPress if down else X.KeyRelease, code)
            connection.sync()
            if down:
                keys.append(code)
            elif code in keys:
                keys.remove(code)
        try:
            viewer.enable_async_preview()
            key('space', True)
            viewer.poll_input()
            action, reset = env.teleop_robot()
            self.assertEqual(action[-1], 1)
            env.grab_image();env.render(teleop=True)
            viewer.poll_input()
            self.assertEqual(env.teleop_robot()[0][-1], 1)
            key('space', False);viewer.poll_input()
            key('space', True);viewer.poll_input()
            self.assertEqual(env.teleop_robot()[0][-1], 0)
            key('space', False);viewer.poll_input()
            key('z', True);viewer.poll_input()
            self.assertTrue(env.teleop_robot()[1])
            key('z', False);viewer.poll_input()
            deadline = time.perf_counter()+5
            while viewer._async_preview.presented == 0 and time.perf_counter() < deadline:
                time.sleep(.01)
            self.assertGreater(viewer._async_preview.presented, 0)
            windows = [window for window in connection.screen().root.query_tree().children
                       if window.get_wm_name() == viewer._title
                       and window.get_attributes().map_state == X.IsViewable]
            self.assertTrue(windows)
            message = protocol.event.ClientMessage(
                window=windows[0], client_type=connection.intern_atom('WM_PROTOCOLS'),
                data=(32,[connection.intern_atom('WM_DELETE_WINDOW'), X.CurrentTime,0,0,0]))
            windows[0].send_event(message);connection.flush()
            deadline = time.perf_counter()+5
            while viewer._async_preview._process.poll() is None and time.perf_counter() < deadline:
                time.sleep(.01)
            self.assertEqual(viewer._async_preview._process.poll(), 0)
            viewer.poll_input()
            self.assertFalse(viewer.is_alive)
        finally:
            for code in keys:
                xtest.fake_input(connection, X.KeyRelease, code)
            connection.sync();connection.close()
            env.env.close_viewer()


if __name__ == '__main__':
    unittest.main()
