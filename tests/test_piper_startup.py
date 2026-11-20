"""Check startup failure paths with real model/renderer resources."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault('MUJOCO_HEADLESS', '1')
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import tutorial_v3 as tutorial
from mujoco_env.y_env_piper import PiperXEnv


class PiperStartupTests(unittest.TestCase):
    def test_mismatched_object_fails_before_viewer(self):
        with patch.object(PiperXEnv, 'OBJECT_BODY', 'body_obj_missing'), \
             patch.object(PiperXEnv, 'init_viewer', side_effect=AssertionError('GUI must not open')):
            with self.assertRaisesRegex(ValueError, 'task/scene mismatch'):
                tutorial.make_env(robot='piper_x')

    def test_reset_failure_closes_renderer(self):
        viewers = []
        original_init = PiperXEnv.init_viewer

        def remember(env):
            original_init(env)
            viewers.append(env.env.viewer)

        with patch.object(PiperXEnv, 'init_viewer', remember), \
             patch.object(PiperXEnv, 'reset', side_effect=RuntimeError('injected reset failure')):
            with self.assertRaisesRegex(RuntimeError, 'injected reset failure'):
                tutorial.make_env(robot='piper_x')
        self.assertEqual(len(viewers), 1)
        self.assertTrue(viewers[0]._closed)
        self.assertFalse(viewers[0].is_alive)
        self.assertFalse(viewers[0]._cam_renderers)


if __name__ == '__main__':
    unittest.main()
