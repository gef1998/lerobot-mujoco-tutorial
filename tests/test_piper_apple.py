"""Apple task regression using real MuJoCo contacts and dataset contracts."""
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('MUJOCO_HEADLESS', '1')
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np
import mujoco
import tutorial_v3 as tutorial


class PiperAppleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = tutorial.make_env(robot='piper_x', action_type='joint_angle', seed=42)

    @classmethod
    def tearDownClass(cls):
        cls.env.env.close_viewer()

    def test_apple_model_and_omy_independence(self):
        model = self.env.env.model
        self.assertEqual(set(self.env.env.get_body_names(prefix='body_obj_')),
                         {'body_obj_apple', 'body_obj_plate_11'})
        self.assertAlmostEqual(float(model.body('body_obj_apple').mass[0]), .15)
        self.assertEqual(float(model.body('camera_center').mass[0]), 0)
        self.assertEqual(float(model.actuator_gainprm[model.actuator('actuator_gripper').id, 0]), 120)
        omy = mujoco.MjModel.from_xml_path(str(tutorial.REPO / 'asset/example_scene_y.xml'))
        self.assertGreater(omy.body('body_obj_mug_5').id, 0)

    def test_apple_positions_restore_and_clear_velocity(self):
        env = self.env
        env.reset(42)
        apple, plate = (p.copy() for p in env.get_obj_pose())
        model, data = env.env.model, env.env.data
        for name in (env.OBJECT_BODY, 'body_obj_plate_11'):
            joint = int(model.body(name).jntadr[0])
            first = int(model.jnt_dofadr[joint])
            data.qvel[first:first+6] = 1
        env.set_obj_pose(apple, plate)
        np.testing.assert_allclose(np.r_[*env.get_obj_pose()], np.r_[apple, plate], atol=1e-12)
        for name in (env.OBJECT_BODY, 'body_obj_plate_11'):
            first = int(model.jnt_dofadr[int(model.body(name).jntadr[0])])
            np.testing.assert_array_equal(data.qvel[first:first+6], 0)

    def test_supported_apple_success_and_false_positives(self):
        env = self.env
        env.reset(42)
        env.action_type = 'joint_angle'
        plate = np.array([.35, .10, .807])
        env.set_obj_pose(plate + [0, 0, .25], plate)
        self.assertFalse(env.check_success(), 'Hovering apple is not supported')
        env.set_obj_pose(plate + [0, 0, .05], plate)
        env.step_env(nstep=1500)
        self.assertTrue(env.check_success(), 'Settled apple in plate must pass')
        env.step(np.r_[env.q[:6], 1.0])
        self.assertFalse(env.check_success(), 'Closed gripper must not pass')
        env.step(np.r_[env.q[:6], 0.0])
        env.step_env(nstep=500)
        self.assertTrue(env.check_success())
        env.set_obj_pose(plate + [.16, 0, .001], plate)
        self.assertFalse(env.check_success(), 'Apple beside the plate must not pass')

    def test_rotated_apple_can_succeed(self):
        env = self.env
        env.reset(42)
        env.action_type = 'joint_angle'
        plate = np.array([.35, .10, .807])
        env.set_obj_pose(plate + [0, 0, .05], plate)
        rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])
        body = env.env.model.body(env.OBJECT_BODY).id
        # The source mesh origin is at its bottom, so center the rotated COM
        # over the plate instead of dropping it close to the rim.
        center = plate + [0, 0, .045]
        origin = center - rotation @ env.env.model.body_ipos[body]
        env.env.set_p_base_body(env.OBJECT_BODY, origin)
        env.env.set_R_base_body(env.OBJECT_BODY, rotation)
        env.env.forward(increase_tick=False)
        env.step_env(nstep=2500)
        self.assertLess(env.env.get_R_body(env.OBJECT_BODY)[2, 2], .9)
        self.assertTrue(env.check_success(), 'Apple does not need to remain upright')

    def test_old_cup_contract_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'meta').mkdir()
            info = {'codebase_version': 'v3.0', 'robot_type': 'piper_x',
                    'total_episodes': 1, 'total_frames': 1, 'fps': 20,
                    'features': tutorial.features()}
            (root / 'meta/info.json').write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, 'task or scene differs'):
                tutorial.dataset_robot(root)
            contract = tutorial.integration_contract('piper_x')
            self.assertEqual(contract['task'], 'apple_on_plate_v1')
            (root / 'integration.json').write_text(json.dumps(contract))
            self.assertEqual(tutorial.dataset_robot(root), 'piper_x')
            contract['task'] = 'mug_on_plate'
            (root / 'integration.json').write_text(json.dumps(contract))
            with self.assertRaisesRegex(ValueError, 'task or scene differs'):
                tutorial.dataset_robot(root)


if __name__ == '__main__':
    unittest.main()
