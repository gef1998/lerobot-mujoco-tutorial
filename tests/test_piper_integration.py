"""Real MuJoCo regression and a synthetic-data pipeline smoke test.

Run from the repository root:
MUJOCO_HEADLESS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1 python -m unittest discover -s tests -v
Synthetic episodes validate plumbing only; they are not task demonstrations.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('MUJOCO_HEADLESS', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np
import tutorial_v3 as tutorial


class PiperIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = tutorial.make_env(robot='piper_x', action_type='joint_angle', seed=42)

    @classmethod
    def tearDownClass(cls):
        cls.env.env.close_viewer()

    def test_reset_seed_and_physics(self):
        env = self.env
        env.reset(42)
        expected = env.env.data.qpos.copy()
        expected_velocity = env.env.data.qvel.copy()
        env.env.data.qvel[:] = 2
        env.step(np.r_[env.q[:6], 1.0])
        for _ in range(20):
            env.step_env()
        env.reset(42)
        np.testing.assert_allclose(env.env.data.qpos, expected, atol=1e-10)
        np.testing.assert_allclose(env.env.data.qvel, expected_velocity, atol=1e-10)
        a = env.obj_init_pose.copy()
        env.reset(43)
        self.assertFalse(np.allclose(a, env.obj_init_pose))
        b = env.obj_init_pose.copy()
        env.reset()
        self.assertFalse(np.allclose(b, env.obj_init_pose))

    def test_gripper_and_action_validation(self):
        env = self.env
        env.reset(42)
        for requested, expected in ((-2, 0), (0, 0), (1, 1), (2, 1)):
            env.step(np.r_[env.q[:6], requested])
            self.assertAlmostEqual(env.commanded_gripper(), expected)
        env.step(np.r_[env.q[:6], 0])
        for _ in range(250):
            env.step_env()
        self.assertGreater(env.env.get_qpos_joint('gripper_joint1')[0], 0.045)
        env.step(np.r_[env.q[:6], 1])
        for _ in range(500):
            env.step_env()
        self.assertLess(env.env.get_qpos_joint('gripper_joint1')[0], 0.01)
        with self.assertRaises(ValueError):
            env.step(np.zeros(6))
        with self.assertRaises(ValueError):
            env.step(np.full(7, np.nan))
        env.step(np.full(7, 100.))
        limits = env.env.model.jnt_range[:6]
        self.assertTrue(np.all(env.q[:6] <= limits[:, 1]))
        self.assertTrue(np.all(env.q[:6] >= limits[:, 0]))

    def test_scripted_grasp(self):
        from verify_piper_grasp import scripted_grasp
        env = self.env
        env.reset(0)
        try:
            result = scripted_grasp(env)
            self.assertTrue(result['passed'])
            print('GRASP_RESULT', result, flush=True)
        finally:
            env.action_type = 'joint_angle'

    def test_keyboard_release_rebound(self):
        import glfw
        env = self.env
        env.action_type = 'eef_pose'
        try:
            for sign, key in ((1, glfw.KEY_D), (-1, glfw.KEY_A)):
                env.reset(0)
                with patch.object(env.env, 'is_key_pressed_repeat', side_effect=lambda key, chosen=key: key == chosen), \
                     patch.object(env.env, 'is_key_pressed_once', return_value=False):
                    action, reset = env.teleop_robot()
                self.assertFalse(reset)
                self.assertAlmostEqual(float(action[1]), sign * 0.0035, places=8)
                for _ in range(24):  # Same 84 mm path as the old 7 mm x 12 input.
                    env.step(action)
                    for _ in range(25):
                        env.step_env()
                released = env.env.get_p_body('tcp_link').copy()
                goal = env.p0.copy()
                minimum = 0
                for _ in range(60):
                    env.step(np.zeros(7))
                    for _ in range(25):
                        env.step_env()
                    minimum = min(minimum, sign * (env.env.get_p_body('tcp_link')[1] - released[1]))
                    np.testing.assert_allclose(env.p0, goal, atol=1e-10)
                self.assertLess(-minimum, 0.001)
                print('KEY_RELEASE_RESULT', {'direction': sign, 'back_mm': float(-minimum * 1000)}, flush=True)
        finally:
            env.action_type = 'joint_angle'

    def test_idle_holds_arm_and_accepts_gripper(self):
        env = self.env
        env.reset(0)
        env.action_type = 'eef_pose'
        try:
            self.assertEqual(env.env.viewer._title, 'PiperX - low-latency stop-hold')
            np.testing.assert_allclose(env.env.model.actuator_biasprm[:3, 2], [-8, -8, -8])
            for _ in range(10):
                env.step(np.array([0, 0.0035, 0, 0, 0, 0, 0]))
                for _ in range(25):
                    env.step_env()
            arm, position, rotation = env.q[:6].copy(), env.p0.copy(), env.R0.copy()
            with patch('mujoco_env.y_env.solve_ik', side_effect=AssertionError('Idle input must not solve IK')):
                for grip in (1., 0.):
                    for _ in range(30):
                        env.step(np.array([0, 0, 0, 0, 0, 0, grip]))
                        for _ in range(25):
                            env.step_env()
                        np.testing.assert_array_equal(env.q[:6], arm)
                        np.testing.assert_array_equal(env.p0, position)
                        np.testing.assert_array_equal(env.R0, rotation)
                        self.assertAlmostEqual(env.commanded_gripper(), grip)
            print('IDLE_HOLD_RESULT', 'arm and Cartesian goal unchanged; gripper accepted', flush=True)
        finally:
            env.action_type = 'joint_angle'

    def test_rotation_limit_keeps_tcp_position(self):
        env = self.env
        env.reset(0)
        env.action_type = 'eef_pose'
        target = env.p0.copy()
        initial = env.env.get_p_body('tcp_link').copy()
        limited_count = 0
        try:
            for _ in range(120):
                env.step(np.array([0, 0, 0, 0, 0, 0.03, 0]))
                limited_count += int(env.ik_target_limited)
                for _ in range(25):
                    env.step_env()
                np.testing.assert_allclose(env.p0, target, atol=1e-10)
            self.assertGreater(limited_count, 0)
            drift = np.linalg.norm(env.env.get_p_body('tcp_link') - initial)
            self.assertLess(drift, 0.005)
            before = env.q[:6].copy()
            for _ in range(5):
                env.step(np.array([0, 0, 0, 0, 0, -0.03, 0]))
                for _ in range(25):
                    env.step_env()
            self.assertGreater(np.linalg.norm(env.q[:6] - before), 0.03)
            print('ROTATION_LIMIT_RESULT', {'drift_mm': float(drift * 1000),
                                            'limited_frames': limited_count}, flush=True)
        finally:
            env.action_type = 'joint_angle'

    def test_teleop_workspace_and_delta_control(self):
        env = self.env
        env.reset(42)
        env.action_type = 'eef_pose'
        try:
            env.step(np.array([3., 0, 0, 0, 0, 0, 0]))
            self.assertTrue(env.ik_target_limited)
            self.assertLess(np.linalg.norm(env.p0), 2)
            env.action_type = 'delta_joint_angle'
            before = env.q[:6].copy()
            delta = np.array([0.001, 0, 0, 0, 0, 0, 0])
            env.step(delta)
            env.step(delta)
            self.assertAlmostEqual(env.q[0], before[0] + 0.002)
        finally:
            env.action_type = 'joint_angle'

    def test_ik_stall_keeps_best_unreachable_pose(self):
        import mujoco_env.ik as ik
        env = self.env
        env.reset(0)
        target = env.HOME_P + [0.25, 0, 0.10]
        kwargs = dict(env=env.env, joint_names_for_ik=env.joint_names,
                      body_name_trgt='tcp_link', q_init=env.q[:6].copy(),
                      p_trgt=target, R_trgt=env.HOME_R,
                      max_ik_tick=50, ik_eps=env.IK_DAMPING,
                      ik_err_th=env.IK_ERROR_THRESHOLD, verbose_warning=False)
        original = ik.get_dq_from_ik_info
        with patch.object(ik, 'get_dq_from_ik_info', wraps=original) as calls:
            baseline, _, _ = ik.solve_ik(**kwargs)
            full_count = calls.call_count
        with patch.object(ik, 'get_dq_from_ik_info', wraps=original) as calls:
            stopped, _, _ = ik.solve_ik(**kwargs, stall_iterations=6)
            early_count = calls.call_count

        def residual(q):
            env.env.store_state()
            try:
                env.env.forward(q=q, joint_names=env.joint_names, increase_tick=False)
                p, R = env.env.get_pR_body('tcp_link')
                return np.linalg.norm(np.r_[p-target, (R-env.HOME_R).ravel()])
            finally:
                env.env.restore_state()
        self.assertLess(early_count, full_count)
        self.assertLessEqual(residual(stopped), residual(baseline) + 0.001)
        limits = env.env.model.jnt_range[:6]
        self.assertTrue(np.all(stopped >= limits[:, 0]) and np.all(stopped <= limits[:, 1]))
        print('IK_STALL_RESULT', {'full_iterations': full_count, 'early_iterations': early_count}, flush=True)
        try:
            direct, _, _ = ik.solve_ik(**kwargs, stall_iterations=6, restore_state=False)
            np.testing.assert_allclose(env.env.get_qpos_joints(env.joint_names), direct, atol=1e-12)
        finally:
            env.reset(0)

    def test_optional_side_camera(self):
        env = self.env
        original = env.env.get_fixed_cam_rgb
        try:
            env.show_side_view = False
            with patch.object(env.env, 'get_fixed_cam_rgb', wraps=original) as capture:
                env.grab_image()
                self.assertEqual([call.args[0] if call.args else call.kwargs['cam_name'] for call in capture.call_args_list],
                                 ['agentview', 'egocentric'])
                self.assertIsNone(env.rgb_side)
            env.show_side_view = True
            env.grab_image()
            self.assertEqual(env.rgb_side.shape, (480, 640, 3))
        finally:
            env.show_side_view = True

    def test_batched_physics_matches_scalar_steps(self):
        env = self.env
        env.reset(42)
        env.action_type = 'joint_angle'
        env.step(np.r_[env.q[:6] + [0.01, 0, 0, 0, 0, 0], 0.0])
        initial_tick = env.env.tick
        initial_time = env.env.data.time
        for _ in range(25):
            env.step_env()
        expected_p, expected_v = env.env.data.qpos.copy(), env.env.data.qvel.copy()
        env.reset(42)
        env.step(np.r_[env.q[:6] + [0.01, 0, 0, 0, 0, 0], 0.0])
        env.step_env(nstep=25)
        np.testing.assert_allclose(env.env.data.qpos, expected_p, atol=1e-12)
        np.testing.assert_allclose(env.env.data.qvel, expected_v, atol=1e-12)
        self.assertEqual(env.env.tick, initial_tick + 25)
        self.assertAlmostEqual(env.env.data.time, initial_time + 0.05)

    def test_explicit_input_poll_preserves_space_edge(self):
        from mujoco_env.egl_viewer import EGLViewer, _GLFW_TO_XK
        import glfw
        viewer = object.__new__(EGLViewer)
        viewer.headless = True
        viewer._frames_shown = 0
        viewer._down = set()
        viewer._key_pressed_set = set()
        viewer._key_repeated_set = set()
        viewer._manual_input_poll = False
        viewer.is_alive = True
        viewer._keycodes = {glfw.KEY_SPACE: 1, glfw.KEY_D: 2}
        keymap = bytearray(32)
        keymap[0] = (1 << 1) | (1 << 2)
        viewer._xdisplay = type('FakeDisplay', (), {'query_keymap': lambda self: keymap})()
        viewer.poll_input()
        self.assertTrue(viewer._manual_input_poll)
        self.assertIn(glfw.KEY_SPACE, viewer._key_pressed_set)
        self.assertIn(glfw.KEY_D, viewer._key_repeated_set)
        viewer._key_pressed_set.discard(glfw.KEY_SPACE)
        viewer.poll_input()
        self.assertNotIn(glfw.KEY_SPACE, viewer._key_pressed_set)
        keymap[0] = 0
        viewer.poll_input()
        self.assertNotIn(glfw.KEY_D, viewer._key_repeated_set)

    def test_agentview_side_rear_camera(self):
        import mujoco
        env = self.env
        env.reset(0)
        model, data = env.env.model, env.env.data
        cid = model.camera('agentview').id
        position = np.array([-0.15, -0.70, 1.35])
        target = np.array([0.31, 0, 0.86])
        np.testing.assert_allclose(data.cam_xpos[cid], position, atol=1e-9)
        direction = target - position
        direction /= np.linalg.norm(direction)
        R = data.cam_xmat[cid].reshape(3, 3)
        np.testing.assert_allclose(-R[:, 2], direction, atol=1e-9)
        self.assertAlmostEqual(float(model.cam_fovy[cid]), 50)
        f = 240 / np.tan(np.deg2rad(model.cam_fovy[cid] / 2))
        # Full randomized task region plus a raised gripper fits in the frame.
        for x in (0.24, 0.40):
            for y in (-0.20, 0.20):
                for z in (0.80, 1.10):
                    p = (np.array([x,y,z]) - position) @ R
                    depth = -p[2]
                    self.assertGreater(depth, 0)
                    u, v = 320 + f*p[0]/depth, 240 - f*p[1]/depth
                    self.assertTrue(8 < u < 632 and 8 < v < 472, (x,y,z,u,v))

        def geoms_below(name):
            root = model.body(name).id
            bodies = []
            for body in range(model.nbody):
                parent = body
                while parent > 0 and parent != root:
                    parent = int(model.body_parentid[parent])
                if parent == root:
                    bodies.append(body)
            return np.flatnonzero(np.isin(model.geom_bodyid,bodies))
        mug = geoms_below('body_obj_apple')
        plate = geoms_below('body_obj_plate_11')
        robot = geoms_below('piper_x_base')
        renderer = env.env.viewer._camera_renderer(640,480)
        camera = env.env.viewer._fixed_camera('agentview')
        groups = model.geom_group.copy()
        opts = env.env.viewer.vopt
        group5 = int(opts.geomgroup[5])
        try:
            renderer.enable_segmentation_rendering()
            for seed in (0,42,7,3,11):
                env.reset(seed)
                renderer.update_scene(data,camera,scene_option=opts)
                visible = renderer.render()
                model.geom_group[robot] = 5
                opts.geomgroup[5] = 0
                renderer.update_scene(data,camera,scene_option=opts)
                no_robot = renderer.render()
                model.geom_group[:] = groups
                opts.geomgroup[5] = group5
                def count(seg,ids):
                    return np.count_nonzero((seg[:,:,1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:,:,0],ids))
                for label,ids in (('mug',mug),('plate',plate)):
                    actual, maximum = count(visible,ids), count(no_robot,ids)
                    self.assertGreater(actual, 1000, (seed,label,actual))
                    self.assertGreater(actual / max(1,maximum), 0.85, (seed,label,actual,maximum))
        finally:
            renderer.disable_segmentation_rendering()
            model.geom_group[:] = groups
            opts.geomgroup[5] = group5
        # OMY's shared table and front camera stay independent of Piper.
        omy = mujoco.MjModel.from_xml_path(str(tutorial.REPO / 'asset/example_scene_y.xml'))
        omy_data = mujoco.MjData(omy)
        mujoco.mj_forward(omy,omy_data)
        np.testing.assert_allclose(omy_data.cam_xpos[omy.camera('agentview').id],[0.8,0,1.2],atol=1e-9)
        self.assertEqual(model.cam_bodyid[model.camera('egocentric').id], model.body('camera_center').id)

    def test_home_gripper_points_down(self):
        import mujoco
        env = self.env
        for seed in (0, 42, 7):
            env.reset(seed)
            p, R = env.env.get_pR_body('tcp_link')
            np.testing.assert_allclose(R[:, 2], [0, 0, -1], atol=0.003)
            # Downward orientation plus the requested +90 degree world-Z heading.
            np.testing.assert_allclose(R, np.diag([-1., 1., -1.]), atol=1e-4)
            self.assertLess(np.linalg.norm(p - [0.3, 0, 0.95]), 0.003)
            limits = env.env.model.jnt_range[:6]
            q = env.q[:6]
            margin = np.min(np.minimum(q - limits[:, 0], limits[:, 1] - q))
            self.assertGreater(margin, np.deg2rad(5))
            # Check actual gripper mesh vertices, including the fingertips.
            lowest = float('inf')
            for name in ('gripper_base', 'gripper_link1', 'gripper_link2'):
                body = env.env.model.body(name).id
                for gid in np.flatnonzero(env.env.model.geom_bodyid == body):
                    if env.env.model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
                        continue
                    mesh = int(env.env.model.geom_dataid[gid])
                    first = int(env.env.model.mesh_vertadr[mesh])
                    count = int(env.env.model.mesh_vertnum[mesh])
                    local = env.env.model.mesh_vert[first:first+count]
                    world = local @ env.env.data.geom_xmat[gid].reshape(3, 3).T + env.env.data.geom_xpos[gid]
                    lowest = min(lowest, float(world[:, 2].min()))
            self.assertGreater(lowest - 0.8, 0.10)
            print('DOWNWARD_HOME', {'seed': seed, 'tcp': p.tolist(),
                                   'gripper_axis': R[:, 2].tolist(),
                                   'table_clearance_m': lowest - 0.8}, flush=True)
        # The XML home keyframe and application reset must use the same pose.
        model = mujoco.MjModel.from_xml_path(str(tutorial.REPO / 'asset/piper_x/piper_x.xml'))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.body('tcp_link').xmat.reshape(3, 3), np.diag([-1., 1., -1.]), atol=1e-4)

    def test_home_images_and_success(self):
        env = self.env
        env.reset(42)
        self.assertLess(np.linalg.norm(env.env.get_p_body('tcp_link') - env.HOME_P), 0.012)
        self.assertEqual(float(env.env.model.body('tcp_link').mass[0]), 0.0)
        self.assertEqual(float(env.env.model.body('camera_center').mass[0]), 0.0)
        agent, wrist = env.grab_image()
        for rgb in (agent, wrist):
            self.assertEqual(rgb.shape, (480, 640, 3))
            self.assertGreater(float(rgb.std()), 5)
        plate = np.array([0.35, 0.10, 0.807])
        env.set_obj_pose(plate + [0, 0, 0.25], plate)
        self.assertFalse(env.check_success(), 'Hovering over plate must not count as success')
        env.set_obj_pose(plate + [0, 0, 0.050], plate)
        for _ in range(500):
            env.step_env()
        self.assertTrue(env.check_success(), 'Settled apple on plate should pass')
        env.gripper_state = True
        env.step(np.r_[env.q[:6], 1])
        self.assertFalse(env.check_success(), 'Closed gripper must not count as success')

    def test_language_and_robot_mismatch(self):
        self.assertEqual(tutorial.dataset_robot('demo_data_example_v3'), 'omy')
        self.assertEqual(tutorial.camera_roles(['observation.images.wrist', 'observation.images.agent'], 'piper_x'),
                         {'observation.images.wrist': 'wrist', 'observation.images.agent': 'agent'})
        with self.assertRaisesRegex(ValueError, 'camera keys'):
            tutorial.camera_roles(['observation.image', 'observation.wrist_image'], 'piper_x')
        with self.assertRaisesRegex(ValueError, 'OMY only'):
            tutorial.make_env(robot='piper_x', language=True)
        with self.assertRaisesRegex(ValueError, 'does not match'):
            tutorial.dataset_robot('demo_data_example_v3', robot='piper_x')
        with self.assertRaisesRegex(ValueError, 'no integration.json'):
            tutorial.validate_checkpoint('/tmp/absent_piper_checkpoint', 'piper_x')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'integration.json').write_text(json.dumps(tutorial.integration_contract('omy')))
            with self.assertRaisesRegex(ValueError, 'differs'):
                tutorial.validate_checkpoint(path, 'piper_x')
            (path / 'meta').mkdir()
            info = json.loads(Path('demo_data_example_v3/meta/info.json').read_text())
            info.update(robot_type='piper_x', total_frames=0, total_episodes=0)
            (path / 'meta/info.json').write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, 'no saved episodes'):
                tutorial.dataset_robot(path)

    def test_collect_finalize_and_playback(self):
        """Drive real collector using scripted commands instead of a keyboard."""
        temp = tempfile.TemporaryDirectory(prefix='piper_dataset_test_')
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / 'dataset'
        make_env = tutorial.make_env

        def scripted_env(*args, **kwargs):
            env = make_env(*args, **kwargs)
            state = {'ticks': 0}

            def teleop():
                state['ticks'] += 1
                if state['ticks'] > 100:
                    raise AssertionError('Synthetic collector did not save the placed apple')
                if state['ticks'] == 2:
                    return np.zeros(7, dtype=np.float32), True
                if state['ticks'] == 4:
                    plate = np.array([0.35, 0.10, 0.807])
                    env.set_obj_pose(plate + [0, 0, 0.050], plate)
                return np.array([0.0001 if state['ticks'] in (1, 3) else 0, 0, 0, 0, 0, 0, 0], dtype=np.float32), False

            real_grab = env.grab_image
            real_state = env.get_ee_pose
            snapshot = {'pose': None}

            def grab():
                images = real_grab()
                snapshot['pose'] = real_state().copy()
                return images

            def observe():
                value = real_state()
                if snapshot['pose'] is not None:
                    np.testing.assert_allclose(value, snapshot['pose'], atol=1e-6,
                                               err_msg='Image and pre-action state must be aligned')
                return value

            env.teleop_robot = teleop
            env.grab_image = grab
            env.get_ee_pose = observe
            return env

        with patch.dict(os.environ, {'MUJOCO_HEADLESS': '0'}):
            # The viewer itself stays headless while the collector's keyboard guard
            # is bypassed for this test; no X11 server is needed.
            def factory(*a, **kw):
                with patch.dict(os.environ, {'MUJOCO_HEADLESS': '1'}):
                    return scripted_env(*a, **kw)
            with patch.object(tutorial, 'make_env', factory):
                tutorial.collect(root=root, episodes=1, robot='piper_x', seed=42)
        self.assertEqual(tutorial.dataset_robot(root), 'piper_x')
        info = json.loads((root / 'meta/info.json').read_text())
        self.assertEqual(info['total_episodes'], 1)
        self.assertGreater(info['total_frames'], 10)
        dataset = tutorial.open_dataset(tutorial.repo_id_for('piper_x'), root=root)
        frame = dataset[0]
        self.assertEqual(frame['task'], 'Put the apple on the plate')
        self.assertEqual(tuple(frame['action'].shape), (7,))
        self.assertTrue(np.isfinite(frame['action'].numpy()).all())
        tutorial.playback(root=root, max_frames=2)
        # Preserve only a deliberately labelled diagnostic copy for train/rollout.
        import shutil
        target = Path(os.environ.get('PIPER_SMOKE_ROOT', str(Path(tempfile.gettempdir()) / ('piper_smoke_' + __import__('uuid').uuid4().hex[:8]))))
        if target.exists():
            raise FileExistsError(target)
        shutil.copytree(root, target)
        (target / 'SYNTHETIC_SMOKE_DATA_ONLY.txt').write_text(
            'Scripted placement, used only to verify serialization/training/rollout. Not a human demonstration.\n')
        print('SYNTHETIC_DATASET', target, flush=True)


if __name__ == '__main__':
    unittest.main()

