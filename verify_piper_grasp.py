"""Deterministic MuJoCo grasp regression; does not collect training data.

MUJOCO_HEADLESS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1 python verify_piper_grasp.py --seeds 0 42
Uses smooth joint interpolation and verifies that the apple actually remains lifted.
"""
import argparse
import json
import os
import numpy as np

os.environ.setdefault('MUJOCO_GL', 'egl')


def scripted_grasp(env):
    from mujoco_env.transforms import rpy2r
    orientation = rpy2r(np.deg2rad([180, 0, 90]))
    object_start = env.env.get_p_body(env.OBJECT_BODY).copy()

    def move(position, closed, duration=1.0):
        start = env.q.copy()
        env.action_type = 'eef_pose'
        translation = np.array(position, dtype=float) - env.p0
        env.R0 = orientation.copy()
        env.step(np.r_[translation, np.zeros(3), closed])
        target = env.q.copy()
        # Keep velocity low at contact; an instantaneous distant joint command
        # can hit the apple before the gripper reaches the intended pose.
        for index in range(1, 41):
            fraction = index / 40
            fraction = fraction * fraction * (3 - 2 * fraction)
            env.q = start + fraction * (target - start)
            for _ in range(max(1, round(duration / 40 / env.env.model.opt.timestep))):
                env.step_env()
        env.q = target
        for _ in range(250):
            env.step_env()

    move(object_start + [0, 0, 0.12], 0)
    move(object_start + [0, 0, 0.035], 0)
    move(object_start + [0, 0, 0.035], 1, duration=0.8)
    before_lift = env.env.get_p_body(env.OBJECT_BODY).copy()
    move(object_start + [0, 0, 0.18], 1, duration=1.5)
    object_end = env.env.get_p_body(env.OBJECT_BODY).copy()
    tcp = env.env.get_p_body('tcp_link').copy()
    lift = float(object_end[2] - before_lift[2])
    offset = float(np.linalg.norm(object_end[:2] - tcp[:2]))
    result = {'lift_m': lift, 'object_tcp_xy_distance_m': offset,
              'passed': lift > 0.08 and offset < 0.06}
    if not result['passed']:
        raise AssertionError(f'Apple was not stably lifted: {result}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    args = parser.parse_args()
    from tutorial_v3 import make_env
    env = make_env(robot='piper_x', seed=args.seeds[0])
    try:
        results = []
        for seed in args.seeds:
            env.reset(seed)
            result = scripted_grasp(env)
            results.append({'seed': seed, **result})
        print(json.dumps(results, indent=2))
    finally:
        env.env.close_viewer()


if __name__ == '__main__':
    main()

