"""Real simulated apple pick/place check; produces no training demonstrations."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('MUJOCO_HEADLESS', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from tutorial_v3 import make_env
from mujoco_env.transforms import rpy2r


def verify_place(env):
    orientation = rpy2r(np.deg2rad([180, 0, 90]))

    def move(position, closed, duration=1.0):
        start = env.q.copy()
        env.action_type = 'eef_pose'
        env.R0 = orientation.copy()
        env.step(np.r_[np.asarray(position)-env.p0, np.zeros(3), closed])
        target = env.q.copy()
        for index in range(1, 41):
            t = index / 40
            t = t*t*(3-2*t)
            env.q = start + t*(target-start)
            env.step_env(nstep=max(1, round(duration / 40 / env.env.model.opt.timestep)))
        env.q = target
        env.step_env(nstep=250)

    apple, plate = (p.copy() for p in env.get_obj_pose())
    move(apple + [0, 0, .14], 0)
    move(apple + [0, 0, .035], 0)
    move(apple + [0, 0, .035], 1, .8)
    move(apple + [0, 0, .18], 1, 1.5)
    lift = float(env.env.get_p_body(env.OBJECT_BODY)[2] - apple[2])
    move([plate[0], plate[1], .97], 1, 1.5)
    move(plate + [0, 0, .048], 1, 1.2)
    move(plate + [0, 0, .048], 0)
    move([.30, 0, .97], 0, 1.5)
    env.step_env(nstep=1000)
    stable_frames = 0
    for _ in range(10):
        stable_frames += int(env.check_success())
        env.step_env(nstep=25)
    return {'lift_m': lift, 'stable_success_frames': stable_frames,
            'passed': bool(lift > .08 and stable_frames == 10)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 42, 7])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    env = make_env(robot='piper_x', seed=args.seeds[0])
    try:
        results = []
        for seed in args.seeds:
            env.reset(seed)
            result = {'seed': seed, **verify_place(env)}
            results.append(result)
            print('APPLE_PLACE_RESULT', json.dumps(result), flush=True)
        if args.output:
            args.output.write_text(json.dumps(results, indent=2) + '\n')
        if not all(result['passed'] for result in results):
            raise AssertionError('Apple pick/place check failed')
    finally:
        env.env.close_viewer()


if __name__ == '__main__':
    main()
