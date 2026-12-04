"""Unified local MuJoCo pipeline. Run --help without importing torch."""
import argparse
import os


def main():
    p = argparse.ArgumentParser(description='LeRobot v3 MuJoCo tutorial')
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--episodes', type=int, default=1)
    c.add_argument('--translation-step', type=float,
                   help='Keyboard translation increment in metres per 20 Hz tick (PiperX default: 0.0035).')
    c.add_argument('--language', action='store_true')
    c.add_argument('--sync-preview', action='store_true', help='Use the synchronous image/preview path for troubleshooting.')
    c.add_argument('--side-view', action='store_true', help='Also render the optional side camera (uses more GPU time).')
    r = sub.add_parser('playback')
    r.add_argument('--episode', type=int, default=0)
    r.add_argument('--language', action='store_true')
    r.add_argument('--max-frames', type=int)
    t = sub.add_parser('train-act')
    t.add_argument('--output')
    t.add_argument('--steps', type=int, default=3000)
    t.add_argument('--batch-size', type=int, default=16)
    t.add_argument('--device', default='cuda')
    t.add_argument('--chunk-size', type=int, default=10)
    t.add_argument('--no-pretrained-backbone', action='store_true')
    t.add_argument('--num-workers', type=int, default=0)
    d = sub.add_parser('rollout')
    d.add_argument('--checkpoint', required=True)
    d.add_argument('--language', action='store_true')
    d.add_argument('--steps', type=int, default=200)
    d.add_argument('--device', default='cuda')
    d.add_argument('--policy-type', choices=['act', 'pi0', 'smolvla', 'openpi'], default='act')
    d.add_argument('--openpi-port', type=int, default=8000)
    d.add_argument('--openpi-execute-steps', type=int,
                   help='OpenPI actions to execute before requesting a new chunk (1 to 50, default: 10).')
    for parser in (c, r, t, d):
        parser.add_argument('--robot', choices=['omy', 'piper_x'],
                            help='Inference commands infer the robot from --root metadata; collect defaults to piper_x.')
        parser.add_argument('--root', help='Dataset directory; defaults to demo_data_piper_x (OMY: demo_data_example_v3).')
        if parser is not r:
            parser.add_argument('--seed', type=int, default=0)
        if parser in (r, d):
            parser.add_argument('--headless', action='store_true', help='EGL rendering without a desktop or keyboard.')
    a = vars(p.parse_args())
    command = a.pop('command')
    if command == 'rollout' and a['openpi_execute_steps'] is not None and a['policy_type'] != 'openpi':
        d.error('--openpi-execute-steps requires --policy-type openpi')
    if a.pop('headless', False):
        os.environ['MUJOCO_GL'] = 'egl'
        os.environ['MUJOCO_HEADLESS'] = '1'
    if command == 'collect':
        a['robot'] = a['robot'] or ('omy' if a['language'] else 'piper_x')
    default_robot = a['robot'] or ('omy' if a.get('language') else 'piper_x')
    if a['root'] is None:
        a['root'] = 'demo_data_piper_x' if default_robot == 'piper_x' else (
            'demo_data_omy' if command == 'collect' else 'demo_data_example_v3')
    if command == 'train-act':
        a['pretrained_backbone'] = not a.pop('no_pretrained_backbone')
    from tutorial_v3 import collect, playback, train_act, rollout, dataset_robot
    if command == 'train-act' and a['output'] is None:
        a['output'] = f"ckpt/act_{dataset_robot(a['root'], a['robot'])}"
    result = {'collect': collect, 'playback': playback, 'train-act': train_act, 'rollout': rollout}[command](**a)
    print(result)


if __name__ == '__main__':
    main()
