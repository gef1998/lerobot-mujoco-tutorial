"""LeRobot v3 data collection, playback, ACT training and policy rollout.

Run commands from the tutorial root (or pass absolute dataset paths).
No automatic Hub uploads or destructive dataset overwrites.
"""
import os

# Render through the GPU (EGL) and display frames in an OpenCV window.  Remote
# desktops (xrdp, VNC, Xvfb) have no hardware OpenGL, so a GLFW/GLX window there
# falls back to Mesa llvmpipe at ~400 ms/frame.  This must be set before mujoco
# is imported.  Run with MUJOCO_GL=glfw to get the old window back.
os.environ.setdefault('MUJOCO_GL', 'egl')

# huggingface.co is unreachable from this machine, and the Hub client retries
# with backoff, adding ~85 s to every `import lerobot.datasets` before anything
# appears to happen.  Route to the HF mirror (also lets pi0/smolvla checkpoints
# download).  Override per-run with HF_HUB_OFFLINE=1 to skip the network
# entirely.  Must be set before the lerobot imports below.
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

# Imported before lerobot on purpose.  lerobot.datasets pulls in PyAV, and if
# PyAV's bundled FFmpeg libraries are loaded before OpenCV, the first
# cv2.namedWindow() call deadlocks inside the Qt X11 plugin (it never returns).
# Importing OpenCV first avoids the clash; the price is a few hundred ms of
# import time on startup.
import cv2  # noqa: F401

from pathlib import Path
import json
import time

import numpy as np
import torch

from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.configs import FeatureType
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act import ACTConfig, ACTPolicy
from lerobot.utils.feature_utils import dataset_to_policy_features

REPO = Path(__file__).resolve().parent
TASK = 'Put mug cup on the plate'
ROBOTS = ('omy', 'piper_x')          # robot= selects the arm (make_env / datasets)


def validate_robot(robot, language=False):
    if robot not in ROBOTS:
        raise ValueError(f'Unknown robot {robot!r}; choose from {ROBOTS}')
    if language and robot != 'omy':
        raise ValueError('The language task currently supports OMY only; PiperX uses the apple/plate task.')
    return robot


def repo_id_for(robot, language=False):
    validate_robot(robot, language)
    return 'local/omy_pnp_language' if language else f'local/{robot}_pnp'


def dataset_robot(root, robot=None, language=False):
    root = require_v3(root)
    info = json.loads((root / 'meta/info.json').read_text())
    actual = info.get('robot_type')
    validate_robot(actual, language)
    if robot is not None and robot != actual:
        raise ValueError(f'Dataset robot={actual!r} does not match requested robot={robot!r}')
    if info.get('total_frames', 0) < 1 or info.get('total_episodes', 0) < 1:
        raise ValueError(f'{root}: no saved episodes. Finish a successful demonstration first.')
    if actual == 'piper_x':
        contract_path = root / 'integration.json'
        if not contract_path.is_file() or json.loads(contract_path.read_text()) != integration_contract(actual, language):
            raise ValueError(f'{root}: dataset task or scene differs from this environment. '
                             'Collect a new apple/plate dataset with the current configuration.')
    expected = features(language)
    if actual == 'omy' and 'observation.image' in info['features']:
        expected = {({'observation.images.agent': 'observation.image',
                      'observation.images.wrist': 'observation.wrist_image'}.get(key, key)): value
                    for key, value in expected.items()}
    for key, spec in expected.items():
        got = info['features'].get(key, {})
        if tuple(got.get('shape', ())) != tuple(spec['shape']) or got.get('dtype') != spec['dtype']:
            raise ValueError(f'{root}: incompatible feature {key}: {got}')
    if not isinstance(info.get('fps'), (int, float)) or info['fps'] <= 0:
        raise ValueError(f'{root}: invalid FPS')
    return actual



def camera_roles(keys, robot):
    mapping = {'observation.images.agent': 'agent', 'observation.images.wrist': 'wrist'}
    if robot == 'omy':
        mapping.update({'observation.image': 'agent', 'observation.wrist_image': 'wrist'})
    if len(keys) != 2 or any(key not in mapping for key in keys) or {mapping[key] for key in keys} != {'agent', 'wrist'}:
        raise ValueError(f'Unsupported policy/dataset camera keys: {keys}')
    return {key: mapping[key] for key in keys}


def integration_contract(robot, language=False):
    import hashlib
    scene = 'example_scene_y2.xml' if language else ('example_scene_piper_x.xml' if robot == 'piper_x' else 'example_scene_y.xml')
    model = 'piper_x/piper_x.xml' if robot == 'piper_x' else None
    digest = hashlib.sha256((REPO / 'asset' / scene).read_bytes())
    if model:
        digest.update((REPO / 'asset' / model).read_bytes())
    if robot == 'piper_x':
        # Include the task model and its visual assets, not only the include line.
        for asset in ('piper_x/apple.xml', 'tabletop/mesh/ycb-apple.obj', 'tabletop/mesh/ycb-apple.png'):
            digest.update((REPO / 'asset' / asset).read_bytes())
    contract = {'version': 1, 'robot': robot, 'language': language,
            'state': 'joint_position_6_rad' if language else 'tcp_world_xyz_rpy_6',
            'action': 'absolute_joint_position_6_rad_and_gripper_0_open_1_closed',
            'images': ['observation.images.agent', 'observation.images.wrist'],
            'scene_sha256': digest.hexdigest()}
    if robot == 'piper_x':
        contract['task'] = 'apple_on_plate_v1'
    return contract


def validate_checkpoint(checkpoint, robot, language=False):
    path = Path(checkpoint) / 'integration.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != integration_contract(robot, language):
            raise ValueError('Checkpoint robot, observation/action contract, or scene differs from this environment. Use the matching dataset/model.')
    elif robot == 'piper_x':
        raise ValueError('PiperX checkpoint has no integration.json. Train with the updated train-act entry point to record its robot and action convention.')



def open_dataset(*args, **kwargs):
    # This tutorial uses image-in-parquet data; PyAV also supports video datasets
    # without requiring a matching libtorchcodec/FFmpeg combination.
    return LeRobotDataset(*args, video_backend='pyav', **kwargs)


def observation_image(rgb, size=(256, 256)):
    """Downscale a camera frame for the dataset / policy.

    cv2 takes ~1.8 ms for 640x480 -> 256x256 where PIL takes ~5 ms, and this
    runs on every teleop and every policy step.
    """
    return cv2.resize(np.asarray(rgb), size, interpolation=cv2.INTER_AREA)


def require_v3(root):
    root = Path(root).resolve()
    info_path = root / 'meta/info.json'
    if not info_path.is_file():
        raise FileNotFoundError(f'{root}: no meta/info.json. Collect a dataset first or provide --root.')
    info = json.loads(info_path.read_text())
    if info['codebase_version'] != 'v3.0':
        raise ValueError(f'{root}: expected v3.0, got {info["codebase_version"]}. Run convert_example.py first.')
    return root


def make_env(language=False, action_type='eef_pose', seed=0, robot='omy'):
    validate_robot(robot, language)
    if language:
        from mujoco_env.y_env2 import SimpleEnv2
        cls, scene = SimpleEnv2, 'example_scene_y2.xml'
    elif robot == 'piper_x':
        from mujoco_env.y_env_piper import PiperXEnv
        cls, scene = PiperXEnv, 'example_scene_piper_x.xml'
    elif robot == 'omy':
        from mujoco_env.y_env import SimpleEnv
        cls, scene = SimpleEnv, 'example_scene_y.xml'
    else:
        raise ValueError(f'unknown robot {robot!r}, expected one of {ROBOTS}')
    return cls(str(REPO / 'asset' / scene), action_type=action_type, seed=seed)


def features(language=False):
    return {
        'observation.images.agent': {'dtype': 'image', 'shape': (256, 256, 3), 'names': ['height', 'width', 'channels']},
        'observation.images.wrist': {'dtype': 'image', 'shape': (256, 256, 3), 'names': ['height', 'width', 'channels']},
        'observation.state': {'dtype': 'float32', 'shape': (6,), 'names': ['state']},
        'action': {'dtype': 'float32', 'shape': (7,), 'names': ['action']},
        'obj_init': {'dtype': 'float32', 'shape': (9 if language else 6,), 'names': ['obj_init']},
    }


def collect(root='demo_data', episodes=1, language=False, seed=0, robot='omy', translation_step=None, side_view=False, sync_preview=False):
    validate_robot(robot, language)
    if episodes < 1:
        raise ValueError('episodes must be positive')
    if translation_step is not None and language:
        raise ValueError('translation_step is supported by the non-language OMY/PiperX task only')
    if translation_step is not None and (not np.isfinite(translation_step) or translation_step <= 0):
        raise ValueError('translation_step must be a positive finite number of metres')
    if os.environ.get('MUJOCO_HEADLESS') == '1':
        raise ValueError('Keyboard collection requires a desktop; do not use --headless.')
    root = Path(root).resolve()
    if root.exists():
        raise FileExistsError(f'{root} already exists. Choose a NEW directory; existing data is never deleted.')
    env = make_env(language, seed=seed, robot=robot)
    if translation_step is not None:
        env.TELEOP_TRANSLATION_STEP = float(translation_step)
    env.show_side_view = bool(side_view)
    keyboard_step = getattr(env, 'TELEOP_TRANSLATION_STEP', 0.007)
    print(f'Translation step: {keyboard_step:g} m/tick '
          f'({20 * keyboard_step:g} m/s along one axis)', flush=True)
    if robot == 'piper_x':
        damping = (-env.env.model.actuator_biasprm[:3, 2]).tolist()
        print(f'PiperX low-latency stop-hold | arm damping={damping} | '
              f'IK tolerance={env.IK_ERROR_THRESHOLD:g}', flush=True)
        print(f'GPU renderer: {getattr(env.env.viewer, "gpu_renderer", "native OpenGL")}', flush=True)
    dataset = None
    image_executor = None
    try:
        viewer = env.env.viewer
        if not sync_preview and not language and not getattr(viewer, 'headless', True) and hasattr(viewer, 'enable_async_preview'):
            viewer.enable_async_preview()
            from concurrent.futures import ThreadPoolExecutor
            image_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dataset-image-resize')
            print('Async preview enabled | latest preview frame | ordered dataset images', flush=True)
        dataset = LeRobotDataset.create(repo_id=repo_id_for(robot, language),
            root=root, robot_type=robot, fps=20, features=features(language), use_videos=False, video_backend='pyav',
            image_writer_threads=4, image_writer_processes=0)
        (root / 'integration.json').write_text(json.dumps(integration_contract(robot, language), indent=2))
        recording, saved, success_frames = False, 0, 0
        # Cached camera frames are captured AFTER the previous physics interval.
        # At the next cycle no simulation step has occurred yet, so they are the
        # exact pre-action observation. Keep the dataset at 20 Hz.
        period = 1.0 / 20
        physics_steps = max(1, round(period / env.env.model.opt.timestep))
        agent, wrist = env.grab_image()
        def prepare_images(agent, wrist):
            return observation_image(agent), observation_image(wrist)
        def schedule_images(agent, wrist):
            if image_executor is None:
                return None
            # Raw captures are new, immutable arrays for this exact physical state.
            return image_executor.submit(prepare_images, agent, wrist)
        prepared = schedule_images(agent, wrist)
        next_tick = time.perf_counter()
        while env.env.is_viewer_alive() and saved < episodes:
            poll = getattr(env.env.viewer, 'poll_input', None)
            if poll is not None:
                poll()
            else:
                import glfw
                glfw.poll_events()
            if not env.env.is_viewer_alive():
                break
            success_frames = success_frames + 1 if recording and env.check_success() else 0
            if success_frames >= 10:
                dataset.save_episode()
                saved += 1
                print(f'Saved episode {saved}/{episodes}', flush=True)
                recording, success_frames = False, 0
                if saved >= episodes:
                    break
                env.reset()
                agent, wrist = env.grab_image()
                prepared = schedule_images(agent, wrist)
                next_tick = time.perf_counter()
                continue
            action, reset = env.teleop_robot()
            if reset:
                dataset.clear_episode_buffer()
                env.reset()
                agent, wrist = env.grab_image()
                prepared = schedule_images(agent, wrist)
                recording, success_frames = False, 0
                next_tick = time.perf_counter()
                print('Discarded current demonstration; scene reset.', flush=True)
                continue
            if not recording and np.any(action):
                print('Recording demonstration...', flush=True)
                recording = True
            state = env.get_joint_state()[:6] if language else env.get_ee_pose()
            env.step(action)
            gripper = env.commanded_gripper() if hasattr(env, 'commanded_gripper') else float(env.q[6])
            commanded = np.concatenate([env.q[:6], [gripper]]).astype(np.float32)
            if recording:
                record_agent, record_wrist = prepared.result() if prepared is not None else prepare_images(agent, wrist)
                dataset.add_frame({
                    'observation.images.agent': record_agent,
                    'observation.images.wrist': record_wrist,
                    'observation.state': np.asarray(state, dtype=np.float32),
                    'action': commanded,
                    'obj_init': np.asarray(env.obj_init_pose, dtype=np.float32),
                    'task': env.instruction if language else getattr(env, 'TASK_DESCRIPTION', TASK),
                })
            # Apply the new command BEFORE painting its result on screen.
            if language:
                for _ in range(physics_steps):
                    env.step_env()
            else:
                env.step_env(nstep=physics_steps)
            if getattr(viewer, '_async_preview', None) is not None:
                viewer.begin_async_frame()
            agent, wrist = env.grab_image()
            prepared = schedule_images(agent, wrist)
            if language:
                env.render(teleop=True, idx=saved)
            else:
                env.render(teleop=True)
            next_tick += period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()

    finally:
        try:
            if dataset is not None:
                # An interrupted, incomplete demonstration is deliberately discarded.
                if dataset.has_pending_frames():
                    dataset.clear_episode_buffer()
                dataset.finalize()
        finally:
            try:
                if image_executor is not None:
                    image_executor.shutdown(wait=True, cancel_futures=True)
            finally:
                env.env.close_viewer()
    return root


def playback(root='demo_data_example_v3', episode=0, language=False, max_frames=None, robot=None):
    robot = dataset_robot(root, robot, language)
    info = json.loads((Path(root) / 'meta/info.json').read_text())
    if not 0 <= episode < info['total_episodes']:
        raise ValueError(f'episode must be in [0, {info["total_episodes"]})')
    if max_frames is not None and max_frames < 1:
        raise ValueError('max_frames must be positive')
    dataset = open_dataset(repo_id_for(robot, language), root=require_v3(root), episodes=[episode])
    env = make_env(language, action_type='joint_angle', robot=robot)
    try:
        first = dataset[0]
        env.set_obj_pose(*np.asarray(first['obj_init']).reshape(-1, 3))
        keys = [k for k, v in dataset.meta.features.items() if v['dtype'] in ('image', 'video')]
        roles = camera_roles(keys, robot)
        by_role = {role: key for key, role in roles.items()}
        period = 1.0 / dataset.fps
        next_frame = time.perf_counter()
        for i in range(len(dataset) if max_frames is None else min(len(dataset), max_frames)):
            if not env.env.is_viewer_alive():
                break
            frame = dataset[i]
            env.step(frame['action'].numpy())
            for _ in range(max(1, round(1 / dataset.fps / env.env.model.opt.timestep))):
                env.step_env()
            def rgb(k):
                return (frame[k].permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)
            env.rgb_agent, env.rgb_ego = rgb(by_role['agent']), rgb(by_role['wrist'])
            env.rgb_side = env.rgb_agent
            env.render()
            next_frame += period
            delay = next_frame - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_frame = time.perf_counter()
    finally:
        env.env.close_viewer()


def train_act(root='demo_data_example_v3', output='ckpt/act_v3', steps=3000, batch_size=16,
              device='cuda', chunk_size=10, pretrained_backbone=True, num_workers=0, robot=None, seed=0):
    if steps < 1 or batch_size < 1:
        raise ValueError('steps and batch_size must be positive')
    root = require_v3(root)
    robot = dataset_robot(root, robot)
    saved_contract = root / 'integration.json'
    contract = integration_contract(robot)
    if saved_contract.exists() and json.loads(saved_contract.read_text()) != contract:
        raise ValueError('Dataset was collected with a different scene or action convention.')
    if chunk_size < 1 or num_workers < 0:
        raise ValueError('chunk_size must be positive and num_workers nonnegative')
    torch.manual_seed(seed)
    np.random.seed(seed)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'{output} already exists; select a new checkpoint directory')
    repo_id = repo_id_for(robot)
    meta = LeRobotDatasetMetadata(repo_id, root=root)
    ft = dataset_to_policy_features(meta.features)
    cfg = ACTConfig(input_features={k: v for k, v in ft.items() if k.startswith('observation.')},
        output_features={k: v for k, v in ft.items() if v.type is FeatureType.ACTION},
        chunk_size=chunk_size, n_action_steps=chunk_size, device=device,
        pretrained_backbone_weights='ResNet18_Weights.IMAGENET1K_V1' if pretrained_backbone else None,
        push_to_hub=False)
    dataset = open_dataset(repo_id, root=root,
        delta_timestamps={'action': [i / meta.fps for i in cfg.action_delta_indices]})
    if not len(dataset):
        raise ValueError('Empty dataset')
    loader = torch.utils.data.DataLoader(dataset, batch_size=min(batch_size, len(dataset)),
        shuffle=True, num_workers=num_workers, drop_last=False)
    policy = ACTPolicy(cfg).to(device).train()
    pre, post = make_pre_post_processors(cfg, dataset_stats=meta.stats)
    optimizer = cfg.get_optimizer_preset().build(policy.parameters())
    step, losses = 0, []
    while step < steps:
        for batch in loader:
            loss, _ = policy(pre(batch))
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at step {step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            losses.append(float(loss.detach()))
            print(f'step={step}/{steps} loss={losses[-1]:.6f}', flush=True)
            if step >= steps:
                break
    output.mkdir(parents=True)
    policy.save_pretrained(output)
    (output / 'integration.json').write_text(json.dumps(contract, indent=2))
    pre.save_pretrained(output)
    post.save_pretrained(output)
    # Reload saved weights AND normalization pipelines, and verify a real predicted action.
    loaded = ACTPolicy.from_pretrained(str(output)).to(device).eval()
    loaded_pre, loaded_post = make_pre_post_processors(loaded.config, pretrained_path=str(output))
    sample = next(iter(loader))
    with torch.inference_mode():
        action = loaded_post(loaded.select_action(loaded_pre(sample)))
    assert action.shape[-1] == 7 and torch.isfinite(action).all()
    report = {'steps': step, 'losses': losses, 'robot': robot, 'seed': seed,
              'total_episodes': meta.info['total_episodes'], 'total_frames': meta.info['total_frames'],
              'dataset_version': meta.info['codebase_version'],
              'dataset_root': str(root), 'checkpoint': str(output), 'reloaded_action_shape': list(action.shape)}
    (output / 'training_report.json').write_text(json.dumps(report, indent=2))
    return report


def _lerobot_rollout_policy(checkpoint, policy_type, device, robot):
    if policy_type == 'act':
        cls = ACTPolicy
    elif policy_type == 'pi0':
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy as cls
    elif policy_type == 'smolvla':
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as cls
    else:
        raise ValueError(policy_type)
    saved_type = json.loads((Path(checkpoint) / 'config.json').read_text())['type']
    if saved_type != policy_type:
        raise ValueError(f'Checkpoint policy type is {saved_type!r}; use --policy-type {saved_type}')
    print(f'Loading {policy_type} checkpoint: {checkpoint}', flush=True)
    if policy_type == 'pi0':
        # This LeRobot version can return a randomly initialized PI0 model when
        # loading fails. Require its strict loading confirmation before rollout.
        from contextlib import redirect_stdout
        from io import StringIO
        messages = StringIO()
        try:
            with redirect_stdout(messages):
                model = cls.from_pretrained(str(checkpoint), strict=True).to(device).eval()
        finally:
            print(messages.getvalue(), end='', flush=True)
        if 'All keys loaded successfully!' not in messages.getvalue():
            raise RuntimeError('PI0 weights did not load completely; refusing to run.')
    else:
        model = cls.from_pretrained(str(checkpoint)).to(device).eval()
    model.config.device = device
    pre, post = make_pre_post_processors(model.config, pretrained_path=str(checkpoint),
        preprocessor_overrides={'device_processor': {'device': device}})
    image_keys = list(model.config.image_features)
    roles = camera_roles(image_keys, robot)
    if tuple(model.config.output_features['action'].shape) != (7,):
        raise ValueError('Policy action must have shape (7,)')
    if tuple(model.config.input_features['observation.state'].shape) != (6,):
        raise ValueError('Policy observation.state must have shape (6,)')
    def select_action(agent, wrist, state, task):
        frame = {'observation.state': torch.as_tensor(state, dtype=torch.float32).unsqueeze(0), 'task': [task]}
        cameras = {'agent': agent, 'wrist': wrist}
        for key in image_keys:
            frame[key] = torch.from_numpy(cameras[roles[key]]).permute(2, 0, 1).float().div(255).unsqueeze(0)
        with torch.inference_mode():
            return post(model.select_action(pre(frame)))[0].cpu().numpy()

    return select_action, model.reset


def rollout(checkpoint, root='demo_data_example_v3', language=False, steps=200,
            device='cuda', policy_type='act', robot=None, seed=0, openpi_port=8000,
            openpi_execute_steps=None):
    from contextlib import nullcontext

    robot = dataset_robot(root, robot, language)
    if steps < 1:
        raise ValueError('steps must be positive')
    fps = json.loads((Path(root) / 'meta/info.json').read_text())['fps']
    if policy_type == 'openpi':
        if robot != 'piper_x' or language:
            raise ValueError('The current OpenPI configuration is for the PiperX apple task.')
        from openpi_rollout import ACTION_HORIZON, DEFAULT_EXECUTE_STEPS, piperx_openpi_policy

        execute_steps = DEFAULT_EXECUTE_STEPS if openpi_execute_steps is None else openpi_execute_steps
        print(f'OpenPI rollout: execute {execute_steps} of {ACTION_HORIZON} predicted steps per request.', flush=True)
        policy = piperx_openpi_policy(checkpoint, integration_contract(robot), openpi_port, execute_steps)
    else:
        validate_checkpoint(checkpoint, robot, language)
        select_action, reset = _lerobot_rollout_policy(checkpoint, policy_type, device, robot)
        reset()
        policy = nullcontext(select_action)
    with policy as select_action:
        result = _run_rollout(select_action, policy_type, robot, language, fps, steps, seed)
    if policy_type == 'openpi':
        result['openpi_execute_steps'] = execute_steps
    return result


def _run_rollout(select_action, policy_type, robot, language, fps, steps, seed):
    env = make_env(language, action_type='joint_angle', robot=robot, seed=seed)
    try:
        task = env.instruction if language else getattr(env, 'TASK_DESCRIPTION', TASK)
        print(f'Rollout task: {task}', flush=True)
        period = 1.0 / fps
        executed, successes = 0, 0
        placed = False
        select_times = []
        apple_id = env.env.model.body(env.OBJECT_BODY).id if robot == 'piper_x' else None
        initial_apple_z = float(env.env.data.xipos[apple_id, 2]) if apple_id is not None else None
        max_apple_lift = 0.0
        next_tick = time.perf_counter()
        for _ in range(steps):
            if not env.env.is_viewer_alive():
                break
            agent, wrist = env.grab_image()
            state = env.get_joint_state()[:6] if language else env.get_ee_pose()
            start = time.perf_counter()
            action = select_action(observation_image(agent), observation_image(wrist), state, task)
            select_times.append(time.perf_counter() - start)
            env.step(action)
            for _ in range(max(1, round(period / env.env.model.opt.timestep))):
                env.step_env()
            env.render()
            executed += 1
            successes = successes + 1 if env.check_success() else 0
            placed |= successes >= 10
            if apple_id is not None:
                max_apple_lift = max(max_apple_lift, float(env.env.data.xipos[apple_id, 2]) - initial_apple_z)
            next_tick += period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()
    finally:
        env.env.close_viewer()

    result = {'robot': robot, 'policy_type': policy_type, 'task': task, 'steps_executed': executed, 'success': successes >= 10}
    if robot == 'piper_x':
        result.update(seed=seed, placed_during_rollout=placed, max_apple_lift_m=max_apple_lift)
        if select_times:
            result['action_selection_p95_ms'] = float(np.percentile(select_times, 95) * 1000)
    return result
