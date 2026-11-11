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
    info = json.loads((root / 'meta/info.json').read_text())
    if info['codebase_version'] != 'v3.0':
        raise ValueError(f'{root}: expected v3.0, got {info["codebase_version"]}. Run convert_example.py first.')
    return root


def make_env(language=False, action_type='eef_pose', seed=0):
    if language:
        from mujoco_env.y_env2 import SimpleEnv2
        cls, scene = SimpleEnv2, 'example_scene_y2.xml'
    else:
        from mujoco_env.y_env import SimpleEnv
        cls, scene = SimpleEnv, 'example_scene_y.xml'
    return cls(str(REPO / 'asset' / scene), action_type=action_type, seed=seed)


def features(language=False):
    return {
        'observation.images.agent': {'dtype': 'image', 'shape': (256, 256, 3), 'names': ['height', 'width', 'channels']},
        'observation.images.wrist': {'dtype': 'image', 'shape': (256, 256, 3), 'names': ['height', 'width', 'channels']},
        'observation.state': {'dtype': 'float32', 'shape': (6,), 'names': ['state']},
        'action': {'dtype': 'float32', 'shape': (7,), 'names': ['action']},
        'obj_init': {'dtype': 'float32', 'shape': (9 if language else 6,), 'names': ['obj_init']},
    }


def collect(root='demo_data', episodes=1, language=False, seed=0):
    root = Path(root).resolve()
    if root.exists():
        raise FileExistsError(f'{root} already exists. Choose a NEW directory; existing data is never deleted.')
    env = make_env(language, seed=seed)
    dataset = None
    try:
        dataset = LeRobotDataset.create(repo_id='local/omy_pnp_language' if language else 'local/omy_pnp',
            root=root, robot_type='omy', fps=20, features=features(language), use_videos=False, video_backend='pyav',
            image_writer_threads=4, image_writer_processes=0)
        recording, saved = False, 0
        # Control runs at 20 Hz of *simulation* time (every 25 physics steps).
        # Pace it against the wall clock too, otherwise a fast GPU renders and
        # advances the simulation many times faster than real time.
        period = 1.0 / 20
        next_tick = time.perf_counter()
        while env.env.is_viewer_alive() and saved < episodes:
            env.step_env()
            if not env.env.loop_every(HZ=20):
                continue
            if recording and env.check_success():
                dataset.save_episode()
                saved += 1
                recording = False
                env.reset(seed=seed)
                if saved >= episodes:
                    break
            action, reset = env.teleop_robot()
            if reset:
                dataset.clear_episode_buffer()
                env.reset(seed=seed)
                recording = False
            recording = recording or bool(np.any(action))
            agent, wrist = env.grab_image()
            state = env.get_joint_state()[:6] if language else env.get_ee_pose()
            target = env.step(action)
            # Save the commanded six joints and the gripper command, not a duplicate of joint 6.
            commanded = np.concatenate([env.q[:6], [env.q[6]]]).astype(np.float32)
            if recording:
                dataset.add_frame({
                    'observation.images.agent': observation_image(agent),
                    'observation.images.wrist': observation_image(wrist),
                    'observation.state': np.asarray(state, dtype=np.float32),
                    'action': commanded,
                    'obj_init': np.asarray(env.obj_init_pose, dtype=np.float32),
                    'task': env.instruction if language else TASK,
                })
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
        if dataset is not None:
            # An interrupted, incomplete demonstration is deliberately discarded.
            if dataset.has_pending_frames():
                dataset.clear_episode_buffer()
            dataset.finalize()
        env.env.close_viewer()
    return root


def playback(root='demo_data_example_v3', episode=0, language=False, max_frames=None):
    dataset = open_dataset('local/omy_pnp', root=require_v3(root), episodes=[episode])
    env = make_env(language, action_type='joint_angle')
    try:
        first = dataset[0]
        env.set_obj_pose(*np.asarray(first['obj_init']).reshape(-1, 3))
        keys = [k for k, v in dataset.meta.features.items() if v['dtype'] in ('image', 'video')]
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
            env.rgb_agent, env.rgb_ego = rgb(keys[0]), rgb(keys[1])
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
              device='cuda', chunk_size=10, pretrained_backbone=True, num_workers=0):
    if steps < 1 or batch_size < 1:
        raise ValueError('steps and batch_size must be positive')
    root = require_v3(root)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'{output} already exists; select a new checkpoint directory')
    meta = LeRobotDatasetMetadata('local/omy_pnp', root=root)
    ft = dataset_to_policy_features(meta.features)
    cfg = ACTConfig(input_features={k: v for k, v in ft.items() if k.startswith('observation.')},
        output_features={k: v for k, v in ft.items() if v.type is FeatureType.ACTION},
        chunk_size=chunk_size, n_action_steps=chunk_size, device=device,
        pretrained_backbone_weights='ResNet18_Weights.IMAGENET1K_V1' if pretrained_backbone else None,
        push_to_hub=False)
    dataset = open_dataset('local/omy_pnp', root=root,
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
    pre.save_pretrained(output)
    post.save_pretrained(output)
    # Reload saved weights AND normalization pipelines, and verify a real predicted action.
    loaded = ACTPolicy.from_pretrained(str(output)).to(device).eval()
    loaded_pre, loaded_post = make_pre_post_processors(loaded.config, pretrained_path=str(output))
    sample = next(iter(loader))
    with torch.inference_mode():
        action = loaded_post(loaded.select_action(loaded_pre(sample)))
    assert action.shape[-1] == 7 and torch.isfinite(action).all()
    report = {'steps': step, 'losses': losses, 'dataset_version': meta.info['codebase_version'],
              'dataset_root': str(root), 'checkpoint': str(output), 'reloaded_action_shape': list(action.shape)}
    (output / 'training_report.json').write_text(json.dumps(report, indent=2))
    return report


def rollout(checkpoint, root='demo_data_example_v3', language=False, steps=200, device='cuda', policy_type='act'):
    require_v3(root)
    if policy_type == 'act':
        cls = ACTPolicy
    elif policy_type == 'pi0':
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy as cls
    elif policy_type == 'smolvla':
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as cls
    else:
        raise ValueError(policy_type)
    model = cls.from_pretrained(str(checkpoint)).to(device).eval()
    model.config.device = device
    pre, post = make_pre_post_processors(model.config, pretrained_path=str(checkpoint),
        preprocessor_overrides={'device_processor': {'device': device}})
    env = make_env(language, action_type='joint_angle')
    image_keys = list(model.config.image_features)
    try:
        model.reset()
        period = 0.05
        next_tick = time.perf_counter()
        for _ in range(steps):
            if not env.env.is_viewer_alive():
                break
            agent, wrist = env.grab_image()
            state = env.get_joint_state()[:6] if language else env.get_ee_pose()
            frame = {'observation.state': torch.as_tensor(state, dtype=torch.float32).unsqueeze(0),
                     'task': [env.instruction if language else TASK]}
            for k, rgb in zip(image_keys, [agent, wrist], strict=False):
                frame[k] = torch.from_numpy(observation_image(rgb)).permute(2, 0, 1).float().div(255).unsqueeze(0)
            with torch.inference_mode():
                action = post(model.select_action(pre(frame)))[0].cpu().numpy()
            env.step(action)
            for _ in range(max(1, round(0.05 / env.env.model.opt.timestep))):
                env.step_env()
            env.render()
            next_tick += period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()
    finally:
        env.env.close_viewer()
