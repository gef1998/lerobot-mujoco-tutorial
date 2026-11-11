# LeRobot v3 migration

## Reuse of the existing workspace

This tutorial now targets the **existing** editable installation:

- Source: `/data/amax/lerobot_ws/lerobot`
- Version: **0.6.1**
- Commit: `7e241bd630a3719a56157a497ce5d08f244784f1`
- Environment: `/data/amax/lerobot_ws/env` (Python 3.12 / Torch 2.11)
- Dataset format: **v3.0**, enforced before training and playback

The existing source tree's two uncommitted files were not modified. Do not pull/reset it just to run this tutorial. This migration does not use the unfinished legacy Python 3.10 environment.

```bash
source /data/amax/lerobot-mujoco-deploy/activate.sh
```

## 1. Convert bundled data without touching the original

```bash
python convert_example.py
```

Creates `demo_data_example_v3` using LeRobot's official v2.1 → v3.0 converter, with uploads disabled. Both the bundled original and the converter's `_old` backup are retained. The converter changes the actual parquet layout and metadata, not just a version string.

## 2. Collect new v3 demonstrations

Run on a working graphical desktop (Xvfb is only for automated checks):

```bash
python tutorial_cli.py collect --root demo_data --episodes 5
python tutorial_cli.py collect --root demo_data_language --episodes 20 --language
```

A new dataset path is required; nothing is automatically deleted or overwritten. Images are stored in parquet (`use_videos=False`), which is a valid v3 dataset and avoids lossy video encoding. Frames include `task`, and `finalize()` flushes v3 metadata. Camera keys for newly collected data are `observation.images.agent` and `observation.images.wrist`. Converted examples keep their original camera keys; training discovers those from metadata.

WASD: XY, R/F: Z, Q/E and arrows: orientation, space: gripper, Z: discard/reset. Only successful episodes are saved. Closing the window discards the unfinished episode, then finalizes saved data.

## 3. Replay

```bash
python tutorial_cli.py playback --root demo_data_example_v3
python tutorial_cli.py playback --root demo_data_language --language
```

Uses episode selection rather than the removed `episode_data_index` attribute.

## 4. ACT training, saving and reload verification

```bash
python tutorial_cli.py train-act --root demo_data_example_v3 \
  --output ckpt/act_v3 --steps 3000 --batch-size 16
```

For offline smoke verification (random backbone, NOT a trained manipulation policy):

```bash
python tutorial_cli.py train-act --root demo_data_example_v3 \
  --output ckpt/act_v3_smoke --steps 3 --batch-size 2 --no-pretrained-backbone
```

The tutorial trainer builds delta timestamps, applies the current policy preprocessor, computes gradients and updates weights, saves policy + preprocessing + postprocessing, then reloads them and checks denormalized actions. `training_report.json` records losses and reload shape. Existing checkpoint output directories are rejected. This compact educational loop does not implement optimizer resume; use the official trainer below for resumable production runs.

```bash
python tutorial_cli.py rollout --checkpoint ckpt/act_v3 --root demo_data_example_v3
```

A few smoke steps do not establish pick-and-place success. The bundled dataset has only one short episode; collect varied demonstrations for a useful model.

## Rendering on remote desktops (xrdp, VNC, Xvfb)

A GLFW window draws through the X server's OpenGL. Remote desktops have no hardware OpenGL (Mesa reports `llvmpipe`), so every frame is rendered in software: a 1400x1000 frame took ~440 ms and a teleop tick ~1.7 s (0.6 Hz) on the 3x RTX 4090 machine. The GPUs are display-disabled there, so no X session can use them through GLX.

`tutorial_v3.py` therefore sets `MUJOCO_GL=egl` (before MuJoCo is imported). MuJoCo then renders offscreen on the GPU via the EGL *device* platform and the finished RGB image is shown in an OpenCV window; the keyboard is read from X11 directly (`XQueryKeymap`), so keys do not need window focus. Measured on the same machine over xrdp: rendering + 3 camera captures + dataset write take ~50–60 ms per control tick, i.e. the loop runs at 18–20 Hz instead of ~0.6 Hz. Startup grows by a few seconds because two EGL contexts are created.

- Set `MUJOCO_GL=glfw` to get the original GLFW window back (useful on a machine with a real GPU display).
- Requires `opencv-python` and `python-xlib` (both in `requirements.txt`) and a reachable `DISPLAY`.
- Key state is read from the X server globally: while the teleop window is open, typing in another window also drives the robot. Keep the focus away from text fields while teleoperating.
- OpenCV must be imported before `lerobot.datasets` (which loads PyAV's bundled FFmpeg). `tutorial_v3.py` imports `cv2` first; a script that imports `lerobot.datasets` first and only later creates an OpenCV window will deadlock in `cv2.namedWindow`. Import `tutorial_v3` (or `cv2`) first.

## 5. PI0 / SmolVLA training

`train_model.py` now delegates to **the current official LeRobot trainer**, rather than maintaining an old copied training loop.

```bash
python train_model.py --config_path smolvla_omy.yaml
python train_model.py --config_path pi0_omy.yaml
```

These configs use language-conditioned v3 data, disable automatic uploads/W&B, and initialize current base models. They require the corresponding extras (`smolvla` or `pi`) of the **same LeRobot revision**, access to base weights/tokenizers (and acceptance of any license), enough GPU memory, and actual language demonstrations. Large-model training and legacy VLA checkpoint conversion are not established by the ACT smoke test. Old 2025 tutorial VLA checkpoints without the new processor assets are not drop-in replacements. PI0/SmolVLA notebooks load newly trained checkpoints and their saved processors.

## Notebook use

```bash
jupyter lab --ip=127.0.0.1 --no-browser
```

Choose **LeRobot v3 (Python 3.12)**. All eight notebooks call the shared `tutorial_v3.py`; old output cells were removed. Notebook backups are outside the repository in `/data/amax/lerobot-mujoco-deploy/notebooks-v21-backup`. GUI windows still require a desktop; Jupyter alone does not stream MuJoCo into the browser.
