#!/usr/bin/env bash
set -euo pipefail
cd /home/amax/lerobot-mujoco-tutorial
export CUDA_VISIBLE_DEVICES="${PIPER_PI0_GPU:-1}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
export MUJOCO_GL=egl
run_root=/data/amax/lerobot_ws/pi0_piper_x_20261121
steps=30000
save_freq=5000
log_freq=20
output="$run_root/train_run01"
job_name=pi0_piper_x_100ep_run01
if [[ "${1:-}" == "--smoke" ]]; then
  steps=3
  save_freq=3
  log_freq=1
  output="$run_root/PIPELINE_CHECK_ONLY"
  job_name=pi0_pipeline_check_only
  shift
fi
exec /home/amax/.conda/envs/lerobot-v3/bin/python -u train_pi0_piper.py \
  --dataset.repo_id=local/piper_x_pnp \
  --dataset.root=/home/amax/lerobot-mujoco-tutorial/demo_data_piper_x_100ep \
  --dataset.use_imagenet_stats=false \
  --dataset.video_backend=pyav \
  --policy.path="$run_root/base_piper" \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.push_to_hub=false \
  --policy.train_expert_only=true \
  --policy.freeze_vision_encoder=true \
  --policy.gradient_checkpointing=true \
  --policy.compile_model=false \
  --policy.use_relative_actions=false \
  --policy.chunk_size=50 \
  --policy.n_action_steps=5 \
  --batch_size=8 --num_workers=4 \
  --steps="$steps" --save_freq="$save_freq" --log_freq="$log_freq" \
  --env_eval_freq=0 --wandb.enable=false --seed=42 \
  --output_dir="$output" --job_name="$job_name" \
  "$@"
