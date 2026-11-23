# PiperX π0 微调

使用 `demo_data_piper_x_100ep` 的 100 段演示（34,908 帧），从公开的 `lerobot/pi0_base` 微调。训练入口为 `train_pi0_piper.sh`，调用当前环境中的官方 LeRobot trainer。

## 当前配置

- GPU：物理 GPU 1，通过 `CUDA_VISIBLE_DEVICES=1` 指定。
- 30,000 次优化更新，batch size 8，4 个数据加载进程，seed 42。
- bfloat16；冻结视觉语言主干，训练动作专家和投影层；启用梯度检查点。
- 输入：agent / wrist 两路图像，TCP 世界坐标 xyz + Euler RPY（6 维），任务文本 `Put the apple on the plate`。
- 输出：6 个绝对关节角（弧度）和夹爪闭合比例（0 张开、1 闭合）。不使用相对动作，因为当前 TCP 状态与关节动作不是同一种坐标表示。
- 预测动作长度 50，推理执行长度 5。图像由模型按 π0 配置处理至 224×224，原始数据不修改。
- 每 5,000 步及最终保存模型、处理器、优化器和随机数状态；不上传 Hub，不启用 W&B。

## 运行目录与查看进度

权重、验证记录、训练输出均位于 `/data/amax/lerobot_ws/pi0_piper_x_20261121`。

```bash
tail -f /data/amax/lerobot_ws/pi0_piper_x_20261121/train.log
```

正式输出：`train_run01/checkpoints/<step>/pretrained_model/`。`checkpoints/last` 指向最新检查点。

`PIPELINE_CHECK_ONLY` 只用于 3 步训练、保存和加载验证，不作为抓取模型。

## 训练入口

当前训练进程已经运行时，不要重复执行启动命令。新建实验须指定新的输出目录：

```bash
cd /home/amax/lerobot-mujoco-tutorial
PIPER_PI0_GPU=1 bash train_pi0_piper.sh \
  --output_dir=/data/amax/lerobot_ws/pi0_piper_x_20261121/train_run02 \
  --job_name=pi0_piper_x_100ep_run02
```

从已有检查点恢复时，直接调用 Python 入口并读取保存的训练配置，不传 `--policy.path`：

```bash
cd /home/amax/lerobot-mujoco-tutorial
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
/home/amax/.conda/envs/lerobot-v3/bin/python -u train_pi0_piper.py \
  --config_path=/data/amax/lerobot_ws/pi0_piper_x_20261121/train_run01/checkpoints/last/pretrained_model/train_config.json \
  --dataset.root=/home/amax/lerobot-mujoco-tutorial/demo_data_piper_x_100ep \
  --resume=true
```

## 权重与兼容性检查

原始公开权重保存在 `base_original`，PiperX 配置保存在 `base_piper`，两者共用同一份只读使用的权重文件。下载完成后核对 SHA256 与 Hub 文件元数据。

分词器来自服务器已有的 OpenPI `big_vision/paligemma_tokenizer.model` 缓存，转换为本地 Transformers 格式。转换结果逐条对比原始 SentencePiece token，记录在 `tokenizer_validation.json`。

`train_pi0_piper.py` 检查数据的机器人、场景与动作约定，拒绝 π0 权重加载失败后静默使用随机参数的情况，并在每个保存的模型目录写入 `integration.json`。不修改 LeRobot 原训练器。

## 使用训练后的权重在 MuJoCo 中推理

训练已完成 30,000 步，`checkpoints/last` 指向最终的 `030000` 检查点。使用整个 `pretrained_model` 目录，其中包含模型、配置、分词处理器和归一化参数。

在服务器的图形桌面终端中运行：

```bash
conda activate lerobot-v3
cd /home/amax/lerobot-mujoco-tutorial
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
python tutorial_cli.py rollout \
  --robot piper_x --policy-type pi0 \
  --root demo_data_piper_x_100ep \
  --checkpoint /data/amax/lerobot_ws/pi0_piper_x_20261121/train_run01/checkpoints/last/pretrained_model \
  --device cuda --steps 600 --seed 42
```

SSH 无图形桌面验证时，在命令末尾加 `--headless`。首次加载大模型约需 2–3 分钟。`--steps 600` 为 600 个控制步（20 Hz 对应 30 秒仿真时间），实际耗时还包括模型推理与取图。改变 `--seed` 可切换苹果与盘子的初始布局。

推理输入使用训练时的 agent / wrist 图像、TCP xyz + RPY 与苹果任务文本，输出仍为绝对关节角及夹爪闭合比例。入口会检查 `--policy-type` 与检查点类型，并在 π0 未完整加载权重时停止。

程序末尾的 `success` 表示任务判定结果。权重可正常加载和执行不代表已通过抓取成功率评估。

参考：https://huggingface.co/docs/lerobot/pi0

2026-11-23 验证：最终 30,000 步检查点，以 `--seed 42 --steps 600 --headless` 运行，完整加载权重并执行 600 步，环境返回 `success: True`。这是一种布局的单次结果，尚未测量多布局成功率。日志位于 `diagnostics/pi0_rollout_20261123/seed42.log`。
