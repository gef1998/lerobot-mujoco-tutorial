# PiperX 在 MuJoCo 中抓取苹果并放盘

本文以 `/home/amax/lerobot-mujoco-tutorial` 与 `/home/amax/openpi` 的 PiperX 集成为基准。任务指令为 `Put the apple on the plate`。从键盘录制成功演示，经过数据回放、OpenPI 微调，再把检查点部署回同一套 MuJoCo 场景。已有 100 段数据时，可以从第 4 节开始。使用已训练模型时，从第 6 节开始。

## 1. 环境部署

### 使用服务器现有环境

- **MuJoCo 采集、回放、ACT 与 rollout 客户端**使用 `/home/amax/.conda/envs/lerobot-v3/bin/python`，当前为 Python 3.12.14、LeRobot 0.6.1、MuJoCo 3.8.1。
- **OpenPI 微调与推理服务**使用 `/data/amax/openpi/piperx_pi0/env/bin/python`，当前为 Python 3.11.18、JAX 0.5.3、Flax 0.10.2。

OpenPI 环境的 LeRobot 源码锁定在 `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`，该版本读取 **v2.1 数据集**。MuJoCo 环境负责读写 **v3.0 数据集**。保持两个 Python 环境独立。

在服务器 Bash 中执行以下检查。`runtime.sh` 会切换到 OpenPI 根目录，设置 CUDA 设备、离线模式、数据目录和缓存。

~~~bash
cd /home/amax/lerobot-mujoco-tutorial
SIM_PY=/home/amax/.conda/envs/lerobot-v3/bin/python
export MUJOCO_GL=egl HF_HUB_OFFLINE=1

"$SIM_PY" -c 'import mujoco, lerobot; print("MuJoCo", mujoco.__version__)'
"$SIM_PY" tutorial_cli.py collect --help
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
df -h /data
~~~

~~~bash
(
  export PIPER_GPU=1
  source /data/amax/openpi/piperx_pi0/runtime.sh
  XLA_PYTHON_CLIENT_PREALLOCATE=false "$PIPER_PYTHON" -c \
    'import jax, openpi; print(openpi.__path__); print(jax.devices()); assert jax.default_backend() == "gpu"'
)
~~~

采集需要在服务器图形桌面运行，`DISPLAY` 由桌面会话提供。回放、评估和 rollout 可以使用无窗口 EGL 渲染。用 SSH 跑长训练时可将训练命令放在 `tmux` 会话中。

### 在新机器重建

准备支持 CUDA 12 的 NVIDIA 驱动和可用的 EGL。先同步**包含 PiperX 集成改动**的两个源码目录和 `/data/amax/openpi/piperx_pi0`、`/data/amax/openpi/piperx_pi05` 下的启动脚本。OpenPI 基础提交为 `db140ea9836513c0d96522e6d92430b30bad6d26`，PiperX 配置在 `src/openpi/training/config.py`，本地 v2.1 读取适配在 `src/openpi/training/data_loader.py`，服务入口为 `scripts/serve_piperx.py`。迁移到其他目录时一并调整启动脚本和配置中的绝对路径。

~~~bash
cd /home/amax/lerobot-mujoco-tutorial
conda create -n lerobot-v3 python=3.12 pip
conda run -n lerobot-v3 python -m pip install -r requirements.txt
conda run -n lerobot-v3 python -m pip install \
  --target /data/amax/openpi/piperx_pi0/client_deps \
  'msgpack==1.2.4' 'websockets==17.4'

cd /home/amax/openpi
git submodule update --init --recursive
GIT_LFS_SKIP_SMUDGE=1 UV_PROJECT_ENVIRONMENT=/data/amax/openpi/piperx_pi0/env \
  uv sync --frozen
~~~

依赖重建后执行上一节的 GPU 检查。运行脚本默认为离线模式，先准备基础权重、分词器和客户端依赖缓存。

- π0 基础权重来自 `gs://openpi-assets/checkpoints/pi0_base/params`，缓存位于 `/data/amax/openpi_cache/openpi-assets/checkpoints/pi0_base/params`。
- π0.5 基础权重来自 `gs://openpi-assets/checkpoints/pi05_base/params`，缓存位于 `/data/amax/openpi_cache/openpi-assets/checkpoints/pi05_base/params`。
- 两个模型使用 `/data/amax/openpi_cache/big_vision/paligemma_tokenizer.model`。OpenPI 的 MuJoCo 客户端依赖位于 `/data/amax/openpi/piperx_pi0/client_deps`，`rollout.sh` 和 `eval.sh` 会把它与 `packages/openpi-client/src` 加入 `PYTHONPATH`。

## 2. 场景、相机和数据约定

- 场景入口是 [asset/example_scene_piper_x.xml](asset/example_scene_piper_x.xml)，苹果刚体名为 `body_obj_apple`。初始 TCP 的世界位置为 `[0.30, 0.00, 0.97]` m，RPY 为 `[180, 0, 180]` 度，夹爪朝下并打开。重置代码在 [mujoco_env/y_env_piper.py](mujoco_env/y_env_piper.py)。
- `observation.images.agent` 来自固定 `agentview`，当前 XML 的相机父节点位置为 `[0.0, -0.25, 1.8]` m，垂直视场角 50°。桌面预览在右上角。
- `observation.images.wrist` 来自 `egocentric`，随 `gripper_base` 运动。挂载节点 `camera_center` 的局部位置是 `[-0.08, 0, -0.02]` m，垂直视场角 90°，配置在 [asset/piper_x/piper_x.xml](asset/piper_x/piper_x.xml)。桌面预览在右下角。
- 录制以 **20 Hz** 保存两路 **256×256 RGB** 图像。主窗口自由视角用于操作观察。`--side-view` 可增加侧视预览，训练数据仍只有 agent 和 wrist 两路。
- `observation.state` 是 6 维 TCP 世界坐标 xyz 和 RPY，单位为 m 和 rad。`action` 是 6 个绝对关节目标角和 1 个夹爪闭合比例，`0` 为开，`1` 为合。`obj_init` 保存苹果与盘子的初始世界位置，用于回放。
- `integration.json` 记录场景指纹、机器人、任务和输入输出约定。训练与部署沿用采集时的苹果模型、相机和机械臂配置。改变机位或初始姿态后，应为新场景单独采集并验证。

## 3. 采集、回放和合并

### 录制一段演示

在服务器图形桌面的终端启动。`--root` 选择一个尚未存在的目录。一段采集运行结束后，可以录制到另一个目录再合并。

~~~bash
cd /home/amax/lerobot-mujoco-tutorial
SIM_PY=/home/amax/.conda/envs/lerobot-v3/bin/python
unset MUJOCO_HEADLESS
export MUJOCO_GL=egl HF_HUB_OFFLINE=1

"$SIM_PY" tutorial_cli.py collect \
  --robot piper_x --root demo_data_piper_x_apple_new01 \
  --episodes 50 --seed 42
~~~

**操作顺序**。水平移动到苹果正上方，下降到可夹取高度，合爪，抬离桌面，移动到盘中央，降下并松爪，然后抬高和撤离。尽量在多种初始布局中覆盖抓取、搬运和放盘全过程。

- `S/W` 沿世界 `+X/-X`，`D/A` 沿 `+Y/-Y`。`R/F` 上升和下降。
- `Q/E` 绕 TCP 局部 z 轴旋转，方向键调整另外两个旋转轴。`空格` 开合夹爪。
- 首次有效动作后，终端出现 `Recording demonstration...`。夹取或放置失误时，按 `Z` 丢弃当前演示并重新布置场景。
- 苹果稳定接触盘面、夹爪已张开且 TCP 抬高和撤离后，连续满足判定 10 个控制周期才会自动保存。看到 `Saved episode 1/50` 才算完成第一段。保存后会自动重置并开始下一段。
- `Esc` 或关闭窗口会结束采集并保留已保存的段，当前未完成的段会丢弃。默认平移步长为每个控制周期 3.5 mm。需要更精细的移动时，在启动采集时加 `--translation-step 0.002`。

### 回放与检查元数据

以下命令使用已有数据，`--episode` 从 0 开始。桌面回放可以去掉 `--headless`。应抽查不同布局的若干段，确认苹果初始位置与画面一致，夹爪有明确的抓稳、抬升和释放动作。

~~~bash
cd /home/amax/lerobot-mujoco-tutorial
SIM_PY=/home/amax/.conda/envs/lerobot-v3/bin/python

"$SIM_PY" tutorial_cli.py playback \
  --robot piper_x --root demo_data_piper_x_run01 --episode 0 --headless

"$SIM_PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print({k:d[k] for k in ("total_episodes","total_frames","fps","codebase_version")})' \
  demo_data_piper_x_100ep/meta/info.json
~~~

### 合并多个采集目录

现有 `demo_data_piper_x_run01` 与 `demo_data_piper_x_run02` 各有 50 段，分别为 17,413 和 17,495 帧，已合并为 `demo_data_piper_x_100ep`，共 **100 段、34,908 帧**。下面用于重新组织数据时参考。输出名必须是新目录，现有服务器可直接复用合并结果。

~~~bash
cd /home/amax/lerobot-mujoco-tutorial
SIM_PY=/home/amax/.conda/envs/lerobot-v3/bin/python

"$SIM_PY" merge_piper_datasets.py \
  --roots demo_data_piper_x_run01 demo_data_piper_x_run02 \
  --output demo_data_piper_x_100ep
~~~

合并脚本校验两个源的 `integration.json`，重新编号帧和段，并写出 `merge_report.json`。

## 4. 为 OpenPI 准备数据

### v3.0 转 v2.1

MuJoCo 继续使用原始 v3.0 目录。OpenPI 使用 `/data/amax/openpi/piperx_pi0/lerobot/local/piper_x_100ep`，repo ID 为 `local/piper_x_100ep`。转换器按演示分割 Parquet，生成 v2.1 元数据，并逐段检查数据内容一致。现有副本的 `conversion.json` 已记录 100 段、34,908 帧逐行一致。

首次转换时执行以下命令。脚本的源目录和目标 repo ID 是固定常量。为新一批数据做独立实验时，分配新的数据根和 repo ID，并同步 OpenPI 数据配置、统计量和服务端读取的 `integration.json`。

~~~bash
cd /home/amax/lerobot-mujoco-tutorial
SIM_PY=/home/amax/.conda/envs/lerobot-v3/bin/python
PI0=/data/amax/openpi/piperx_pi0
V21="$PI0/lerobot/local/piper_x_100ep"

if [ ! -d "$V21" ]; then
  "$SIM_PY" "$PI0/convert_v3_to_v21.py"
fi
cat "$V21/conversion.json"
bash "$PI0/check_data.sh"
~~~

### 归一化与模型输入

服务器已有三套配置的 `norm_stats.json`，位置为各自运行根目录的 `assets/<配置名>/local/piper_x_100ep/norm_stats.json`。同一批数据、预处理与动作窗口可复用统计量。新数据应重新计算。以下命令按配置检查并补齐同一批数据的统计量。

~~~bash
(
  source /data/amax/openpi/piperx_pi0/runtime.sh
  export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu
  for config in pi0_piper_x_lora pi05_piper_x_lora pi05_piper_x_full; do
    if [ "$config" = pi0_piper_x_lora ]; then
      root=/data/amax/openpi/piperx_pi0
    else
      root=/data/amax/openpi/piperx_pi05
    fi
    if [ ! -s "$root/assets/$config/local/piper_x_100ep/norm_stats.json" ]; then
      "$PIPER_PYTHON" scripts/compute_norm_stats.py --config-name "$config"
    fi
  done
)
~~~

OpenPI 读两路图像、TCP 状态和任务文本。额外相机槽位由适配器填充并屏蔽。π0.5 将分位数归一化后的 TCP 状态编码成离散 token。训练和推理保留绝对关节目标语义，预测动作对外仍为 7 维。

## 5. 微调

三个训练配置均从缓存的官方基础权重初始化，使用 100 段兼容数据和 **50 步预测窗口**。选择一种实验运行即可。首次启动可以额外传 `--num-train-steps 3 --log-interval 1` 做短程检查，并为试跑使用独立实验名。

### π0 LoRA 和 π0.5 LoRA

π0 使用 `pi0_piper_x_lora`，现有实验 `run01` 训练 30,000 步。π0.5 使用 `pi05_piper_x_lora`，以下复现 50,000 步版本的步数。两者默认 batch size 为 2，可在 VS Code 通过 OpenPI 的 `train_pi0_piper_x_apple_debug` 调试 π0 的加载和训练流程。

~~~bash
PIPER_GPU=1 bash /data/amax/openpi/piperx_pi0/train.sh apple_pi0_lora_trial01 \
  --num-train-steps 30000 --seed 42
~~~

~~~bash
PIPER_GPU=1 bash /data/amax/openpi/piperx_pi05/train.sh apple_pi05_lora_trial01 \
  --num-train-steps 50000 --seed 42
~~~

### π0.5 全量微调，双卡 FSDP

`pi05_piper_x_full` 更新约 33.5 亿参数。两张卡分片模型和 AdamW 优化器状态，全局 batch size 为 2，关闭 EMA。现有训练使用 GPU 0、1 和显存比例 `0.86`，运行 **50,000 步**。学习率前 500 步预热至 `2.5e-5`，在 30,000 步后保持 `2.5e-6`。先确认两张卡的显存余量，并为定期检查点预留空间。

~~~bash
PIPER_GPU=0,1 PIPER_JAX_MEM_FRACTION=0.86 \
  bash /data/amax/openpi/piperx_pi05/train_full.sh apple_pi05_full_trial01 \
  --seed 42
~~~

训练日志中的 `loss` 和 `grad_norm` 用于检查数值状态。每 5,000 步和结束时保存，目录编号从 0 开始，因此最终分别为 `29999` 或 `49999`。完整检查点含 `params/`、`train_state/` 和 `assets/`。全量微调单个检查点约 31 GiB。现有实验日志可用以下命令查看。

~~~bash
tail -f /data/amax/openpi/piperx_pi05/run_full_fsd2_50k/train.log
~~~

正式训练使用新的实验名。续训需要原实验名、相同模型和批量配置、原计划总步数，以及 `--resume`。例如，中断的双卡实验可这样恢复。

~~~bash
PIPER_GPU=0,1 PIPER_JAX_MEM_FRACTION=0.86 \
  bash /data/amax/openpi/piperx_pi05/train_full.sh apple_pi05_full_trial01 \
  --resume --seed 42
~~~

## 6. 部署到 MuJoCo

OpenPI 服务在 Linux 服务器本机用单卡加载推理权重，MuJoCo 客户端通过 loopback WebSocket 发送观测。即使训练用了两张卡，推理仍可用一张空闲卡。服务端和客户端的检查点路径、端口必须一致。

### 选择检查点

- **π0 LoRA** 使用 `pi0_piper_x_lora`，检查点为 `/data/amax/openpi/piperx_pi0/checkpoints/pi0_piper_x_lora/run01/29999`。
- **π0.5 LoRA，50,000 步**使用 `pi05_piper_x_lora`，检查点为 `/data/amax/openpi/piperx_pi05/checkpoints/pi05_piper_x_lora/run02_50k/49999`。
- **π0.5 全量，50,000 步**使用 `pi05_piper_x_full`，检查点为 `/data/amax/openpi/piperx_pi05/checkpoints/pi05_piper_x_full/run_full_fsd2_50k/49999`。

以下命令以最终 π0.5 全量检查点为例。更换模型时，将服务配置和两边的检查点路径一起替换。

### 终端 1 启动推理服务

~~~bash
export PIPER_GPU=1
source /data/amax/openpi/piperx_pi0/runtime.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false

CKPT=/data/amax/openpi/piperx_pi05/checkpoints/pi05_piper_x_full/run_full_fsd2_50k/49999
"$PIPER_PYTHON" -u scripts/serve_piperx.py \
  --config-name pi05_piper_x_full --checkpoint "$CKPT" --port 18051
~~~

看到 `server listening on 127.0.0.1:18051` 后，可以从另一个终端用 `curl -fsS http://127.0.0.1:18051/healthz` 检查。服务在前台运行，按 `Ctrl+C` 停止，重新执行启动命令即可重启或加载另一版权重。

### 终端 2 执行 rollout

在服务器桌面终端执行以下命令可打开 MuJoCo 窗口。SSH 无桌面时，在命令末尾加 `--headless`。

~~~bash
CKPT=/data/amax/openpi/piperx_pi05/checkpoints/pi05_piper_x_full/run_full_fsd2_50k/49999

bash /data/amax/openpi/piperx_pi0/rollout.sh \
  --checkpoint "$CKPT" --openpi-port 18051 \
  --openpi-execute-steps 15 --steps 600 --seed 42
~~~

`--steps 600` 是整轮控制步数上限，20 Hz 对应 30 秒仿真时间。每次请求预测 50 步，`--openpi-execute-steps 15` 表示只执行前 15 步，然后重新取图、同步等待下一段动作。目前是同步分段执行。首次推理可能需要 JAX 编译，实际耗时也包含传输、渲染和物理步进。

## 7. 评估与排查

### 六种布局的定量评估

保持上面的 OpenPI 服务运行。对比不同模型时使用相同的场景 seed、控制步数和执行窗口，并记录每个检查点。评估脚本使用 EGL 无窗口模式，输出文件名必须是新的。

~~~bash
CKPT=/data/amax/openpi/piperx_pi05/checkpoints/pi05_piper_x_full/run_full_fsd2_50k/49999

bash /data/amax/openpi/piperx_pi0/eval.sh \
  --policy-type openpi --checkpoint "$CKPT" --openpi-port 18051 \
  --openpi-execute-steps 15 --steps 600 --seeds 42 1002 1001 1003 1004 1005 \
  --output "pi05_full_49999_eval_$(date +%Y%m%d_%H%M%S).json"
~~~

`eval.sh` 会进入 MuJoCo 项目根目录，以上 JSON 会写到该目录。优先比较放盘率 `place_count / layout_count`，再比较抓起率 `lift_count / layout_count`。

- `max_apple_lift_m >= 0.03` 计为抓起。`placed_during_rollout` 表示 rollout 中曾连续 10 个控制周期达到放盘条件。`success` 表示结束时仍满足相同稳定条件。
- `median_layout_p95_action_selection_ms` 是各布局动作选择 P95 的中位数，包含客户端逻辑、图像预处理和请求往返，也涵盖从动作缓冲区直接取动作的控制步。单次请求纯模型耗时需要看服务侧计时。
- 双卡全量微调的 `49999` 已完成保存。是否抓起、放稳及是否优于 LoRA，需要用该检查点的实际 rollout 结果判断。

### 常见现象

- **采集没有保存**。看是否已开始记录、苹果是否在盘内接触盘面并静止，以及夹爪是否打开、抬高和撤离。终端出现 `Saved episode` 后才进入下一段。
- **找不到 `body_obj_mug_5`**。苹果场景应由 `PiperXEnv` 加载并查找 `body_obj_apple`，检查 `--robot piper_x` 与场景和环境代码是否匹配。若同一日志先有 Qt 字体提示，再有这个 `KeyError`，应先处理 traceback 中的刚体名称错误。
- **服务连不上或权重不匹配**。核对 `/healthz`、端口、服务配置、绝对检查点路径，以及 `params/_METADATA` 与 `assets/local/piper_x_100ep/norm_stats.json`。场景指纹不匹配时检查采集与部署使用的源码和资源版本。
- **抓取失败或动作迟缓**。先看同一布局的回放和 rollout，判断失败出现在接近、下探、夹持、抬升还是释放。用相同 seed 比较执行窗口 10 与 15，并把首轮推理编译与稳态延迟分开记录。
- **全量训练显存不足**。查看两张卡各自的空闲显存、其他进程占用和 JAX 显存比例。全局 batch 2 已是该双卡配置的最小值。

### 可选 ACT 基线

ACT 在 MuJoCo 侧环境直接读取 v3.0 数据和部署本地权重，可作为同场景的行为克隆基线。默认视觉骨干使用预训练 ResNet18，离线启动前需准备 Torch 权重缓存。

~~~bash
cd /home/amax/lerobot-mujoco-tutorial
SIM_PY=/home/amax/.conda/envs/lerobot-v3/bin/python

"$SIM_PY" tutorial_cli.py train-act \
  --robot piper_x --root demo_data_piper_x_100ep --output ckpt/act_piper_x_apple_trial01 \
  --device cuda --steps 3000 --batch-size 16 --chunk-size 10 --seed 42

"$SIM_PY" tutorial_cli.py rollout \
  --robot piper_x --root demo_data_piper_x_100ep --policy-type act \
  --checkpoint ckpt/act_piper_x_apple_trial01 \
  --device cuda --steps 600 --seed 42 --headless
~~~
