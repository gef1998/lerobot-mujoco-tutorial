# PiperX 采集、训练与 MuJoCo 部署

本流程当前用于仿真中的单臂 PiperX 苹果放盘任务（2026-11-20 更新）。

> 当前任务已改为苹果放盘；下方旧版杯子章节保留为历史说明。
> 使用新的数据目录，例如 `demo_data_piper_x_apple01`。旧杯子数据和检查点不能直接用于此任务。
> 当前 HOME_P 是 [0.3,0,0.97]；该高度在夹爪竖直朝下时已验证可达。
> 采集前固定初始位姿与相机配置，后续训练和部署保持一致。

初始夹爪竖直朝下并打开，位置以 mujoco_env/y_env_piper.py 的 HOME_P 为准；启动与按 Z 重置使用同一配置。所有命令在服务器项目根目录执行。
采集需要在服务器桌面的终端中运行；回放和策略部署可用 --headless 在普通 SSH 中运行。

## 环境

~~bash
cd /home/amax/lerobot-mujoco-tutorial
source /data/amax/lerobot_ws/env/bin/activate
export MUJOCO_GL=egl
~~

桌面采集时不要设置 MUJOCO_HEADLESS=1。DISPLAY 应由当前桌面会话提供。
以下目录名仅为示例。数据目录、训练输出目录已经存在时会报错，不会覆盖或删除原数据。
旧的 collect_data.py 也可使用，默认机械臂同样为 piper_x；推荐统一使用 tutorial_cli.py。

## 1. 采集

~~bash
python tutorial_cli.py collect --robot piper_x --root demo_data_piper_x_run01 --episodes 20 --seed 42
~~

W/S、A/D 控制平面移动，R/F 控制升降；方向键、Q/E 控制旋转；空格切换夹爪。
Z 丢弃本次未完成的演示并重新生成场景。Escape 或关闭窗口结束采集。
首次有效动作后开始记录，终端会显示 Recording demonstration。
杯子放稳在盘子上、夹爪打开并撤离杯子、TCP 高于 0.9 m，持续约 0.5 秒后自动保存。
终端出现 Saved episode 后才算保存成功；最后未完成的一段会丢弃，已保存的演示会保留。
每次成功或按 Z 后会继续随机生成场景；重新运行相同 seed 可复现同一组场景序列。
当前采集入口仅创建新数据集，不支持向已有目录追加采集；请在一次运行中设置目标 episodes。

## 2. 回放检查

~~bash
python tutorial_cli.py playback --root demo_data_piper_x_run01 --episode 0
~~

机械臂类型从数据集 robot_type 自动读取。显式指定 --robot omy 去读取 PiperX 数据会直接报错。
--max-frames 20 可快速检查；普通 SSH 中加 --headless。
训练前应检查若干段回放的夹爪开合、关节动作和任务完成情况。

## 3. ACT 训练

~~bash
python tutorial_cli.py train-act --robot piper_x --root demo_data_piper_x_run01 --output ckpt/act_piper_x_run01 --steps 3000 --batch-size 16 --chunk-size 10 --device cuda --seed 42
~~

默认使用 ImageNet 预训练 ResNet18；首次使用需要下载权重或已有缓存。
--no-pretrained-backbone 可用于离线流程检查；这会从头训练视觉骨干。
小规模流程检查可改为 --steps 3 --batch-size 2 --chunk-size 2 --no-pretrained-backbone。
3 步检查只能确认程序连通，不能代表模型已学会抓取；正式训练的数据量和步数需要根据评估调整。
本简化 ACT 入口在训练结束时保存，不提供中断后的断点续训。
保存目录包含模型、归一化处理器、integration.json 和 training_report.json。
保存后会实际重新加载模型与处理器，检查输出动作维度为 7 且数值有限。

## 4. MuJoCo 策略部署

~~bash
python tutorial_cli.py rollout --robot piper_x --root demo_data_piper_x_run01 --checkpoint ckpt/act_piper_x_run01 --steps 600 --device cuda --seed 42
~~

普通 SSH 中增加 --headless 即可，不需要 Xvfb 或 DISPLAY；仍需可用的 EGL/GPU 环境。
可换 --seed 43、44 等检查不同物体布局。程序输出执行步数和最终稳定成功状态。
--root 应指向该模型的训练数据集，用于校验机械臂类型、输入输出格式和控制频率。
integration.json 记录机器人、观测/动作约定与模型场景指纹，防止错用 OMY 模型或修改场景后静默部署。
PiperX 检查点缺失该文件会被拒绝；不要把 OMY 的旧检查点手动标记为 PiperX。
PI0/SmolVLA 的微调与部署尚未在本轮测试，当前已验证的流程为 ACT。

## 数据约定

- LeRobot v3，20 Hz，两路 RGB 图像各为 256×256。
- observation.state：6 维 TCP 世界坐标 xyz 与 rpy，长度单位 m、角度单位 rad。
- action：6 个绝对关节角（rad）和归一化夹爪命令；0 表示打开，1 表示闭合。
- PiperX 的底层夹爪执行器控制量是米：0.05 表示打开、0 表示闭合；程序负责转换。
- obj_init 保存该段演示初始物体位置；回放会恢复物体位置。
- 非有限动作和错误维度会报错，关节与夹爪命令会限制在模型范围内。
- language=True 目前只支持 OMY，PiperX 会明确报错，不会切换成 OMY 场景。
- 本流程只控制 MuJoCo，不包含 PiperX 真机 SDK/CAN 驱动。

## 回归验证

~~bash
MUJOCO_HEADLESS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1 python -m unittest discover -s tests -v
~~

测试使用真实 MuJoCo 物理和 EGL 图像。采集测试用脚本放置杯子，验证重置丢弃、稳定成功保存、
数据落盘与回放；生成的 /tmp/piper_smoke_* 都是诊断数据，不是真实操作演示。
不要用它们替代正式训练数据。测试模型同样仅用于验证流程。


独立的物理抓取检查：

~~bash
MUJOCO_HEADLESS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1 python verify_piper_grasp.py --seeds 0 42 7
~~

该脚本以较慢的平滑轨迹接近杯子，沿适合该模型的夹爪方向抓取，并要求实际抬升超过 8 cm、
杯子与 TCP 的平面距离小于 6 cm；失败时退出并报错。它验证物理抓取，不代表完整放盘策略。
旧 probe_piper_tmp.py 现在转调此检查，避免只打印 DONE 却没有判定抓取是否成功。


## Q/E 旋转与位置保持

Q/E 控制 TCP 局部 z 轴的旋转，逆运动学可能使多个关节共同调整。
纯旋转时位置目标保持不变；接近关节极限、无法维持位置时会拒绝继续旋转，
可松开 Q 后按 E 反向返回。明显的末端平移不应作为正常的旋转行为。
2026-11-11 修复了旋转越界时位置目标累积漂移的问题。
已经启动的采集进程需要退出再启动才能加载修复；新一轮应使用新的数据目录。


## 当前停止保持控制与采集速度

当前 PiperX 控制包含以下处理：

- 松开位置和旋转按键后，保持最后一次关节目标与 TCP 目标，不再从滞后的测量状态反复求解 IK；
  夹爪开合仍独立响应。
- 前三个机械臂关节的速度阻尼 kv 从 5 调为 8，减小停止时的回弹；其余关节与夹爪增益保持原值。
- IK 误差阈值使用 1e-4，数值阻尼使用 1e-3，避免较粗糙的解在松键后继续改变关节命令。
- 默认键盘平移步长 0.0035 m，单轴速度约 0.07 m/s。

六方向空载移动停止检查中，松键后的关节目标与位置目标均保持不变，未测得沿原路径反向回收。
这不表示物理瞬停：机械臂仍可能有少量到位过程，负载和物体接触也会影响实际位置。

采集启动后，新窗口标题应为 PiperX - low-latency stop-hold。
终端应显示：
PiperX low-latency stop-hold | arm damping=[8.0, 8.0, 8.0] | IK tolerance=0.0001

已经运行的 Python 进程不会自动加载更新。请关闭旧采集窗口，
在服务器远程桌面的新终端重新运行，并使用新的数据目录，例如 demo_data_piper_x_stable01。
旧进程退出时未保存的当前演示会丢弃，已保存的数据仍保留。

需要更细移动时可增加 --translation-step 0.002；原速度为 --translation-step 0.007。
两个采集入口 tutorial_cli.py collect 和 collect_data.py 均支持此参数。
此参数用于非 language 的 OMY/PiperX 任务。

本轮修改了 PiperX 模型的控制阻尼，因此场景指纹发生变化。
项目内原 PiperX 目录 demo_data_piper_x_run01 在修改时为 0 段、0 帧；
请用新目录采集。旧诊断检查点是旧控制参数下的流程测试，不应用于当前模型。
新的诊断检查点为 ckpt/piper_stop_controller_smoke_20261111，同样不是正式任务模型。


## 初始夹爪朝下

初始姿态已设为 RPY [180, 0, 180] 度，夹爪工具轴竖直指向世界坐标 -Z。
为避免在原 1.00 m 高度达到关节限位，初始 TCP 高度调整为 0.95 m，平面位置仍为 x=0.30、y=0。
初始化实测夹爪最低处距桌面约 0.137 m，最近关节距限位约 7.3 度。
Python 重置姿态与 XML home keyframe 已同步；松键保持与 Q/E 限位处理继续保留。

已经打开的窗口需要退出并重新运行才能加载修改，之后按 Z 会返回新的朝下姿态。
新采集请使用新的目录，例如 demo_data_piper_x_down01。
本轮 home keyframe 已改变，旧诊断检查点的场景指纹与当前模型不同；
应按当前模型重新采集并训练，旧数据文件不会被覆盖或删除。

## 初始夹爪水平旋转 90 度（2026-11-12）

在竖直朝下姿态上，初始朝向绕世界 Z 轴正向旋转 90 度，
即 RPY 从 [180,0,90] 改为 [180,0,180] 度；TCP 仍为 [0.30,0.00,0.95] m。
IK seed、Python reset 和 XML home keyframe 已同步。
已有窗口需要退出重启；之后按 Z 也会重置到新朝向。
新的采集目录可用 demo_data_piper_x_yaw90_01；旧检查点的场景指纹与当前 home 配置不同。


## 低延迟与 GPU 预览（2026-11-12）

采集已改为：周期开始读取键盘，记录与当前物理状态对齐的缓存观测和新动作，
推进 25 个原生物理步，再显示动作后的画面。数据仍为 20 Hz、两路 256×256 图像。
保持原来的停止保持、防回弹、初始朝向和关节限位检查。
默认 GPU 主窗口为 1120×800，默认关闭仅用于预览的侧相机；需要时加 --side-view。
取图与窗口绘制使用 EGL GPU，启动时会打印 GPU renderer，正常应包含 NVIDIA GeForce RTX 4090。
新窗口标题应包含 low-latency，旧 Python 窗口需要关闭重启才能加载修改。

示例：
cd /home/amax/lerobot-mujoco-tutorial
unset MUJOCO_HEADLESS
export MUJOCO_GL=egl
/data/amax/lerobot_ws/env/bin/python tutorial_cli.py collect --robot piper_x --root demo_data_piper_x_fast01 --episodes 20

新数据目录必须尚不存在。本轮没有修改 XML 或数据 schema，与当前模型匹配的已有数据仍可使用。
首响应服务器内测平均约 104→41 ms，P95 约 114→51 ms；不包含远程桌面传输和客户端显示。
详见 PIPERX_LATENCY_OPTIMIZATION.md。


## agentview 侧后方机位（2026-11-12）

agentview 现位于机械臂右侧约 70 cm、略向后 15 cm、桌面上方 55 cm，斜向俯视操作区。
世界位置 [-0.15,-0.70,1.35] m，朝向 [0.31,0,0.86] m，fovy=50 度。
改变的是数据集 observation.images.agent 和右上角预览；腕部视角和主窗口自由视角保持原配置。
重启采集后生效，新目录可用 demo_data_piper_x_side01。
机位改变会影响策略视觉输入，请以新机位重新采集和训练，部署时保持一致；旧数据与模型仍保留。
位置、参考资料和验证详情见 PIPERX_CAMERA_SETUP.md。


## 苹果放盘（2026-11-20）

场景 `asset/example_scene_piper_x.xml` 现包含 `asset/piper_x/apple.xml`，替换原 mug_5。
复用仓库已有 YCB 苹果纹理与网格；尺寸约 75×75×72 mm，质量 0.15 kg。
物体名称为 body_obj_apple，obj_init 仍按“苹果位置、盘子位置”保存 6 个数。
夹爪位置增益从 40 调到 120，原有 ±10 N 控制力上限保持不变；避免苹果滑脱。

在远程桌面的终端采集：

```bash
cd /home/amax/lerobot-mujoco-tutorial
source /data/amax/lerobot_ws/env/bin/activate
unset MUJOCO_HEADLESS
export MUJOCO_GL=egl
python tutorial_cli.py collect --robot piper_x --root demo_data_piper_x_apple01 --episodes 3 --seed 42 --translation-step 0.002
```

按键与原任务一致。打开夹爪，移到苹果上方，下降至苹果中部，空格夹紧，R 抬升；
移到盘子上方，F 缓慢放下，空格松开，再抬升并侧移撤离。确认终端 Saved episode 后才算保存成功。
苹果可以自然旋转，无需保持直立。必须与盘子真实接触、在盘内且稳定，夹爪实际打开；
TCP 高于 0.90 m 且离苹果质心超过 0.12 m，连续 10 帧（约 0.5 秒）后自动保存。
悬空、放在盘外、夹爪闭合均不会保存。Z 丢弃当前演示，Esc 退出。

```bash
python tutorial_cli.py playback --root demo_data_piper_x_apple01 --episode 0
```

采集、回放、训练和部署沿用 tutorial_cli.py。两路图像与 state/action 格式不变。
数据任务文本为 Put the apple on the plate；integration.json 记录 apple_on_plate_v1，
并包含苹果模型和纹理的指纹。旧杯子数据与不匹配的检查点会被拒绝，不会被自动转换或删除。


完整苹果物理放盘检查（不生成训练数据）：

```bash
python diagnostics/verify_piper_apple_place.py --seeds 0 42 7
```

苹果任务与采集/回放回归：

```bash
MUJOCO_HEADLESS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1 PYTHONPATH=.:tests python -m unittest test_piper_apple test_piper_integration.PiperIntegrationTests.test_collect_finalize_and_playback -v
```

旧 test_home_gripper_points_down 和 test_agentview_side_rear_camera 校验的是此前固定的初始高度和机位；
若继续使用用户修改后的 HOME_P/agentview，这两项历史标定测试需要另行更新，不能当作苹果任务的验收条件。


## 苹果启动报错修复（2026-11-20）

若场景加载苹果而报 body_obj_mug_5 不存在，说明 PiperX 任务类与场景不同步。
当前已恢复 OBJECT_BODY=body_obj_apple、苹果成功判定与 TASK_DESCRIPTION，保留 HOME_P z=0.97。
启动前检查必需物体；初始化失败会主动关闭窗口和 EGL renderers。
OpenCV Qt 字体目录缺失时，窗口初始化自动使用系统 /usr/share/fonts/truetype/dejavu。
无需重装环境，~/.conda/envs/lerobot-v3 是 /data/amax/lerobot_ws/env 的符号链接。
已在 lerobot-v3 路径运行真实 Qt/EGL 窗口、采集保存与异常清理检查，另有 7 项启动/苹果任务测试通过。
验证日志 diagnostics/apple_startup_fix_20261120/。


## 异步预览与后台图像处理（2026-11-20）

普通 EGL 采集默认开启异步预览，终端显示 Async preview enabled。
物理状态生成后立即复制渲染快照，独立 EGL 线程重建私有 MuJoCo data 并绘制主视图；
同时主线程从该物理状态采集 agent/wrist 相机，然后合成对应缩略图。
主视图和相机来自同一时刻，后台渲染不访问正在运动的主 data。
窗口由独立 Qt 进程读取共享内存显示，预览请求最多保留最新一个，防止慢显示积压。
录制用图像缩放由独立、按序 future 完成；相机/状态/动作对齐保持原约定，预览跳帧不丢录制帧。
20 Hz、两路 256×256 图像、物理参数与场景指纹保持一致。

```bash
python tutorial_cli.py collect --robot piper_x --root demo_data_piper_x_async01 --episodes 20 --seed 42 --translation-step 0.002
```

需要同步路径排障对照时增加 --sync-preview，collect_data.py 也支持该参数。
退出窗口或 Esc 会结束采集并释放渲染线程、显示进程和共享内存；SPACE/Z 的按下边沿保持原语义。
需要退出旧 Python 进程再启动才能加载新代码，保存目录仍必须为新目录。

短时成对测试（240 帧，统计预热后 230 周期）：每周期工作均值 38.31→24.70 ms，
P95 47.36→31.32 ms；超过 50 ms 的周期 4→0。
实际 Qt 窗口首响应均值约 41.91→42.18 ms，P95 51.19→46.29 ms（每种模式 8 个按键样本）。
这次主要减少主循环阻塞和抖动；首响应均值没有明显下降。
上述首响应不包含按键到达轮询之前的等待，也不包含真实 RDP 编码、网络与客户端显示。
关节摩擦/阻尼和 20 Hz 输入周期仍按原设置执行，属于后续独立优化项。

13 项检查通过，包括故意阻塞预览、相机与状态对齐、Z 重置丢弃、保存/回放、
真实 XTest 空格按下/保持/再次按下、真实窗口关闭与所有资源清理。
结果 diagnostics/async_preview_20261120/；复现脚本 diagnostics/benchmark_async_preview.py。
回归：MUJOCO_HEADLESS=0 MUJOCO_GL=egl HF_HUB_OFFLINE=1 PYTHONPATH=.:tests xvfb-run -a python -m unittest test_async_preview -v。


## 用两批共 100 段演示训练 ACT（2026-11-20）

已通过 merge_piper_datasets.py 合并 demo_data_piper_x_run01 和 run02，生成独立目录
`demo_data_piper_x_100ep`，100 段、34908 帧、20 Hz。原始两份数据保持不变。
合并调用本机 LeRobot aggregate_datasets，重排 episode/index、汇总任务和归一化统计量。
已检查全部演示边界与连续编号，并逐像素比较两份源数据各首/中/尾帧。
复现合并时输出目录必须尚不存在：

```bash
python merge_piper_datasets.py --roots demo_data_piper_x_run01 demo_data_piper_x_run02 --output NEW_MERGED_DIRECTORY
```

第一轮正式训练示例（GPU 2，使用本机缓存的 ImageNet ResNet18 权重）：

```bash
cd /home/amax/lerobot-mujoco-tutorial
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 /home/amax/.conda/envs/lerobot-v3/bin/python tutorial_cli.py train-act   --robot piper_x --root demo_data_piper_x_100ep   --output ckpt/act_piper_x_100ep_run01   --steps 20000 --batch-size 16 --chunk-size 10 --num-workers 4 --device cuda --seed 42
```

2 万步是起始实验配置，约相当于 9 次完整遍历；不是任务成功保证。
chunk_size=10 对应 20 Hz 下的 0.5 秒动作序列。正式训练的效果以未见随机布局的仿真成功率评估。
当前简化训练入口在结束时保存模型，不支持中断后续训；建议在 tmux 会话中运行。
模型输出目录必须尚不存在。训练保存权重、处理器、integration.json 和 training_report.json。

训练结束后在服务器桌面终端评估：

```bash
unset MUJOCO_HEADLESS
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=2 python tutorial_cli.py rollout --robot piper_x   --root demo_data_piper_x_100ep --checkpoint ckpt/act_piper_x_100ep_run01   --steps 600 --device cuda --seed 1001
```

也可在 SSH 中增加 --headless。换 1002、1003 等 seed 检查不同布局。
`ckpt/act_100ep_pipeline_check_20261120` 仅为 3 步运行检查，不用于任务效果评估。


## ACT 数据加载性能修复（2026-11-20）

本机 LeRobot 源码 /data/amax/lerobot_ws/lerobot/src/lerobot/datasets/dataset_reader.py
的 DatasetReader._query_hf_dataset 已修复。索引动作序列前先 select_columns([key])，
避免 Hugging Face Column 取未来 10 步动作时，连带解码 10 帧×2 路不需要的图像。
每个训练样本的图像解码由 22 张恢复为当前输入需要的 2 张；数据和模型参数未改变。

新 Python 训练进程自动生效，无需新增参数。正在运行的旧进程保留已加载代码，不能自动热更新；
当前简化训练入口不支持断点续训，结束或重启任务的选择应考虑已有训练进度。
新训练请选择尚不存在的新输出目录，例如 ckpt/act_piper_x_100ep_run02，避免与已有任务共用输出路径。

验证：19 项读取/数据集回归通过；100 段首尾共 200 样本的所有字段与原实现逐项完全一致，
包括两路图像、动作、状态和 action_is_pad。单样本读取均值 74.86→12.64 ms。
独立 GPU 0 上，相同 batch=16/workers=4/chunk=10、4 步预热后统计 20 步：
数据等待 177.05→8.10 ms/步，整步 271.16→99.28 ms，吞吐 3.69→10.07 步/秒（约 2.73 倍）。
短测试不等同于长训练耗时或固定 GPU 占用率保证。

日志和复现脚本位于 diagnostics/act_reader_fix_20261120/。
修复前后源码及回归副本：/home/amax/piperx_backups/act_reader_projection_20261120_173455。
