# PiperX 集成验证记录（2026-11-11）

范围：/home/amax/lerobot-mujoco-tutorial，MuJoCo 仿真，ACT 策略流程。
所有修复保留在当前工作目录，未创建 Git 提交。

## 本轮修复

- 为统一 CLI 增加机械臂选择、数据集机械臂推断和无桌面回放/部署入口。
- 修正固定 seed=0、每段重复场景、重置残留速度及增量关节命令不累加的问题。
- 夹爪统一使用 0=open、1=closed，执行时映射至 PiperX 的米制控制量；限制关节/夹爪范围并拒绝非有限动作。
- 成功判定要求杯子直立、杯底靠近盘面、低速度、夹爪释放、TCP 撤离，并连续稳定 0.5 秒才保存。
- 加入数据 schema、机械臂、模型与动作约定检查，显式拒绝 PiperX language 分支回落至 OMY。
- 相机按名字绑定角色，保留旧 OMY 数据的 observation.image / observation.wrist_image 兼容。
- 去除不可见 TCP 标记造成的约 0.32 kg 虚假质量，避免污染末端动力学。
- 遥操作遇到不可达目标时投影回可达姿态，避免目标持续累积。
- 将没有成功判据的旧抓取探针替换为实际抬升检查。

## 实际执行

1. 7 项真实 MuJoCo 回归测试通过，包括采集失败重置、成功保存、落盘和回放。
2. 独立物理抓取：seed 0、42、7 均通过，杯子抬升分别约 0.154、0.155、0.157 m。
3. ACT 诊断训练：1 段、15 帧的脚本测试数据，3 次优化更新，loss 有限。
   保存后重新加载模型与归一化处理器，实际输出形状为 [2, 7]。
4. 新检查点无桌面 rollout 正常执行 10 步，返回 success=false。
   这是流程检查，不是已学会任务的模型。
5. 原 OMY 示例数据无桌面回放 2 帧通过。
6. Python 编译与 git diff --check 通过。

## 结果位置

- 回归日志：/tmp/piper_regression_release_20261111.log
- 抓取日志：/tmp/piper_grasp_verified_20261111.log
- 训练日志：/tmp/piper_train_final_20261111.log
- 部署日志：/tmp/piper_rollout_complete_20261111.log
- OMY 兼容回放日志：/tmp/omy_playback_regression_20261111.log
- 脚本测试数据：/tmp/piper_smoke_final_20261111
- 诊断检查点：ckpt/piper_integration_final_20261111
- 修改前主要 Python 文件备份：/tmp/piper_integration_backup_20261111_172332
- 修改前 PiperX 模型：/tmp/piper_model_before_optimization.xml
- 修改前抓取探针：/tmp/piper_probe_before_optimization.py

正式操作说明见 PIPERX_GUIDE.md。
尚未进行真人遥操作采集、正式策略训练或完整任务成功率评估。
本轮仅验证 ACT，不包含 PI0/SmolVLA 微调或真机驱动。


## Q 键纯旋转漂移修复

补充复现：初始姿态连续输入 120 次 Q 对应的 0.03 rad 旋转，每次推进 25 个物理步（合计 6 s）。
修复前末端位移约 71.9 mm、位置目标累计变化约 65.1 mm。
原因是不可达姿态的通用投影处理同时改变了位置目标。
修复后纯旋转不可达时保留上一条机械臂命令与位置/姿态目标，同时继续接受夹爪命令；
平移输入仍保留工作空间边界的抗累积处理。
同一测试中位置目标变化为零，末端位移约 1.47 mm；反向 E 可正常恢复旋转。
补充回归共 8 项全部通过，物理抓取检查仍通过。
抓取验证脚本改为显式发送平移增量，避免直接改写内部目标后以空动作驱动。

日志：
- /tmp/piper_q_probe_20261111.log
- /tmp/piper_q_probe_fixed_20261111.log
- /tmp/piper_regression_rotation_final_20261111.log

本次修改前的环境文件：/tmp/y_env_piper_before_rotation_fix_20261111.py


## 松开平移键后的微小回弹

在初始姿态沿六个方向移动后释放输入，并分别比较持续 IK 与保持关节命令：
横向 84 mm 移动后约有 3 mm 回退，位置目标未变化；保持关节命令仍会回弹，
说明该现象主要是停止时的动态响应。直接冻结关节命令的对比未改善此测试，因此保留位置目标的 IK 收敛。
将 PiperX 默认键盘平移步长从 7 mm 调为 3.5 mm，单轴速度减半。
相同横向路径的正、反方向实测回退均约 0.3 mm，回退小于 1 mm 的回归断言通过。
新增 --translation-step 允许按采集需求调整速度，不修改模型动力学或数据动作格式。
本次回归共 9 项全部通过，原 Q 旋转限位和物理抓取检查仍通过。

日志：
- /tmp/piper_release_probe_20261111.log
- /tmp/piper_release_speed_probe.log
- /tmp/piper_regression_release_tuned_20261111.log

修改前备份：/tmp/piper_before_release_tuning_20261111


## 停止保持与控制器修复（当前版本）

相较只降低速度，本轮同时处理控制器阻尼、IK 精度与空输入保持：
前三个机械臂执行器 kv=8，IK error threshold=1e-4、数值阻尼=1e-3；
无位移/旋转输入时保留最后一次关节命令和 TCP 目标，夹爪仍独立响应。
新窗口标题为 PiperX - stop-hold，启动终端打印实际阻尼与 IK 参数。

10 项回归通过；新增空输入保持测试断言不调用 IK、关节命令/位姿目标完全不变且夹爪仍可切换。
标题修改后另行运行保持测试通过。
六方向 84 mm 空载移动停止检查、每个方向观察 3 秒：测得最大反向回退 0 mm；
直接保持关节命令与正常 API 的结果一致。
物理实际位置仍存在少量到位过程，因此不声称所有姿态、负载或接触条件下都能瞬停。

3 个种子抓取均通过，抬升高度为 0.1626, 0.1654, 0.1688 m。
新模型指纹下重新生成诊断数据，完成 3 步 ACT 训练、处理器与模型重载及 10 步 rollout。
训练输出动作形状为 [2,7]；诊断 rollout success=false，不代表任务策略训练完成。

模型控制参数已经改变，旧诊断数据/检查点与当前指纹不匹配。
项目内原 PiperX 目录在修改时无已保存演示，未覆盖或删除原数据。
当前诊断检查点：ckpt/piper_stop_controller_smoke_20261111
当前诊断数据：/tmp/piper_smoke_stop_controller_20261111
修改前备份：/tmp/piper_stop_controller_backup_20261111

日志：
- /tmp/piper_damping_scan_20261111.log
- /tmp/piper_stop_control_scan_20261111.log
- /tmp/piper_regression_stop_controller_20261111.log
- /tmp/piper_stop_hold_title_20261111.log
- /tmp/piper_release_profile_final_20261111.log
- /tmp/piper_stop_controller_train_20261111.log
- /tmp/piper_stop_controller_rollout_20261111.log
- /tmp/piper_stop_controller_grasp_20261111.log


## 初始夹爪竖直朝下

将初始 TCP 从 [0.3,0,1.0] 改为 [0.3,0,0.95] m，
姿态从 RPY [120,0,90] 改为 [180,0,90] 度，并同步 XML home keyframe 与 IK seed。
原 1.0 m 高度的竖直姿态不可精确达到，会触及关节限位；
选择 0.95 m 后 IK 可精确收敛，最近关节距限位约 7.31 度。

11 项回归全部通过：
三个 seed 的初始化均确认工具轴约为 [0,0,-1]，实际 TCP 约为 [0.3,0,0.95]。
按模型网格顶点计算，夹爪最低处距桌面约 0.137 m；
XML home keyframe 的工具轴亦验证为竖直朝下。
松键保持、横向停止无反向回退、Q 旋转限位和脚本物理抓取仍通过，
本次物理抓取抬升约 0.163 m。
新合成采集数据亦完成成功保存与回放。

home keyframe 修改使当前模型指纹发生变化，之前诊断检查点不适用于当前模型。
本次没有额外执行正式训练，不将流程检查模型当作任务策略。

日志：/tmp/piper_regression_downward_home_20261111.log
姿态候选扫描：/tmp/piper_downward_home_scan.log
修改前备份：/tmp/piper_before_downward_home_20261111
本次诊断数据：/tmp/piper_smoke_downward_home_20261111


## 初始夹爪绕竖直轴旋转 90 度（2026-11-12）

保持 TCP [0.30,0.00,0.95] m 与工具轴竖直朝下，
将初始 RPY 从 [180,0,90] 改为 [180,0,180] 度。
IK 求解验证目标旋转矩阵等于世界 Z 轴 +90 度旋转左乘原矩阵，
最近关节距限位约 7.31 度。
Python reset 的 IK seed 与 XML home keyframe 已同步。

11 项真实 MuJoCo 回归全部通过，包括完整初始旋转矩阵、
三个 seed 朝向/网格桌面间隙、Q 旋转限位、松键保持、物理抓取与采集/回放。
本轮未重新训练策略；旧诊断模型的 home 指纹与当前配置不同。

回归日志：/tmp/piper_regression_home_yaw90_20261112.log
修改前备份：/tmp/piper_before_home_yaw90_20261112_143953
诊断数据：/tmp/piper_smoke_home_yaw90_20261112


## 低延迟优化验证（2026-11-12）

15 项回归通过，增加了原生批步等价、显式键盘边沿、可选侧视图、观测与动作对齐和 IK 最佳解检查。
Xvfb 真实窗口空格切换、三个布局物理抓取、3 步 ACT 模型保存重载与 10 步 rollout 通过。
首响应前后均 11 次，平均约 103.6→40.8 ms，P95 114.0→50.7 ms（服务器内测）。
该测试的工作耗时 P95 53.0→45.0 ms；近限位压力测试加入 IK 早停后 P95 75.0→52.4 ms。
保持 20 Hz 数据与相同图像/动作约定，机器人 XML 和接触模型未改变。
详见 PIPERX_LATENCY_OPTIMIZATION.md；原始结果在 diagnostics/latency_optimization_20261112/。


## agentview 侧边略后调整（2026-11-12）

Piper 的 agentview 移至 [-0.15,-0.70,1.35] m，朝向 [0.31,0,0.86] m，fovy=50。
16 项回归通过，检查了五个初始布局的遮挡、任务范围投影和 OMY 配置独立性。
新场景实际相机渲染与物理抓取通过，腕部相机和动作/图像 schema 不变。
仅 Piper 场景及其专用桌面 include 调整，原共享 object_table.xml 的 SHA256 保持不变。
scene 中显式保存相机标定，因此相机变更会触发 integration.json 的场景指纹匹配检查。
详见 PIPERX_CAMERA_SETUP.md 和 diagnostics/agentview_side_20261112/。


## 苹果放盘任务（2026-11-20）

PiperX 的 mug_5 已替换为仓库现有 YCB 苹果，质量 150 g、尺寸约 75 mm，独立资源 asset/piper_x/apple.xml。
苹果与盘子的真实接触和稳定性用于成功判定，不要求苹果保持直立。夹爪 kp=120，原有 10 N 力上限不变。
苹果接触采用 condim=6，允许滚动摩擦耗散，避免侧倒后长时间滚动影响稳定保存。
任务/资产指纹写入 integration.json；旧杯子数据和检查点不能被静默用于苹果任务。
5 项苹果任务测试和 8 项采集/回放/控制检查通过；采集测试使用脚本摆放物体，只验证流程，不是训练数据。
最终参数下实际执行 3 个随机布局的抓取、放盘、松开与撤离：seed 0/42/7 均抬升超过 0.12 m，且连续 10 帧成功。
验证日志和结果在 diagnostics/apple_task_20261120/；复现脚本 diagnostics/verify_piper_apple_place.py。
当前用户的相机和初始位姿未改动。HOME_P z=1.0 仍有此前的 IK 限位问题，建议改为已验证可达的 0.97。
旧固定机位/0.95 m home 标定测试与用户当前配置不一致，不包含在上述 13 项检查中。
备份 /tmp/piper_before_apple_20261120_115833。
