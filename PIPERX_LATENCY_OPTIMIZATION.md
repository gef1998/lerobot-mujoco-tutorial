PiperX 低延迟优化结果（2026-11-12）

已在 /home/amax/lerobot-mujoco-tutorial 完成优化，保留原接触物理、停止保持、夹爪命令约定、竖直朝下并旋转 90 度的初始姿态。数据集仍为 20 Hz，agent/wrist 图像仍为 256×256，源相机分辨率仍为 640×480。本轮没有修改机器人 XML 或数据 schema。

核心改动：

- 在控制周期开始主动读取键盘。显式轮询模式下，绘制结束不再重复采样，避免引入额外一帧等待，也避免空格/Z 的按下边沿被二次轮询覆盖。
- 新动作先推进 25 个物理步，再显示当前状态。上一周期物理步进后的原始相机帧，作为本周期动作的前置观测复用；没有把动作后的图像错误标为动作前观测。实际采集路径增加了图像与前置状态对齐回归。
- 物理步进合并为一次原生 MuJoCo nstep=25 调用，保留 tick、时间和状态结果。测试确认与 25 次单步的 qpos/qvel 结果一致。
- 主窗口由 1400×1000 改为 1120×800。默认不绘制仅用于预览的 side 相机；agent/wrist 数据不受影响。--side-view 可恢复侧视图。
- IK 连续 6 次没有有效误差改善时提前结束，返回已评估的最佳解；正常目标继续使用 1e-4 精度要求。保留原关节限位和纯旋转位置保持检查。
- 启动时打印实际 GPU renderer。新窗口标题为 PiperX - low-latency stop-hold。

性能验证：

使用真实 collect()、真实数据写入和独立 Xvfb 图形环境，GPU 为 NVIDIA GeForce RTX 4090。按键在服务器采样环节合成注入，每组 11 次；性能指标为采到按键到首张包含物理位移的窗口帧准备完成，不包含真实远程桌面的输入传输、视频编码、网络及客户端解码。

优化前：平均 103.6 ms，P95 114.0 ms。
最终版本：平均 40.8 ms，P95 50.7 ms。
平均降低约 60.6%。首轮优化测得 34.8 ms，最终复测有所波动，因此以最终复测结果为准。

在同一首响应录制测试的 320 个预热后周期中：
工作耗时合计平均由 43.9 ms 降到 35.0 ms，P95 由 53.0 ms 降到 45.0 ms；
超过 50 ms 预算的周期由 59/320 降到 1/320。
实际控制周期平均约 50 ms，录制数据仍保持 20 Hz 仿真时间间隔。

限位附近持续输入的对比：
在图形时序已经优化、但未加入 IK 无进展早停时，控制求解 P95 约 39.0 ms，帧工作 P95 约 75.0 ms。
加入早停后，分别降至约 12.8 ms 和 52.4 ms，实际控制周期平均约 50.6 ms。
这一极限压力测试仍有少数超预算帧，不表示所有姿态或负载下都能瞬停。

GPU 的使用范围：

相机取图和预览绘制继续使用 RTX 4090 的 EGL/OpenGL。
物理与小规模机械臂逆解继续使用 CPU，本次通过原生批步和算法时序减少开销。
当前场景使用 noslip 接触求解；MuJoCo 官方文档列出的 MJX-Warp 求解器支持不包含 noslip，
GPU 物理不是对当前模型的直接替换。本轮保留已验证的接触模型，没有安装新物理后端或改变驱动。
官方参考：https://mujoco.readthedocs.io/en/latest/mjx.html#feature-parity

验证完成：

- 15 项回归全部通过，包括相机/状态/动作对齐、原生批步等价、重置、初始朝向、旋转限位、松键保持、可选侧视图、IK 最佳解与采集落盘/回放。
- 真实图形窗口的 XTest 空格按下/持续按住/再次按下检查通过，夹爪没有重复切换或漏切换。
- seed 0、42、7 的脚本物理抓取均通过，实际抬升约 9.8 cm。
- 诊断数据完成 3 步 ACT 训练、模型与处理器重载，输出 [2,7] 的有限动作；无桌面 rollout 正常执行 10 步。
- 3 步模型仅验证流程，尚未学会完整放盘任务。
- Python 编译与 git diff --check 通过，未创建 Git 提交。

使用方式：

先关闭旧采集窗口。在服务器远程桌面终端执行：

cd /home/amax/lerobot-mujoco-tutorial
unset MUJOCO_HEADLESS
export MUJOCO_GL=egl
/data/amax/lerobot_ws/env/bin/python tutorial_cli.py collect --robot piper_x --root demo_data_piper_x_fast01 --episodes 20

请使用不存在的新数据目录。新窗口标题应包含 low-latency，终端应显示：
GPU renderer: NVIDIA GeForce RTX 4090/PCIe/SSE2

若需要侧视图，在同一命令增加 --side-view。
本轮没有改变数据格式或模型指纹；与当前机器人模型匹配的既有数据和检查点仍可使用。

归档：

diagnostics/latency_optimization_20261112/ 保存首轮前后对比、最终首响应、限位压力结果和回归日志。
diagnostics/benchmark_collect_latency.py 为真实 collect() 的隔离性能测试脚本。
原版本备份：/tmp/piper_before_latency_optimization_20261112_153559
无进展早停前备份：/tmp/piper_before_ik_stall_20261112
诊断检查点：ckpt/piper_low_latency_smoke_20261112

