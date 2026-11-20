PiperX agentview 相机布置（2026-11-12）

当前机位按“机械臂侧边、略靠后”的要求设置为右侧后方固定机位，斜向俯视桌面任务区域。

世界坐标约定：机械臂前方为 +X，左侧为 +Y，上方为 +Z；桌面和机械臂底座高度 z=0.8 m。
agentview 世界位置为 [-0.15,-0.70,1.35] m，即在底座右侧约 70 cm、向后约 15 cm、桌面上方 55 cm。
朝向目标 [0.31,0.00,0.86] m，垂直视场角 50 度，俯角约 30 度。
MuJoCo 相机沿局部 -Z 观察，镜头的 xyaxes 参数直接保存在场景文件中。

这次改动作用于用于录制的 agentview 和右上角预览；腕部 egocentric、可选 sideview、topview 不变。
主窗口仍为独立自由视角；没有增加录制相机或改变 20 Hz、256×256 的数据格式。
单独建立了 Piper 的 table include，不修改 OMY 共用的 object_table.xml。

参考与选择：

LeRobot 相机指南强调机位固定，至少有一路图像能够看见物体、夹爪和目标。
DROID 装配指南把外部相机安装在桌子两侧，没有要求必须放在机械臂正后方。
本项目比较了前方、正后方与多个侧后方候选。正后方在部分布局中被机械臂遮挡，
因此采用以侧向为主、轻微后偏的机位。

- LeRobot: https://huggingface.co/docs/lerobot/cameras#camera-placement-and-lighting
- DROID: https://droid-dataset.github.io/droid/hardware-setup/assembly.html#mounting-third-person-cameras

验证：

16 项回归全部通过。新增测试确认实际相机世界坐标、朝向、任务区域视锥覆盖、
五种初始物体布局可见性，以及 OMY 原前视相机不受影响。
五种初始布局中，与临时隐藏机械臂后的物体像素比较，杯子可见比例最低约 91.7%，盘子约 87.4%；
这仅描述所测初始布局，不代表所有运动姿态都不会遮挡。腕部相机继续提供近距离互补视角。
实际新场景渲染与物理抓取检查通过，抬升约 9.8 cm。

配置来源：
- asset/example_scene_piper_x.xml：agentview 的位置、方向、视场角，纳入场景指纹。
- asset/piper_x/tabletop.xml：Piper 专用的桌面和其他固定相机。
- tests/test_piper_integration.py：相机位置、视锥、遮挡和 OMY 独立性检查。

原始比较与预览：diagnostics/agentview_side_20261112/

修改前备份：/tmp/piper_before_agentview_side_20261112_175520

使用时先关闭旧采集窗口并重启，右上角 agentview 会显示新视角。
相机视角变化会改变训练输入；旧数据和检查点均保留，但不能直接当成新机位的数据或模型。
新机位请创建新的采集目录，例如 demo_data_piper_x_side01，并在训练、部署中保持相机配置一致。
当前场景指纹已更新，正常入口会检查旧配置与新配置的匹配情况。
