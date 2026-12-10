# adham-elarabawy/open-quadruped

> 来源归档（repo）

- **标题：** open-quadruped
- **类型：** repo
- **链接：** <https://github.com/adham-elarabawy/open-quadruped>
- **许可证：** MIT
- **入库日期：** 2026-12-10
- **核对范围：** `adham-elarabawy/open-quadruped`（`master` 分支）的 `README.md`、`ros-workspace/src/open_quadruped/launch/real.launch`、`ros-workspace/src/open_quadruped/nodes/interface_process.py`、`control_library/control_library/{body_ik,leg_ik}.py`、`llc-teensy/src/main.cpp`、`llc-teensy/lib/AdvServo/AdvServo.cpp`
- **通读：** 已完成
- **一句话说明：** 全 3D 打印 12 自由度开源四足项目，含 STL/STEP、PCB Gerber、Teensy 固件与 ROS 控制/仿真工作区。
- **核对结论：** `interface_process.py` 以 10 Hz 读取 `/joy` 控制指令，经 `BodyIKModel` 与 `LegIKModel` 求解四腿 12 关节角并通过 `rosserial_python`（500000 baud）发往 Teensy 固件驱动 `AdvServo` PWM。README 待办与源码核对均显示：`gait_mode` 分支在 `interface_process.py` 中当前仅记录日志、未接入 `gait_planner.py`，实测闭环以 6 轴机身姿态控制为主，且可视化工具 `visualization/animate.py` 存在已知兼容性问题。
- **沉淀到 wiki：** [`wiki/entities/open-quadruped.md`](../../wiki/entities/open-quadruped.md)
