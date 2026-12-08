# DexRemo 官方仓库与 R2 发布边界

- **仓库：** https://github.com/dexremo/dexremo
- **核对版本：** [57587cd62ff28963241e9d0a4c8b01aab7daeb02](https://github.com/dexremo/dexremo/tree/57587cd62ff28963241e9d0a4c8b01aab7daeb02)，2026-12-08。
- **一手资料：** [官方项目](../sites/dexremo-2611-15981.md) · [论文归档](../papers/dexremo-2611-15981.md) · [知识详情](../../wiki/entities/paper-dexremo-2611-15981.md)。
- **已发布：** R1 CAD/STL、BOM、装配、力标定、URDF/MJCF；R2 Python 舵机驱动、主从遥操、力传感适配接口和 LeRobot 录制。真实变送器需自行接入读数并应用校准。
- **未见：** 该快照未见论文 ACT/Diffusion Policy 的训练、评测入口、实验权重及完整示范集；仿真资产不是带黏附/碎粒物理的九任务评测包。
- **许可：** 机械硬件与仿真几何网格为 CC BY-NC-SA 4.0；仿真模型与脚本、遥操代码为 MIT。不要把代码许可套到 CAD。
- **核对范围：** `teleop/pyproject.toml`、`cli.py::cmd_record`、`teleop_loop.py::TeleopProcess/TeleopLoop`、`record.py::Recorder`、`force.py`、`kinematics.py`；3 项纯 CPU 力传感检查、12 份 URDF/MJCF XML 解析通过，未接硬件、未运行仿真或重跑论文评测。
