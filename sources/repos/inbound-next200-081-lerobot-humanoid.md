# LeRobot Humanoid｜固定一手资料核对

- **类型：** repos
- **一手原文：** <https://github.com/huggingface/lerobot-humanoid-runtime/blob/e4dc62795e83b2e69580cad4d3229bdb558e912e/README.md>
- **核对范围：** 固定运行时与硬件仓 README 的 12-DoF 双足目标、模型与控制分支、校准、BOM 分工和 LeRobot 采集。
- **核对日期：** 2026-12-12
- **通读：** 已完成

- [固定硬件 README](https://github.com/huggingface/lerobot-humanoid-hardware/blob/8171f5799b046f8a696e7b787a34226f119c4797/README.md)

## 核对要点

运行时把 MuJoCo SimBipedalRobotController 和面向 CAN 的 BipedalRobotController 分开；模型 runner 支持 ONNX/Torch。硬件仓有独立 CAD/BOM，机械资产不等于已训练策略。

## 工程应用与适用边界

从仿真和不发 CAN 的 mock 盘点关节顺序与归一化；真实设备校准要遵守仓库 Safety First，不沿用仿真自动使能。

当前平台为无臂 12-DoF 双足，不能按完整人形操作平台来选型；未自行调试真机。
