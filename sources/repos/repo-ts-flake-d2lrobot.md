# ts-flake/d2lrobot：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ts-flake/d2lrobot
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `8c41831845409876b35c2166aab390af1b5b77ec` 下的 `LICENSE`、`embodied/xlerobot/README.md`、`embodied/xlerobot/software/examples/xlerobot/teleoperate_vr.py`、`embodied/xlerobot/XLeVR/xlevr/inputs/vr_ws_server.py`、`ml/diffusion_policy/conditional_unet_1d.py`、`ml/diffusion_policy/diffusion_policy.py`、`sim/genesis_home/robot.py` 与 `sim/robotwin/README.md`（仓库根目录不含 `README.md`）。
- **通读：** 已完成
- **核对的提交：** `8c41831845409876b35c2166aab390af1b5b77ec`
- **维护方短描述：** A collection of tutorials, notes, and practices for learning robotics.
- **核对结论：** `ts-flake/d2lrobot` 是一个采用 Apache-2.0 协议开源的机器人学习与工程练习集合仓库（根目录无顶层 `README.md`），按目录分为实体硬件与遥操作（`embodied/`）、机器学习与扩散策略练习（`ml/`）和物理仿真（`sim/`）三大板块。其中 `embodied/xlerobot/` 基于 XLeRobot 适配了 LeRobot 风格 VR/手柄遥操作管线（`XLeVR` WebSocket 服务、`RRKinematics` 与 `teleoperate_vr.py`，该子目录 README 已标注迁移至 `lerobot-xlerobot` 并停止维护），并附带 `so101_yaw_follower/` 与 `jetson/` 的 STEP/3MF 结构件模型；`ml/` 存放了扩散策略的一维条件 UNet（`conditional_unet_1d.py`）与初版框架草稿（`diffusion_policy.py` 仅定义 `__init__`）以及实验 Notebook；`sim/` 涵盖 Genesis 仿真脚本（`sim/genesis_home/robot.py`）、Isaac Sim UR5e/UR10 MoveIt 配置与 RoboTwin2.0 机械臂接入说明（`sim/robotwin/README.md`）。

## 已核对的关键文件

- [embodied/xlerobot/README.md](https://github.com/ts-flake/d2lrobot/blob/8c41831845409876b35c2166aab390af1b5b77ec/embodied/xlerobot/README.md)
- [embodied/xlerobot/software/examples/xlerobot/teleoperate_vr.py](https://github.com/ts-flake/d2lrobot/blob/8c41831845409876b35c2166aab390af1b5b77ec/embodied/xlerobot/software/examples/xlerobot/teleoperate_vr.py)
- [ml/diffusion_policy/conditional_unet_1d.py](https://github.com/ts-flake/d2lrobot/blob/8c41831845409876b35c2166aab390af1b5b77ec/ml/diffusion_policy/conditional_unet_1d.py)
- [sim/genesis_home/robot.py](https://github.com/ts-flake/d2lrobot/blob/8c41831845409876b35c2166aab390af1b5b77ec/sim/genesis_home/robot.py)
- [sim/robotwin/README.md](https://github.com/ts-flake/d2lrobot/blob/8c41831845409876b35c2166aab390af1b5b77ec/sim/robotwin/README.md)
