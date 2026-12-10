# agilexrobotics/Agilex-College：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/agilexrobotics/Agilex-College
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`README_EN.md`、`piper/mobilePhoneCtl/main.py`、`piper/cubeAndLineDet/package.xml`、`piper/handpose_det/package.xml`、`piper/piper_kinematics/package.xml`、`isaac_sim/agx_arm_IsaacLab/IsaacLab_Data_Collection/scripts/sb3/train.py`、`isaac_sim/agx_arm_IsaacLab/IsaacLab_Data_Collection/scripts/tools/record_demos.py` 与 `isaac_sim/piper_isaac_sim/`、`limo/RDA_planner/`、`mujoco_demo/` 文档（提交 `c2688be41e`）。
- **通读：** 已完成
- **核对的提交：** `c2688be41e1bc99a9addd555f237a16bc839d936`
- **README：** https://github.com/agilexrobotics/Agilex-College/blob/c2688be41e1bc99a9addd555f237a16bc839d936/README.md
- **维护方短描述：** Agilex College
- **核对结论：** 该仓库为松灵机器人（AgileX Robotics）面向开发者与高校的教程与示例合集，涵盖 Piper/Nero 机械臂 ROS1/ROS2 Catkin 功能包、基于 `piper_sdk` 与 WebSocket/EKF-AHRS 的手机陀螺仪遥操作脚本、Isaac Sim/Isaac Lab（含 `agx_teleop` 与 Stable-Baselines3 PPO 训练及 HDF5 遥操数据采集）、LIMO `RDA_planner` 部署文档及 `mujoco_demo`。各子模块独立组织依赖（ROS1 catkin `package.xml`、Isaac Lab Python 扩展 `pyproject.toml` 与 `AppLauncher` 脚本），并无统一顶层构建脚本。仓库根目录未附带开源许可证文件，README 声明仓内内容仅限个人学习与研究使用，商业复制、修改与衍生开发需书面授权（部分子目录如 `IsaacLab_Data_Collection` 与 `piper_kinematics` 各自标有 BSD 等声明）。本次核对仅基于静态源码与文档检查，未在物理机械臂或仿真环境中实机运行。
- [README_EN.md](https://github.com/agilexrobotics/Agilex-College/blob/c2688be41e1bc99a9addd555f237a16bc839d936/README_EN.md)
- [piper/mobilePhoneCtl/main.py](https://github.com/agilexrobotics/Agilex-College/blob/c2688be41e1bc99a9addd555f237a16bc839d936/piper/mobilePhoneCtl/main.py)
- [isaac_sim/agx_arm_IsaacLab/IsaacLab_Data_Collection/scripts/sb3/train.py](https://github.com/agilexrobotics/Agilex-College/blob/c2688be41e1bc99a9addd555f237a16bc839d936/isaac_sim/agx_arm_IsaacLab/IsaacLab_Data_Collection/scripts/sb3/train.py)
- [isaac_sim/agx_arm_IsaacLab/IsaacLab_Data_Collection/scripts/tools/record_demos.py](https://github.com/agilexrobotics/Agilex-College/blob/c2688be41e1bc99a9addd555f237a16bc839d936/isaac_sim/agx_arm_IsaacLab/IsaacLab_Data_Collection/scripts/tools/record_demos.py)
