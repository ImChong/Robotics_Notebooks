# YanjieZe/GMR：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/YanjieZe/GMR
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`LICENSE`、`pyproject.toml`、`CLAUDE.md`、`DOC.md`、`TEST_MOTIONS.md`、`general_motion_retargeting/__init__.py`、`general_motion_retargeting/data_loader.py`、`general_motion_retargeting/motion_retarget.py`、`scripts/smplx_to_robot.py` 与 `assets/` 部分机器人说明文档（提交 `25f56db79a`）。
- **通读：** 已完成
- **核对的提交：** `25f56db79ac411258b377b6d4ccba0c8ff3372ac`
- **README：** https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/README.md
- **维护方短描述：** \[ICRA 2026\] GMR: General Motion Retargeting. Retarget human motions into diverse humanoid robots in real time on CPU. Retargeter for
- **文档段落：** 入门指引、数据入口说明
- **核对结论：** GMR（General Motion Retargeting，ICRA 2026 / v0.2.0）是将多源人体动作（SMPL-X/AMASS/OMOMO、LAFAN1/Nokov/Xsens BVH、OptiTrack FBX、GVHMR 单目视频及 XRoboToolkit 实时流）在 CPU 上实时重定向至多种人形机器人的 Python 开源工具包，已内置包括 Unitree G1/H1/H1_2/H2、Booster T1/K1、PND Adam Lite、Fourier GR3/N1、PAL Talos、TienKung、Kuavo S45、Galaxea R1 Pro 等十余款机器人的 MuJoCo MJCF 资产与 JSON IK 映射配置。核心类 `GeneralMotionRetargeting`（`general_motion_retargeting/motion_retarget.py`）加载机器人 `mujoco.MjModel` 与对应 `ik_configs/*.json`，按 `actual_human_height` 缩放人体比例，构建 `mink.Configuration`、两阶段 `mink.FrameTask` 以及关节位置/可选速度限位（`ConfigurationLimit` / `VelocityLimit`），默认使用 `daqp` 求解器（`qpsolvers[proxqp]` 与 `mink`）完成逐帧全身逆运动学解算；脚本入口（如 `scripts/smplx_to_robot.py`）则支持通过 `RobotMotionViewer` 进行 MuJoCo 实时渲染、MP4 录屏及 `.pkl`（及批量 `.csv`）轨迹导出。项目采用 MIT 协议开源（部分第三方机器人模型如 H2 源自 Apache-2.0 仓库，SMPL-X 人体模型需自行准备）；本次核对仅基于静态源码与配置读取，未执行实时重定向跑分测试。
- [README.md](https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/README.md)
- [pyproject.toml](https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/pyproject.toml)
- [general_motion_retargeting/motion_retarget.py](https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/general_motion_retargeting/motion_retarget.py)
- [scripts/smplx_to_robot.py](https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/scripts/smplx_to_robot.py)
