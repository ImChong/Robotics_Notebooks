# HUST-3W/GMR_autoik：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/HUST-3W/GMR_autoik
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `cb218bea` 核对 `README.md`、`LICENSE`、`setup.py`、`CLAUDE.md`、`DOC.md`、`TEST_MOTIONS.md`、`assets/*/README.md`、`general_motion_retargeting/motion_retarget.py`、`general_motion_retargeting/kinematics_model.py`、`general_motion_retargeting/data_loader.py`、`ik_config_manager/generate_keypoint_mapping_bvh.py`、`ik_config_manager/generate_keypoint_mapping_smplx.py` 与 `scripts/smplx_to_robot.py`
- **通读：** 已完成
- **核对的提交：** `cb218beab3ab36ffae63215a3d1ffc10b28e9f12`
- **README：** https://github.com/HUST-3W/GMR_autoik/blob/cb218beab3ab36ffae63215a3d1ffc10b28e9f12/README.md
- **维护方短描述：** \[arXiv 2025\] GMR: General Motion Retargeting. Retarget human motions into diverse humanoid robots in real time on CPU. Add IK-CONFIG
- **核对结论：** 该仓库是在 `YanjieZe/GMR`（基于 Mink 与 MuJoCo 的 CPU 实时通用人形动作重定向框架，MIT 许可）基础上扩展而来的分支，新增 `ik_config_manager/` 工具链用于在 T-pose 下自动优化并生成人形机器人的 `human_scale_table`、`pos_offsets` 与 `quat_offsets`（写入 `ik_configs/*.json`）。核心类 `GeneralMotionRetargeting` 通过两阶段 `mink.FrameTask` 与 `mink.solve_ik`（默认 `daqp` 求解器）按 MuJoCo 子步积分求解机器人 `qpos` 与帧平均 `avg_qvel`，`scripts/smplx_to_robot.py` 等脚本还支持导出后的根部速度差分一致性校验。包版本 `0.2.0`，要求 Python `>=3.10`，依赖 `mujoco`、`mink`、`qpsolvers[proxqp]`、`smplx`、`lxml` 与 `matplotlib`（需用户自行准备 SMPL-X 人体模型文件）。
- [README.md](https://github.com/HUST-3W/GMR_autoik/blob/cb218beab3ab36ffae63215a3d1ffc10b28e9f12/README.md)
- [general_motion_retargeting/motion_retarget.py](https://github.com/HUST-3W/GMR_autoik/blob/cb218beab3ab36ffae63215a3d1ffc10b28e9f12/general_motion_retargeting/motion_retarget.py)
- [ik_config_manager/generate_keypoint_mapping_bvh.py](https://github.com/HUST-3W/GMR_autoik/blob/cb218beab3ab36ffae63215a3d1ffc10b28e9f12/ik_config_manager/generate_keypoint_mapping_bvh.py)
- [scripts/smplx_to_robot.py](https://github.com/HUST-3W/GMR_autoik/blob/cb218beab3ab36ffae63215a3d1ffc10b28e9f12/scripts/smplx_to_robot.py)
