# ShadowMimic 官方源码

- **类型：** repo
- **代码：** [PoirotJin/ShadowMimic](https://github.com/PoirotJin/ShadowMimic)
- **核查版本：** [`c64ceb3`](https://github.com/PoirotJin/ShadowMimic/tree/c64ceb3698694df495396fe4df5916ce415bb5a4)（`main` 分支，2026-12-21 提交，2026-12-23 核查；2027-01-01 再核对远端 HEAD 仍为该提交；`pyproject.toml` 包版本 `0.1.0`）
- **代码许可证：** [MIT](https://github.com/PoirotJin/ShadowMimic/blob/c64ceb3698694df495396fe4df5916ce415bb5a4/LICENSE)
- **论文：** [ShadowMimic 原文归档](../papers/shadowmimic_arxiv_2612_29589.md)（arXiv:2612.29589v2）
- **项目入口：** 仓库主页字段为空，核查时未见独立项目站或 GitHub Releases 附件；仓库根目录附 1 段 Unitree G1 Sim2Sim/Sim2Real 演示视频 [`g1_demo.mp4`](https://github.com/PoirotJin/ShadowMimic/blob/main/g1_demo.mp4)（1280×720，H.264，约 17.4 MB）。
- **沉淀到 wiki：** [ShadowMimic](../../wiki/entities/paper-shadowmimic.md)

## 公开目录与入口

| 用途 | 入口与核心模块 | 核对内容 |
|---|---|---|
| Stage I 训练与 Stage III R2S 适配 | `scripts/train_physmimic.py`、`configs/shadowmimic_stage1.json`、`physmimic/trainer.py`、`physmimic/models.py`、`physmimic/mjlab_adapter.py`、`physmimic/fast_kinematics.py`、`physmimic/real2sim.py` | 构造 `CleanResidualActor`、四模态 $\mathrm{SE}(3)$ 世界模型 `PhysicsAnchoredWorldModel` 与 `TerminalValueCritic`（R-SHAC）；支持 `--mock` CPU 模拟环境；传入 `--resume` + `--real_motor_profile` + `--r2s_cohort_id_in_c_phys` 时用 `Real2SimPlantAdapter` 注入辨识配置并在 `reset_cohort_norm_stats` 中重置 `RunningNorm` 组别通道。 |
| Stage II $F_0$ 校准与在线延迟补偿 | `scripts/train_stage2_compensator.py`、`configs/shadowmimic_stage2*.json`、`physmimic/stage2_trainer.py`、`physmimic/stage2_compensator.py` | `load_frozen_stage1_policy` 冻结 Stage I 策略；`Stage2CompensatorTrainer.calibrate_f0` 在加抖动名义轨迹上拟合并永久冻结 44 维 `ProprioceptiveWorldModelSlice`（$F_0$）；`train_compensator` 在 `PlantMismatchWrapper` 混合失配环境下训练 GRU `DualResidualCompensator`。含 4 份消融配置（`forecast_only`、`nof0_gated`、`nof0_gru`、`tracking_gated`）。 |
| Stage III 盲辨识与真机日志诊断 | `scripts/diagnose_stage2_log.py`、`scripts/run_real_stage3_diagnosis.py`、`physmimic/stage2_compensator.py`（`diagnose_motor_aging`）、`physmimic/real2sim.py`（`profile_from_diagnosis`、`RealMotorProfile`） | 不运行仿真器滚动：先在 `0..3` 拍内扫描通信/执行延迟，再用 220 步 Adam 通过冻结 $F_0$ 联合拟合 21 关节 7 参数（`kp_scale`、`damping_extra`、`joint_bias_rad`、`torque_limit_scale`、`bemf_droop`、`backlash_rad`、`coulomb_fric_rad`），导出 `RealMotorProfile` JSON；`run_real_stage3_diagnosis.py` 针对真机 50 Hz `.npz` 遥测日志做 70/30 时序划分并评估留出一步 $F_0$ RMSE。 |
| 6 植物 OOF 恢复边界与对照脚本 | `physmimic/oof_plants.py`（`OOF_PLANT_SPECS`、`OOFPlantAdapter`）、`scripts/eval_oof_h2_and_sysid.py`、`scripts/train_learned_residual.py`、`scripts/eval_multistep_model_selection.py`、`scripts/eval_log_noise_sensitivity.py`、`scripts/eval_stage2_suite.py`、`scripts/eval_stress_suite.py` | 覆盖 `oof_torque_lag_mild/severe`、`oof_hysteresis_rleg`、`oof_payload_torso_15kg_com`、`oof_payload_rleg_13kg`、`oof_low_friction_015` 等 OOF 植物、无界/有界残差 MLP（`LearnedDeltaActionMLP`）、$H=16$ 开环多步筛选与日志噪声敏感度评测。 |
| ONNX 导出、纯 MuJoCo Sim2Sim 与站立推理 | `scripts/export_onnx_and_sim2sim.py`（`DeployActorWrapper`、`DeployStage2Wrapper`）、`scripts/g1_deploy_inference.py`（`G1Phase`、`SoftEStopGuard`） | 零 `mjlab`/零全局 XY 依赖的纯 CPU MuJoCo（500 Hz 仿真 / 50 Hz 控制）Sim2Sim 审计与 ONNX 导出；`g1_deploy_inference.py` 实现 `STAND_HOLD → LEAD_IN → TRACKING → LEAD_OUT → END_HOLD / SOFT_ESTOP` 状态机与 50/500 Hz 纯本体看门狗，并提供 `sdk2_lowcmd_damping()` 载荷格式。 |
| 单元测试（CPU） | `tests/test_physmimic_v6_clean.py`、`tests/test_stage2_compensator.py`、`tests/test_real2sim.py` | 使用纯 PyTorch `MockMjlabAdapter`，不依赖外部动作集与 GPU 仿真器。 |

## v2 复查

在同一公开代码提交下，`physmimic/stage2_compensator.py` 的 `expand_dq_from_y` 首先建 21 维零张量再按 `valid_vel_idx` 填入 17 维观测；`diagnose_motor_aging` 的速度依赖三项（附加阻尼、库仑阻力、速度降额）在这四关节的零填充输入下不进入数据损失梯度。源码保留 147 个名义参数字段，与 v2 澄清的 135 个数据活跃项一致。实际源码使用 p=8 soft-clamp，内部 ratio 限至 8 并对参数施加边界和名义先验；位置及已缩放速度误差权重分别为 1 和 $4\Delta t^2$。

本次从同一提交稀疏拉取文本源码，32 份 Python 文件 AST 解析通过；环境未安装 PyTorch，因此未运行官方 CPU 单测或模型。论文式（9）/（10）纯 Python 合成数值验证与表格复算见原文归档，不代表完整源码运行或硬件复现。视频入口已确认仍公开，未下载重新评判逐帧动作；未见新版 checkpoint、真实遥测或独立项目页面。

## 开源范围与核对说明

- **已公开：** Stage I/II/III 完整训练、盲辨识、OOF 基准、ONNX 导出、纯 CPU MuJoCo Sim2Sim 与安全看门狗源码、6 份 JSON 配置、3 组 CPU 单元测试及 1 段 G1 演示视频 `g1_demo.mp4`（MIT 许可）。
- **未随仓发布（需自行准备或训练）：** 预训练权重（例如脚本默认路径指向的 `assets_sim2sim/ckpts/s1_v6_s42.pt` 与 `s2_v6_f0_s42.pt`）、外部动作数据集（`g1_motions.npz`、AMASS/LAFAN1/MoMask 片段）、Unitree G1 MJCF（`g1_21dof.xml`）及外部 `SuperMimic`/`mjlab` 依赖（`--supermimic_root`）、Jetson Orin 上 200 Hz CycloneDDS 实机控制进程与真机 `.npz` 遥测日志、以及论文提及的第二种 21-DoF 人形本体配置与补充视频。
- **CLI 参数核对：** `README.md` Quickstart 中示例参数写成 `--mjcf` 和 `--out_dir`，而 `scripts/train_physmimic.py` 与 `scripts/train_stage2_compensator.py` 实际解析的参数名为 `--mjcf_path` 与 `--out`；使用脚本时以 `--help` 和源码 `parse_args()` 为准。
- **21-DoF 关节映射（核自 `physmimic/mjlab_adapter.py`）：** `G1_21_JOINT_NAMES` 顺序为左腿 0–5（`hip_pitch/roll/yaw`、`knee`、`ankle_pitch/roll`）、右腿 6–11（同序）、腰部 12（`waist_yaw_joint`）、左臂 13–16（`shoulder_pitch/roll/yaw`、`elbow`）、右臂 17–20（同序）；44 维 $y_t$ 排除的 4 个并联踝速度通道即索引 4、5、10、11。
