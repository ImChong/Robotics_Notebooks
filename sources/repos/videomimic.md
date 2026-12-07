# VideoMimic

> 来源归档（仓库核查）

- **标题：** VideoMimic
- **类型：** repo
- **链接：** <https://github.com/hongsukchoi/VideoMimic>
- **License：** MIT
- **项目页：** <https://videomimic.github.io/> / <https://www.videomimic.net/>
- **对应论文：** [Visual Imitation Enables Contextual Humanoid Control（arXiv:2505.03729）](../papers/videomimic_arxiv_2505_03729.md)
- **核对版本：** `hongsukchoi/VideoMimic@cfded6d`（`cfded6d85dd55893074c844f74a49297e318980c`）
- **入库日期：** 2026-06-08
- **最后更新：** 2026-12-07
- **核对范围：** 通读 `hongsukchoi/VideoMimic@cfded6d` 根 `README.md`、`real2sim/README.md`、`real2sim/docs/commands.md`、`real2sim/process_video.sh`、`real2sim/preprocess_human.sh`、`real2sim/stage2_optimization/megahunter_optimization.py`、`real2sim/stage3_postprocessing/postprocessing_pipeline.py`、`real2sim/stage4_retargeting/robot_motion_retargeting.py`、`simulation/README.md`、`simulation/videomimic_gym/README.md`、`simulation/videomimic_gym/legged_gym/scripts/train_stage_1_mcpt.sh`、`train_stage_2_terrain_rl.sh`、`train_stage_3_distillation.sh`、`train_stage_4_rl_finetune.sh`、`legged_gym/envs/g1/g1_deepmimic.py`、`sim2real/README.md`、`sim2real/scripts/start_robot.sh` 及 `sim2real/videomimic_real/videomimic_inference_real.cpp`；未下载外部数据集或 checkpoint，未在本地实际运行训练与真机部署。
- **通读：** 已完成
- **一句话说明：** UC Berkeley 开源的视频驱动人形模仿学习全栈实现，按 `real2sim/`、`simulation/`、`sim2real/` 三段式组织从单目视频重建与 PyRoKi 重定向到 IsaacGym 四阶段 PPO/DAgger 训练与 Unitree G1 C++ 真机部署的代码与脚本。
- **沉淀到 wiki：** [`wiki/entities/videomimic.md`](../../wiki/entities/videomimic.md)

---

## 仓库三段式结构

| 目录 | 职责 | 关键入口与模块 |
|------|------|----------------|
| `real2sim/` | 单目视频 → 仿真资产与 G1 轨迹 | `preprocess_human.sh`（SAM2 / ViTPose / VIMO / BSTRO）、`process_video.sh`（MegaSaM → MegaHunter → GeoCalib/NKSR → PyRoKi `robot_motion_retargeting.py`），输出 `background_mesh.obj` 与 `retarget_poses_g1.h5`；需双 Conda 环境 `vm1rs`（Py3.12+CUDA12.4）与 `vm1recon`（Py3.10+CUDA11.8） |
| `simulation/` | 四阶段强化学习与蒸馏训练（IsaacGym + rsl_rl） | `videomimic_gym/legged_gym/scripts/train_stage_1_mcpt.sh`（`g1_deepmimic` + AMASS/LAFAN）→ `train_stage_2_terrain_rl.sh`（`g1_deepmimic_proj_heightfield` + `human_motion_list_123_motions.yaml`）→ `train_stage_3_distillation.sh`（`g1_deepmimic_root_heightfield_no_history_dagger`）→ `train_stage_4_rl_finetune.sh`（`bc_loss_coef=0.0` RL 微调）；回放入口 `play_terrain_policy.sh` / `play_flat_policy.sh` / `play_mcpt_policy.sh`（Viser `localhost:8080`） |
| `sim2real/` | Unitree G1 机载 Jetson 部署（ROS Noetic + Unitree SDK2 + LibTorch） | `videomimic_real/videomimic_inference_real.cpp`（订阅 `rt/lowstate` 与 ROS `PointCloud2` 高程图，50 Hz 执行 TorchScript 策略字典并下发 `rt/lowcmd`，`POLICY_DOF_COUNT = 23`）、`scripts/start_robot.sh`（拉起 `elevation_mapping_humanoid` 后执行推理） |

## 开源范围与核查记录

- **已开源：** `real2sim/` 完整重建与重定向流水线、`simulation/` 训练与 Viser 可视化代码、`sim2real/` C++ 部署代码；README 另提供 123 段视频 JPEG 序列（Google Drive）、预训练 checkpoint 与 `download_videomimic_data.sh` 脚本。
- **工程注意：** 仓库明确标注 `sim2real/` 部署代码为参考实现、未做彻底清理；`simulation/README.md` 提示部分端到端训练脚本在预发布阶段未全量回归测试；`train_stage_2` 与 `train_stage_4` 脚本内含硬编码示例 `LOAD_RUN`，复现时需替换为本地或 WandB 实际 run 名称。

## 摘录要点

- 定位：**视频 → 4D 人-场景联合重建 → PyRoKi 重定向 → 四阶段 RL/DAgger 跟踪 → G1 真机高程图控制**。
- [OmniRetarget](../../wiki/entities/paper-hrl-stack-03-omniretarget.md) 论文将其列为重定向基线之一（软惩罚 + 偏地形交互，无硬碰撞/物体交互约束）。
- [CRISP](../../wiki/methods/crisp-real2sim.md) 提出其平面原语 + 接触补全输出可直接替换 VideoMimic 四阶段中的前两阶段资产输入。
