# zkf1997/DART

- **URL（仓库）**: https://github.com/zkf1997/DART
- **URL（项目页）**: https://zkf1997.github.io/DART/
- **维护方**: Kaifeng Zhao 等（ETH Zürich）
- **定位**: **DartControl（ICLR 2025）** 官方代码：自回归潜扩散 **文本→人体运动** 与 **潜空间空间控制**（噪声优化 / RL）实现
- **论文**: arXiv:2410.05260 — 归档见 [`dart_control_arxiv_2410_05260.md`](../papers/dart_control_arxiv_2410_05260.md)
- **核对范围：** 核对 zkf1997/DART@bb67ae1（README.md、demos/*.sh、config_files/、mld/、control/、model/、visualize/）
- **通读：** 已完成

## 仓库要点（维护者速览）

- **开源与许可**：代码与模型权重采用 **Apache 2.0** 协议（`LICENSE`）；依赖 SMPL-X / SMPL-H 模型与 AMASS / BABEL / HumanML3D 数据集，第三方数据与模型各自遵循独立许可。预训练模型权重与演示输入托管于 README 中的 Google Drive 链接。
- **核心模块布局**：
  - `model/mld_vae.py`（`AutoMldVae`）、`model/mld_denoiser.py`（`DenoiserMLP` / `DenoiserTransformer`）：原语 VAE 与潜去噪器核心实现。
  - `mld/train_mvae.py`、`mld/train_mld.py`：原语 VAE 与三阶段 scheduled training 潜扩散训练入口；原语配置见 `config_files/config_hydra/motion_primitive/mp_h2_f8_r4.yaml` 等（`fps: 30, history_length: 2, future_length: 8`）。
  - `mld/rollout_mld.py`（`demos/rollout.sh`）、`mld/rollout_demo.py`（`demos/run_demo.sh`）：离线多段文本组合（`action_1*num_1,...`，每单位 8 帧）与命令行交互实时生成。
  - `mld/optim_mld.py`（`demos/inbetween_babel.sh`、`inbetween_hml.sh`）、`mld/optim_scene_mld.py`（`demos/scene.sh`，结合 `mesh2sdf` 场景 SDF）、`mld/optim_pelvis_global_mld.py`（`demos/traj.sh`）：基于 `ddim10` 的潜噪声梯度优化控制。
  - `control/train_reach_location_mld.py`、`control/test_reach_location_mld.py`（`demos/goal_reach.sh`）：基于 PPO 的文本条件路点到达控制策略训练与推理。
  - `visualize/vis_seq.py`：默认使用 `pyrender` 交互渲染，并导出 `smplx.npz` 配合 SMPL-X Blender Add-on 渲染。
- **性能宣称**：单卡 RTX 4090 **>300 FPS** 生成（BABEL 组合评测 334 FPS）；RL 路点控制 **~240 FPS**；与 FlowMDM 等离线组合基线相比强调 **实时在线**。
- **生态演示**：项目页展示与 **PHC** 物理跟踪组合（消除爬行等动作穿模）、命令行交互 demo、人体–场景 SDF 交互 preliminary 结果。

## 对 wiki 的映射

- 方法页：[dart-control](../../wiki/methods/dart-control.md)
- 论文摘录：[dart_control_arxiv_2410_05260.md](../papers/dart_control_arxiv_2410_05260.md)
- 项目页归档：[dart-control-project.md](../sites/dart-control-project.md)
