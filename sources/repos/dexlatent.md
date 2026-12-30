# EmptyBlueBox/DexLatent（XL-VLA 潜空间官方仓库）

- **仓库：** <https://github.com/EmptyBlueBox/DexLatent>
- **类型：** repo
- **关联论文：** <https://arxiv.org/abs/2603.10158>（CVPR 2026 Highlight）
- **项目页：** <https://xl-vla.github.io>
- **许可：** MIT（GitHub API 确认 `license: MIT`）
- **最近推送：** 2026-07-03（核查日 2026-12-30，137 stars）
- **开放状态：** **部分开源** — 仅发布跨手潜空间自编码器 `HandLatent`（训练、推理、可视化脚本 + `Checkpoints/20260311_225425/checkpoint_epoch_1000.pt` + `Dataset/demo.npz`）；**不包含** π₀ VLA 策略训练/部署代码与 2M state-action pairs 完整数据集。

## 核对的模块与入口

- 训练入口：`uv run -m HandLatent.train`（默认 `--num_steps 1000 --batch_size 1024 --learning_rate 2e-3 --pinch_template_count 2048 --seed 42`，覆盖 `xarm7_xhand_right`、`xarm7_ability_right`、`xarm7_inspire_right`、`xarm7_paxini_right`）
- 推理与可视化入口：`uv run -m HandLatent.infer`（读取 `Dataset/demo.npz`，调用 `HandLatent.ik.pink_align_arm` 与 Rerun 可视化源轨迹与四手解码轨迹）
- 核心实现：`HandLatent/model.py`（`HandAutoencoder`、`compute_pinch_loss`、`CrossEmbodimentTrainer`）、`HandLatent/kinematics.py`、`HandLatent/ik.py`、`HandLatent/visualize.py`
- *代码与论文细节注记：* 仓库同时编码/解码手臂与手（`latent_arm` / `latent_hand` + Pink 臂对齐 IK），并含 `pinch_template_count=2048` 捏合模板采样。

## 关联归档

- 论文摘录：[xl_vla_arxiv_2603_10158.md](../papers/xl_vla_arxiv_2603_10158.md)
- 项目页：[xl-vla.md](../sites/xl-vla.md)
- wiki 实体页：[paper-xl-vla.md](../../wiki/entities/paper-xl-vla.md)
