# microsoft/soc-fine-tuning-sd（Adjoint Matching 官方代码）

> 来源归档

- **标题：** Stochastic Optimal Control Fine-Tuning of Stable Diffusion
- **代码：** <https://github.com/microsoft/soc-fine-tuning-sd>
- **论文：** [arXiv:2409.08861](../papers/adjoint_matching_arxiv_2409_08861.md)（ICLR 2025）
- **类型：** repo
- **默认分支：** `main`（最近推送 `2025-05-30`）
- **许可证：** MIT（77 stars）
- **核查日期：** 2026-12-28
- **一句话说明：** 基于 PyTorch Lightning + Diffusers 的随机最优控制奖励微调实现（面向 `runwayml/stable-diffusion-v1-5`），实现 `AMTrainer`、`BufferAMTrainer` 与 memoryless `SOCDDIMScheduler`。

## 关键入口与模块

| 路径 | 职责 |
|---|---|
| `src/train.py` | 训练入口（`--config configs/multi_prompt.yaml` 或 `multi_prompt_buffer.yaml`），组装 `PromptDataModule`/`BufferPromptDataModule` 与 `AMTrainer`/`BufferAMTrainer` |
| `src/trainers/soc_trainer.py` | 随机最优控制基类 |
| `src/trainers/am_trainer.py` | `generate_trajectories` → `compute_adjoints`（`grad_rewards` + 反向 `grad_inner_product`）→ 分层时间步采样（60% 前后分层）→ `evaluate_controls` → 分位数 EMA 裁剪损失 |
| `src/SOC_DDIM_scheduler.py` | 支持 memoryless 噪声调度（`η ≥ 1`，默认 `η=1`）的扩展 DDIM 调度器 |
| `src/evaluate_checkpoint.py` | 检查点评测（ImageReward、CLIP-Score、HPS、DreamSim Var） |

## 启动示例（README）

```bash
python src/train.py --config configs/multi_prompt.yaml
python src/train.py --config configs/multi_prompt_buffer.yaml
python src/evaluate_checkpoint.py --num_samples_per_prompt 10 --ckpt path/to/model.ckpt --eta 0.0
```

## 边界说明

- 本仓库面向 Stable Diffusion 1.5（DDIM `η=1`），并非论文 Table 2 所用 Meta 内部授权数据预训练的 latent Flow Matching 模型。
- README 明确讨论三种 CFG 接入方式：仅轨迹采样用 CFG 经验效果最佳但理论有失配；全流程用 CFG 理论上对应倾斜 CFG 分布但 lean adjoint ODE 易范数爆炸。

## 关联归档

- [Adjoint Matching 实体页](../../wiki/entities/paper-adjoint-matching.md)
- [Adjoint Matching 论文归档](../papers/adjoint_matching_arxiv_2409_08861.md)
