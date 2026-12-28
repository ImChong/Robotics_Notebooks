---
type: entity
project_id: gowam
arxiv: "2612.28160"
project: https://go-wam.github.io/
code: https://github.com/Go-WAM/GoWAM
weights: https://huggingface.co/WhitemainJoey/GoWAM
tags: [paper, world-action-models, manipulation, video-generation, scu, zju, gigaai]
status: complete
updated: 2026-12-28
summary: "联合预测近期帧与事件对齐子任务完成帧，并以子任务结构化历史记忆经联合视频–动作自蒸馏传给无记忆学生；无机器人预训练下 20 子任务装包真机达 70%（超 π₀.₅ 50 pp）。"
original: ../../sources/papers/gowam-arxiv-2612-28160.md
sources:
  - ../../sources/papers/gowam-arxiv-2612-28160.md
  - ../../sources/sites/gowam.md
  - ../../sources/repos/gowam.md
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
related:
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ../overview/embodied-ai-year-end-39-projects-technology-map.md
---

# GoWAM：带子目标想象的目标感知世界动作模型

[arXiv:2612.28160v1](https://arxiv.org/abs/2612.28160) · [项目页](https://go-wam.github.io/) · [GitHub（MIT）](https://github.com/Go-WAM/GoWAM) · [权重（HF）](https://huggingface.co/WhitemainJoey/GoWAM)

## 一句话定义

在训练期联合预测短期未来帧与「当前子任务完成事件帧」，并借子任务历史记忆与联合视频–动作自蒸馏将进度感知注入共享权重学生，实现部署期零记忆、零视频生成的长程操作 WAM。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GoWAM | Goal-aware World Action Model | 本文目标感知世界动作模型 |
| MoT | Mixture-of-Transformers | Wan2.2-TI2V-5B 视频专家与 ActionDiT 动作专家架构 |
| KD | Knowledge Distillation | 本文指有记忆到无记忆分支的联合速度自蒸馏 |
| FIFO | First-In-First-Out | 保留初始帧 + 最近 $N=4$ 个完成帧的记忆策略 |
| VAE | Variational Autoencoder | 带时间压缩的视频编码器（混合组加权类型嵌入） |

## 核心信息

| 项目 | 说明 |
|------|------|
| 论文标题 | GoWAM: World Action Models with Subgoal Imagination |
| 机构 | 四川大学（SCU）、浙江大学（ZJU）、极佳视界（GigaAI） |
| 版本 | arXiv:2612.28160v1（2026-12-17） |
| 骨干 / 评测 | Wan2.2-TI2V-5B + ActionDiT；LIBERO-Plus、RoboDojo、真机 PiperX（3 任务） |
| 开源状态 | **已开源（MIT）**，含模型/训练/评测代码与 Hugging Face 权重 |

## 为什么重要

短期视觉预测只告诉模型「下一秒抽屉怎么动」，却不告诉模型「还要拉开多远才能伸手拿东西」；而盲目拉长固定预测视野反而降低性能（实验显示从 77.50% 降至 73.10%）。

## 核心原理

1. **子目标引导视觉监督**：按时间排序拼接 $K=4$ 帧近期未来与当前子任务完成帧 $g_t=x_{\tau_t}$；针对 VAE 时间压缩可能混叠两种帧，引入按子目标占比加权的可学习类型嵌入 $e_{\mathrm{short}}/e_{\mathrm{subgoal}}$。动作 token 被禁止关注未来视频 token，确保推理无需生成视频。
2. **子任务结构化历史记忆**：$\mathcal{M}_t = [x_0, g^{(1)}, \dots, g^{(n_t)}, x_\varnothing, \dots]$（保留初始帧 + 最近 $N=4$ 个完成帧），经冻结 VAE + 共享 MLP 投影到文本嵌入空间，通过与文本交叉注意力并行的分支注入视频与动作专家（Value 投影零初始化）。
3. **联合视频–动作自蒸馏**：同一权重做有记忆 / 无记忆双前向（共享噪声与流时间步，文本独立 0.5 dropout），以停梯度有记忆预测蒸馏无记忆预测：$\mathcal{L} = \mathcal{L}_{\mathrm{FM}}^{\mathrm{mem}} + \mathcal{L}_{\mathrm{FM}}^{\mathrm{null}} + \lambda(\mathcal{D}_{\mathrm{video}} + \mathcal{D}_{\mathrm{action}})$（$\lambda=0.5$）。部署仅走无记忆路径直出动作块。

## 流程总览

```mermaid
flowchart TD
  OBS["当前观测 o_t + 指令 ℓ"] --> T["有记忆前向（+ 初始/历史完成帧 M_t）"]
  OBS --> S["无记忆前向（推理唯一路径）"]
  T --> SUP["联合监督：短期帧 + 事件对齐子目标帧 + 动作"]
  S --> SUP
  T -.->|stop-grad 联合视频+动作蒸馏 λ=0.5| S
  S --> ACT["部署期直接预测动作 chunk（零记忆/零生视频）"]
```

## 源码运行时序图

对齐开源仓 `Go-WAM/GoWAM` 的 `training/scripts/train.py`、`scripts/evaluate.py`、`scripts/evaluate_robodojo.py` 与 `scripts/download_models.py`。

```mermaid
sequenceDiagram
    autonumber
    participant DL as scripts/download_models.py
    participant TR as training/scripts/train.py (Hydra+accelerate)
    participant RT as fastwam.runtime.run_training
    participant EV as scripts/evaluate.py (LIBERO-Plus)
    participant RD as scripts/evaluate_robodojo.py (RoboDojo)
    DL->>DL: 拉取 model.pt / dataset_stats.json 并校验 SHA256
    TR->>RT: load configs/train → run_training(cfg) (8 GPU ZeRO-1)
    RT-->>EV: checkpoints/libero_plus_best/model.pt
    EV->>EV: smoke / full (10,030 任务) → comparison.json
    RT-->>RD: checkpoints/robodojo/model.pt
    RD->>RD: install_policy.py 注入适配器 → 2,100 回合评测
```

复现路径：`python scripts/download_models.py --benchmark libero-plus --output checkpoints/libero_plus_best` → 准备 `Wan-AI/Wan2.2-TI2V-5B` 与 `Wan2.1-T2V-1.3B` 公共组件 → 运行 `python scripts/evaluate.py --mode smoke` 或 `full`；训练入口为 `training/scripts/train.py`（LIBERO-Plus，8×A800）与 `robodojo/scripts/train.py`（32 GPU）。

## 实验与评测

- **LIBERO-Plus（10,030 任务，无机器人数据预训练）**：**78.72%**（7,896/10,030），高于 SG-WAM 73.0%、ST-WAM 72.8%、4D-WAM 71.0%、Fast-WAM 51.5%，且超过部分预训练 VLA（X-VLA 71.4%、VLA-JEPA 77.9%）；Language 维度 93.2% 居全表第一。
- **RoboDojo（54 配置 / 42 任务 / 2,100 回合）**：无预训练组第一，均分 **10.64 / 成功率 7.25%**（vs X-WAM 7.69 / 3.83%），Long-Horizon 22.36 / 13.75%、Precision 15.46 / 11.00%。
- **PiperX 真机（各 20 次）**：Microwave（4 子任务）**100%**（76 次/h）、Stack Plates **100%**（122 次/h）、Pack Handbag（20 子任务含拉链可变形）**70%**（24 次/h，为 $\pi_{0.5}$ 20% 的 3.5× 成功率与 4× 吞吐；Fast-WAM 10%）。
- **关键消融**：基线 66.34% → +子目标 **78.08%** → +记忆无蒸馏 77.46% → +联合蒸馏 **78.72%**；单用视频蒸馏（75.07%）或单用动作蒸馏（75.99%）均逊于无蒸馏（77.02%），联合蒸馏才升至 **78.70%**；时间排序（78.26%）优于重复子目标（74.45%）与中间剪辑（72.52%）。

## 与其他工作对比

- 相比 **Fast-WAM**：同样实现推理无未来视频生成，但补上事件对齐子目标监督与历史记忆自蒸馏，LIBERO-Plus 高 +27.2 pp。
- 相比 **ProWAM**：用「事件完成的真实帧」替代「固定进度百分比」，并在部署期完全省去显式子目标生成。

## 工程实践

- 依赖与权重分离：除 HF GoWAM 权重外，需按 `docs/MODELS.md` 放置 Wan2.2-TI2V-5B VAE/T5 编码器与 Wan2.1 tokenizer；LIBERO-Plus 与 RoboDojo 使用独立 Conda 环境。
- 若仅把历史记忆挂上而不做联合自蒸馏，无记忆推理反而微降（78.08%→77.46%）。

## 局限与风险

- 论文受算力限制尚未开展大规模机器人数据预训练（与 $\pi_{0.5}$ 的 LIBERO-Plus 85.7% 仍有差距，但在无预训练组领先）。
- 训练需要子任务完成时刻标注（`subgoal` 帧切分），迁移新数据集需补齐阶段边界标签。

## 结论

**一句话总判：长程 WAM 要学的是「这一步该收在什么状态」，而不是盲目预测更远的像素；事件对齐子目标 + 联合双模态自蒸馏是零推理负担换取长程进度的利器。**

1. **盲目拉长视野反有害**：Extended-Horizon 掉 4.4 pp，事件对齐子目标才提点。
2. **蒸馏必须视频与动作同蒸**：单独蒸任一模态反而低于无蒸馏基线 1–2 pp。
3. **时间排序很关键**：混合 VAE 压缩组里靠类型嵌入区分近期帧与完成帧。

## 关联页面

- [世界–动作模型](../concepts/world-action-models.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [操作任务](../tasks/manipulation.md)
- [具身智能年末 39 项目技术地图](../overview/embodied-ai-year-end-39-projects-technology-map.md)

## 参考来源

- [GoWAM 论文全文归档（arXiv:2612.28160）](../../sources/papers/gowam-arxiv-2612-28160.md)
- [GoWAM 官方项目页归档](../../sources/sites/gowam.md)
- [GoWAM 官方开源仓归档（MIT）](../../sources/repos/gowam.md)
- [具身智能研究室年末 39 项目盘点](../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 推荐继续阅读

- [GoWAM arXiv 原文](https://arxiv.org/abs/2612.28160)
- [GoWAM GitHub 仓库](https://github.com/Go-WAM/GoWAM)
