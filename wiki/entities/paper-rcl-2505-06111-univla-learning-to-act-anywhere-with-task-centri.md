---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2505.06111"
venue: "RSS 2025 (arXiv author comments)"
summary: "UniVLA learns a discrete action vocabulary from language-annotated videos, teaches a vision-language policy to predict that vocabulary, and adapts a visual-conditioned head to physical controls. Its distinguishing idea i"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2505_06111_univla-learning-to-act-anywhere-with-tas.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/repos/opendrivelab-univla.md
original:
  - ../../sources/papers/rcl_awesome_wam_2505_06111_univla-learning-to-act-anywhere-with-tas.md
authors:
  - "Qingwen Bu"
  - "Yanting Yang"
  - "Jisong Cai"
  - "Shenyuan Gao"
  - "Guanghui Ren"
  - "Maoqing Yao"
  - "Ping Luo"
  - "Hongyang Li"
---

# UniVLA: Task-Centric Latent Actions（arXiv:2505.06111）

**UniVLA: Learning to Act Anywhere with Task-centric Latent Actions** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 257/564** 篇，分组 **VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2505.06111v3 作者元数据](https://arxiv.org/abs/2505.06111v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

UniVLA learns a discrete action vocabulary from language-annotated videos, teaches a vision-language policy to predict that vocabulary, and adapts a visual-conditioned head to physical controls. Its distinguishing idea is to separate task-relevant motion from distracting changes before policy pretraining. Strong man...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- UniVLA learns a discrete action vocabulary from language-annotated videos, teaches a vision-language policy to predict that vocabulary, and adapts a visual-conditioned head to physical controls. Its distinguishing idea is to separate task-relevant motion from distracting changes before policy pretraining. Strong man...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["跨本体视频：机器人演示 + 第一视角人类视频"] --> B["DINOv2 特征 + T5 语言指令"]
    B --> C["阶段 1：语言条件下学习任务无关 latent action（VQ-VAE，IDM 编码器 + FDM 解码器）"]
    C --> D["阶段 2：冻结任务无关码本，新增码本学习任务相关 latent action"]
    D --> E["给任意视频帧打 latent action 伪标签"]
    E --> F["预训练通用策略：Prismatic-7B 自回归预测 latent action token ACT_1…ACT_C"]
    F --> G["下游后训练：多头注意力池化 + action decoder，解码为动作块"]
    G --> H["LoRA 微调，联合 next-latent-action 损失与低层动作 L1 损失"]
    H --> I["部署到具体机器人本体"]
```

图依据：论文 §III-A/B/C / Fig.2、Fig.3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 257/564 |
| 分组 | VLA |
| 出处 | RSS 2025 (arXiv author comments) |
| 论文 | <https://arxiv.org/abs/2505.06111> |
| 子类 / 象限 | 潜动作预训练 · 自回归VLA |

## 核心机制（归纳）

### 策展导读要点

UniVLA learns a discrete action vocabulary from language-annotated videos, teaches a vision-language policy to predict that vocabulary, and adapts a visual-conditioned head to physical controls. Its distinguishing idea is to separate task-relevant motion from distracting changes before policy pretraining. Strong man...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2505.06111) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「UniVLA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **VLA**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 训练进程
  participant T as train.py
  participant V as 预训练 VLM
  participant D as VLA 数据管线
  participant S as 训练策略
  U->>T: 传入 TrainConfig
  T->>V: 加载视觉语言骨干
  T->>D: 按模型配置构建数据集与批处理器
  T->>S: 启动分布式训练
  S->>D: 消费训练批次
```

图覆盖 OpenDriveLab 的 UniVLA 下游训练入口，任务中心潜动作模型的训练有独立入口。

> 核对依据（2026-12-07）：[`OpenDriveLab/UniVLA@0ab9e9dd`](https://github.com/OpenDriveLab/UniVLA/tree/0ab9e9dd3074ffa14fdd1a00aa2aa84e4f8e1352) 的 [`vla-scripts/train.py`](https://github.com/OpenDriveLab/UniVLA/blob/0ab9e9dd3074ffa14fdd1a00aa2aa84e4f8e1352/vla-scripts/train.py)。

## 常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

CALVIN ABC→D 平均连续完成 3.80 项，五项全完成 56.5%。SimplerEnv 仅训练解码器为 35.4%，完整微调按 Table A-III 为 47.9%。真机四任务完整预训练版平均 81.7%。

SimplerEnv 正文段落给完整微调 42.7%，与附录表的 47.9% 冲突，记录表值并保留差异。预训练包含 BridgeData，不能把此拆分解读为对其布局的零样本检验。

## 工程实践

分别核对潜动作预训练和下游微调的数据配置。对新机器人检查帧间隔、动作归一化与解码映射。

## 局限

任务中心潜动作可共享表征，实际控制仍依赖目标机器人对应的动作解码和适配。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/opendrivelab-univla.md)

- [`sources/papers/rcl_awesome_wam_2505_06111_univla-learning-to-act-anywhere-with-tas.md`](../../sources/papers/rcl_awesome_wam_2505_06111_univla-learning-to-act-anywhere-with-tas.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2505.06111>
- [arXiv PDF](https://arxiv.org/pdf/2505.06111)：已通读方法部分（实验与附录以略读为准）：§I 引言（三阶段概述）；§III 方法（III-A latent action 学习、III-B 通用策略预训练、III-C 部署后训练，含 Fig.2、Fig.3）；实验与附录（略读）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2505.06111)
