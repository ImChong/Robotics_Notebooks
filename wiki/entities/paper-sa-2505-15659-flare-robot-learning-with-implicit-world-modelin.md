---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2505.15659"
venue: "arXiv 2025"
summary: "Robot learning with implicit world modeling."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2505_15659_flare-robot-learning-with-implicit-world.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sa-2505-15659-flare-robot-learning-with-implicit-world-modelin_arxiv_2505_15659.md
  - ../../sources/sites/sa-2505-15659-flare-robot-learning-with-implicit-world-modelin-project.md
original:
  - ../../sources/papers/sa-2505-15659-flare-robot-learning-with-implicit-world-modelin_arxiv_2505_15659.md
authors:
  - "Ruijie Zheng"
  - "Jing Wang"
  - "Scott Reed"
  - "Johan Bjorck"
  - "Yu Fang"
  - "Fengyuan Hu"
  - "Joel Jang"
  - "Kaushil Kundalia"
  - "Zongyu Lin"
  - "Loic Magne"
  - "Avnish Narayan"
  - "You Liang Tan"
  - "Guanzhi Wang"
  - "Qi Wang"
  - "Jiannan Xiang"
  - "Yinzhen Xu"
  - "Seonghyeon Ye"
  - "Jan Kautz"
  - "Furong Huang"
  - "Yuke Zhu"
  - "Linxi Fan"
institutions: [nvidia, umd, ntu]
---

# FLARE

**FLARE: Robot Learning with Implicit World Modeling** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 293/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2505.15659v1 作者元数据](https://arxiv.org/abs/2505.15659v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2505.15659v1) 中明确匹配的已注册机构：NVIDIA、University of Maryland、Nanyang Technological University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Robot learning with implicit world modeling.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Robot learning with implicit world modeling.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  IN["输入序列：本体状态 q_t（状态编码器）+ 加噪动作块（动作编码器）+ M 个可学习未来 token"] --> DIT["DiT 策略（action flow-matching 损失 L_fm）"]
  DIT --> AX["动作块预测"]
  DIT -->|"取第 L 层对应未来 token 的激活，经 MLP"| AL["与未来观测嵌入 φ_(t+H) 做余弦对齐 L_align"]
  EMB["动作感知未来嵌入模型：SigLIP-2 视觉+文本编码 → 4 层自注意力融合 → Q-former 压缩为 M=32 个 token（EMA 更新）"] --> AL
  AL --> LOSS["总损失 L = L_fm + λ·L_align（λ=0.2）"]
  AX --> LOSS
```

图依据：论文 §3.1 / §3.2（Fig.2、Fig.3）；无动作标签的人类第一视角视频仅用 L_align，见 §4.3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 293/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2505.15659> |
| 项目页 | <https://research.nvidia.com/labs/gear/flare/> |

## 核心机制（归纳）

### 策展导读要点

Robot learning with implicit world modeling.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2505.15659) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「FLARE」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

24 项 RoboCasa 和 24 项 GR-1 仿真任务的成功率为 70.1% 与 55.0%，对应仅动作目标为 61.9% 与 44.0%。附录表 3 列出约 2,989.5 小时总训练数据，含 1,742.6 小时 GR-1 仿真。图 7 的五种新物体实验仍用每物体至少 1 条真机示范，抓取成功但放置失败计半分。

[2505.15659v1 PDF](https://arxiv.org/pdf/2505.15659v1) 的§§3–4，表 1、图 6，未来嵌入消融。FLARE 在动作流模型中对齐未来观测的潜表示，只增加少量预测 token。作者比较策略模型单独训练、视频联合和未来表示目标。详见[原文归档](../../sources/papers/sa-2505-15659-flare-robot-learning-with-implicit-world-modelin_arxiv_2505_15659.md)。

## 源码运行时序图

**待核对**。项目页列出 FLARE 代码链接。该仓当前无法以公开地址取回，未核实实际训练和推理入口。

> 核对依据（2026-12-08）：<https://research.nvidia.com/labs/gear/flare/>、<https://github.com/nvidia/flare>。

## 工程实践

产出按 RoboCasa、GR-1 仿真和实机分列。潜目标的改进需要用任务成功衡量，未来图像清晰度另行判断。

## 常见误区与局限

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [官方项目页与开放状态](../../sources/sites/sa-2505-15659-flare-robot-learning-with-implicit-world-modelin-project.md)
- [原文归档](../../sources/papers/sa-2505-15659-flare-robot-learning-with-implicit-world-modelin_arxiv_2505_15659.md)
- [`sources/papers/sun_awesome_wm_2505_15659_flare-robot-learning-with-implicit-world.md`](../../sources/papers/sun_awesome_wm_2505_15659_flare-robot-learning-with-implicit-world.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2505.15659>
- [arXiv PDF](https://arxiv.org/pdf/2505.15659)：已通读方法部分（实验与附录以略读为准）：§1 Introduction、§3 Method（3.1–3.2）、§4.2–4.3 实验设定

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2505.15659)
