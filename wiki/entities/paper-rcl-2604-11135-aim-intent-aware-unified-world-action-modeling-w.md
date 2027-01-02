---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2604.11135"
venue: "2026"
summary: "AIM jointly generates future RGB observations, spatial contact maps and continuous robot actions. A masked mixture-of-transformers architecture makes the predicted maps the action head's only route to future information."
original: ../../sources/papers/rcl_awesome_wam_2604_11135_aim-intent-aware-unified-world-action-mo.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2604_11135_aim-intent-aware-unified-world-action-mo.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
authors:
  - "Liaoyuan Fan"
  - "Zetian Xu"
  - "Chen Cao"
  - "Wenyao Zhang"
  - "Mingqi Yuan"
  - "Jiayu Chen"
institutions: [hku, sjtu]
---

# AIM

**AIM: Intent-Aware Unified world action Modeling with Spatial Value Maps** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 277/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2604.11135v1 作者元数据](https://arxiv.org/abs/2604.11135v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2604.11135v1 同版本原文署名区](https://arxiv.org/html/2604.11135v1)，核对论文标题；明确匹配的已注册机构：University of Hong Kong、Shanghai Jiao Tong University。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

AIM jointly generates future RGB observations, spatial contact maps and continuous robot actions. A masked mixture-of-transformers architecture makes the predicted maps the action head's only route to future information. Supervised learning uses simulator-derived contact labels; post-training freezes world/value pre...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- AIM jointly generates future RGB observations, spatial contact maps and continuous robot actions. A masked mixture-of-transformers architecture makes the predicted maps the action head's only route to future information. Supervised learning uses simulator-derived contact labels; post-training freezes world/value pre...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    OBS["三路相机观测（头部 + 左右腕）打包为单张 T-pose 画布"] --> VAE["Wan2.2 VAE 编码：观测 token z^o"]
    ACTH["历史动作 a"] --> EA["轻量 MLP 编码：动作 token z^a"]
    TXT["语言指令 c"] --> T5["T5 编码：语言 token"]
    VAE --> PREFIX["自回归前缀：当前与近期观测 + 近期动作 + 指令"]
    EA --> PREFIX
    T5 --> PREFIX
    subgraph MOT["Mixture-of-Transformers（共享掩码自注意力，Intent-Causal 掩码）"]
        VID["视频生成模型（Wan2.2-TI2V-5B 初始化）：去噪未来 RGB token；T5 仅经交叉注意力注入"]
        VAL["价值流：去噪未来 ASVM（空间价值图）token，初始为全黑图"]
        ACT["动作头：去噪未来动作 token（逆动力学）"]
        VID -->|"未来视频 token"| VAL
        VAL -->|"仅经价值表征传递未来信息，动作头看不到未来 RGB"| ACT
    end
    PREFIX --> VID
    PREFIX --> VAL
    PREFIX --> ACT
    ACT --> DEC["解码器：未来 RGB 帧 + 空间价值图 + 双臂连续动作"]
    subgraph RL["Stage II：Self-Distillation RL 后训练（GRPO）"]
        RW["奖励 = 稠密奖励（动作落点投影到预测价值图上）+ 稀疏任务成功奖励"]
        UP["仅更新动作头；视频生成器与价值头冻结"]
        RW --> UP
    end
    DEC -.-> RW
    UP -.-> ACT
```

图依据：论文 §4.1 模型架构、§4.2 Intent-Causal Self-Attention 与 §4.3 Self-Distillation RL 后训练

## 核心机制（归纳）

### 策展导读要点

AIM jointly generates future RGB observations, spatial contact maps and continuous robot actions. A masked mixture-of-transformers architecture makes the predicted maps the action head's only route to future information. Supervised learning uses simulator-derived contact labels; post-training freezes world/value pre...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 277/564 |
| 分组 | WAMs |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2604.11135> |
| 子类 / 象限 | 联合视频动作建模 · 策略后训练与WM-RL |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2604.11135) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「AIM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2604_11135_aim-intent-aware-unified-world-action-mo.md`](../../sources/papers/rcl_awesome_wam_2604_11135_aim-intent-aware-unified-world-action-mo.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2604.11135>
- [arXiv PDF](https://arxiv.org/pdf/2604.11135)：已通读方法部分（实验与附录以略读为准）：§4 Method（4.1 模型架构、4.2 Intent-Causal 自注意力、4.3 自蒸馏 RL 后训练）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2604.11135)
