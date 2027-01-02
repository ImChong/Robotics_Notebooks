---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2606.30367"
code: "https://github.com/linglingxiansen/FutureNav"
summary: "We introduce FutureNav, a VLM-based unified world-action modeling framework for vision-and-language navigation. Extensive experiments show that, with only a 4B-scale backbone, FutureNav achieves state-of-the-art performa"
original: ../../sources/papers/rcl_awesome_wam_2606_30367_futurenav-unified-world-action-modeling.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2606_30367_futurenav-unified-world-action-modeling.md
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
  - "Lingfeng Zhang"
  - "Zeying Gong"
  - "Xiaoshuai Hao"
  - "Haoxiang Fu"
  - "Qiang Zhang"
  - "Mingliang Zhou"
  - "Hangjun Ye"
  - "Xiaojun Liang"
  - "Junwei Liang"
  - "Wenbo Ding"
---

# FutureNav

**FutureNav: Unified World-Action Modeling for Vision-and-Language Navigation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 360/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.30367v1 作者元数据](https://arxiv.org/abs/2606.30367v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

We introduce FutureNav, a VLM-based unified world-action modeling framework for vision-and-language navigation. Extensive experiments show that, with only a 4B-scale backbone, FutureNav achieves state-of-the-art performance on multiple VLN benchmarks and substantially outperforms prior VLN methods, paving the way to...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We introduce FutureNav, a VLM-based unified world-action modeling framework for vision-and-language navigation. Extensive experiments show that, with only a 4B-scale backbone, FutureNav achieves state-of-the-art performance on multiple VLN benchmarks and substantially outperforms prior VLN methods, paving the way to...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["指令 x + 第一视角 RGB 观测历史"] --> B["VLM 视觉编码器（冻结）<br/>视觉 token E_q"]
    A --> C["冻结空间编码器 VGGT<br/>空间特征 G → Merger 映射到语言模型隐藏空间 E_g"]
    B --> D["残差融合 E_v = E_q + α E_g"]
    C --> D
    D --> E["VLM 语言模型（Qwen3-VL）<br/>输入：融合视觉 token + 指令与动作提示文本 token"]
    E --> F["动作策略：自回归解码文本动作<br/>STOP / MOVE_FORWARD / TURN_LEFT / TURN_RIGHT<br/>L_policy"]
    E --> G["前向动力学头 MLP<br/>当前观测状态 + 动作状态 → 预测下一空间特征<br/>L_forward（仅训练）"]
    E --> H["逆动力学头<br/>前后观测状态与差分 → 分类动作<br/>L_inverse（仅训练）"]
    E --> I["未来生成头<br/>不使用动作 token，预测下一空间特征<br/>L_gen（仅训练）"]
    F --> J["总损失 L = L_policy + λf L_forward + λi L_inverse + λg L_gen"]
    G --> J
    H --> J
    I --> J
    F --> K["推理：仅使用动作策略分支直接解码动作"]
```

图依据：论文 §3.1–§3.4 / Fig.2–3（式 1–11）

## 核心机制（归纳）

### 策展导读要点

We introduce FutureNav, a VLM-based unified world-action modeling framework for vision-and-language navigation. Extensive experiments show that, with only a 4B-scale backbone, FutureNav achieves state-of-the-art performance on multiple VLN benchmarks and substantially outperforms prior VLN methods, paving the way to...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `linglingxiansen/FutureNav` 提供基准运行与评测脚本 `eval/run.py`、`eval/agent.py` 与 `eval/eval_r2r.sh`（检出入口符号 `FutureNav_R2R_Agent, main`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as eval/run.py
    participant HARN as eval/agent.py
    participant AGT as eval/eval_r2r.sh
    participant MET as numpy
    RUN->>HARN: Load benchmark manifest and task suite via main
    HARN->>AGT: Dispatch task observation and query FutureNav_R2R_Agent
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 360/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2606.30367> |
| 代码/项目 | <https://github.com/linglingxiansen/FutureNav> |
| 子类 / 象限 | 导航 · 潜空间预测与JEPA · 四象限外 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.30367) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「FutureNav」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2606_30367_futurenav-unified-world-action-modeling.md`](../../sources/papers/rcl_awesome_wam_2606_30367_futurenav-unified-world-action-modeling.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2606.30367>
- [arXiv PDF](https://arxiv.org/pdf/2606.30367)：已通读方法部分（实验与附录以略读为准）：摘要、§3 方法（3.1–3.4）及 §4.1 实现细节；其余章节未细读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2606.30367)
