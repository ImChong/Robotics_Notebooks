---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2027-01-02
arxiv: "2605.07308"
venue: "arXiv 2026"
summary: "Adaptive tactile injection strategy for enhanced feedback reaction in VLA models; dynamically determines timing and locations for tactile injection."
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
sources:
  - ../../sources/papers/sun_awesome_touch_2605_07308_at-vla-adaptive-tactile-injection-for-en.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
original: ../../sources/papers/sun_awesome_touch_2605_07308_at-vla-adaptive-tactile-injection-for-en.md
authors:
  - "Xiaoqi Li"
  - "Muhe Cai"
  - "Jiadong Xu"
  - "Juan Zhu"
  - "Hongwei Fan"
  - "Yan Shen"
  - "Guangrui Ren"
  - "Hao Dong"
---

# AT-VLA

**AT-VLA: Adaptive Tactile Injection for Enhanced Feedback Reaction in Vision-Language-Action Models** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 001/065** 篇，分组 **21 Unified Vision-Tactile-Language-Action Frameworks**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2605.07308v2 作者元数据](https://arxiv.org/abs/2605.07308v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Adaptive tactile injection strategy for enhanced feedback reaction in VLA models; dynamically determines timing and locations for tactile injection.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- Adaptive tactile injection strategy for enhanced feedback reaction in VLA models; dynamically determines timing and locations for tactile injection.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    I["头部/双腕相机图像 I + 语言指令 L"] --> VLM["慢流：Vision-Language Model (GO-1, InternVL-2B)<br/>低频提取视觉-语言特征"]
    VLM --> KV["图像/文本 token 作为 cross attention 的 key 与 value"]
    T["触觉反馈 T (3D 法向 + 3D 切向力)"] --> TE["Tactile Encoder (轻量 MLP)"]
    TE --> G["Tactile Gate (MLP)：接触分数 > 0.5 ?"]
    G -->|"否：非接触"| QS["query = 状态 token zS<br/>与原 VLA 结构一致"]
    G -->|"是：接触"| QT["query 换成触觉 token zT<br/>快流高频推理，快:慢 = 3:1"]
    S["本体状态 S"] --> QS
    KV --> AE["Action Expert (DiT)：Adaptive Cross Attention"]
    QS --> AE
    QT --> AE
    AE --> A["动作 chunk A：双臂 14-DoF 末端位姿"]
```

图依据：论文 §3.1 / Fig. 2（整体框架）、§3.2（Tactile Gating 与 Adaptive Cross Attention）、§3.3（Tactile Reaction Dual-Stream，3:1 频率比）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 001/065 |
| 分组 | 21 Unified Vision-Tactile-Language-Action Frameworks |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2605.07308> |

## 核心机制（归纳）

### 策展导读要点

Adaptive tactile injection strategy for enhanced feedback reaction in VLA models; dynamically determines timing and locations for tactile injection.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2605.07308) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 的 **21 Unified Vision-Tactile-Language-Action Frameworks** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「AT-VLA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **21 Unified Vision-Tactile-Language-Action Frameworks**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 依据 [arXiv:2605.07308](https://arxiv.org/abs/2605.07308) 核对的方法与实验设置进行设计对比；复现前需重点核实输入观测分辨率、控制频率、训练数据配比与真机硬件接口约束。

## 源码运行时序图

**不适用**（经核对 arXiv:2605.07308 PDF 全文与相关归档，截至目前论文未发布可运行的官方开源代码/训练推理脚本或仓库仅含占位 README；工程复现需依据论文方法节自建或等待官方发布）。

## 关联页面

- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_touch_2605_07308_at-vla-adaptive-tactile-injection-for-en.md`](../../sources/papers/sun_awesome_touch_2605_07308_at-vla-adaptive-tactile-injection-for-en.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2605.07308>
- [arXiv PDF](https://arxiv.org/pdf/2605.07308)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2 相关工作、§3 方法（3.1–3.3）、§4.1 实验设置

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2605.07308)
