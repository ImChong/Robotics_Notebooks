---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2508.06571"
venue: "arXiv 2025"
code: https://github.com/lidarcrafter/toolkit
summary: "Training a VLA policy via reward world model."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../methods/inverse-reinforcement-learning.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2508_06571_irl-vla-training-an-vision-language-acti.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2508_06571_irl-vla-training-an-vision-language-acti.md
authors:
  - "Anqing Jiang"
  - "Yu Gao"
  - "Yiru Wang"
  - "Zhigang Sun"
  - "Shuo Wang"
  - "Yuwen Heng"
  - "Hao Sun"
  - "Shichen Tang"
  - "Lijuan Zhu"
  - "Jinhao Chai"
  - "Jijun Wang"
  - "Zichong Gu"
  - "Hao Jiang"
  - "Li Sun"
---

# IRL-VLA

**IRL-VLA: Training an Vision-Language-Action Policy via Reward World Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 444/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2508.06571v3 作者元数据](https://arxiv.org/abs/2508.06571v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Training a VLA policy via reward world model.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IRL | Inverse Reinforcement Learning | 从演示推断奖励；本条目名称借用该缩写 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Training a VLA policy via reward world model.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["多视角相机图像 + 自车状态"] --> B["阶段一 模仿学习：VLM 语义推理（Senna-VLM）+ BEV 3D 推理（检测 token / 地图 token）"]
    B --> C["统一扩散规划器：锚点轨迹加噪后条件去噪，MLP 回归头输出多模态轨迹"]
    C --> D["预训练 VLA 策略"]
    D --> E["阶段二 逆环境学习：记录扩散过程轨迹，在 NAVSIM 中得到 EPDMS 各子分数"]
    E --> F["训练 Reward World Model：轨迹特征 → MLP 预测各子指标，加权求和为 EPDMS 奖励"]
    D --> G["阶段三 闭环强化学习：VLA 策略采样轨迹"]
    F --> H["RWM 给出奖励（无需传感器渲染与物理仿真）"]
    G --> H
    H --> I["PPO 更新策略（GAE 优势估计）"]
    I --> G
    I --> J["优化后的 VLA 驾驶策略"]
```

图依据：论文 §3.2 模仿策略学习、§3.3 逆环境学习、§3.4 基于 RWM 的强化学习 / Fig.2、Algorithm 1。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 444/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2508.06571> |
| 代码/项目 | <https://github.com/lidarcrafter/toolkit> |

## 核心机制（归纳）

### 策展导读要点

Training a VLA policy via reward world model.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2508.06571) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「IRL-VLA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **奖励世界模型（RWM）与闭环 PPO 微调**：依据 `arXiv:2508.06571`，IRL-VLA 先构建逆向强化学习驱动的奖励世界模型对多候选自车轨迹打分，再以闭环 PPO 微调 VLA 驾驶策略；经核查清单元数据所附 `https://github.com/lidarcrafter/toolkit` 实为另一篇论文 `LiDARCrafter`（`arXiv:2508.03692`）工具包，IRL-VLA 本身暂未挂载对应官方代码仓。

## 源码运行时序图

> 不适用：经核查，清单元数据所列 `https://github.com/lidarcrafter/toolkit`（`f42985a`）实为 `LiDARCrafter: Dynamic 4D World Modeling from LiDAR Sequences`（`arXiv:2508.03692`）代码仓，并非 `IRL-VLA`（`arXiv:2508.06571`）官方实现，故无对应可运行官方源码入口可供绘制时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)
- 奖励学习主线：[Inverse Reinforcement Learning](../methods/inverse-reinforcement-learning.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2508_06571_irl-vla-training-an-vision-language-acti.md`](../../sources/papers/sun_awesome_wm_2508_06571_irl-vla-training-an-vision-language-acti.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2508.06571>
- [arXiv PDF](https://arxiv.org/pdf/2508.06571)：已通读方法部分（实验与附录以略读为准）：§3 Method（3.1–3.4）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2508.06571)
