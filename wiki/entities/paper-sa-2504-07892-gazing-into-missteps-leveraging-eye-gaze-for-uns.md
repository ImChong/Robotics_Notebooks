---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2406.08379"
venue: "CVPR 2025"
summary: "First unsupervised mistake detection method leveraging eye-gaze signals for skilled procedural activities"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2504_07892_gazing-into-missteps-leveraging-eye-gaze.md
sources:
  - ../../sources/papers/sun_awesome_ego_2504_07892_gazing-into-missteps-leveraging-eye-gaze.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# Gazing Into Missteps

**Gazing Into Missteps: Leveraging Eye-Gaze for Unsupervised Mistake Detection in Egocentric Videos of Skilled Human Activities** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 120/249** 篇，分组 **291 Procedural Error Detection**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

First unsupervised mistake detection method leveraging eye-gaze signals for skilled procedural activities

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- First unsupervised mistake detection method leveraging eye-gaze signals for skilled procedural activities
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["第一人称视频 V 与 2D 注视轨迹 T（眼动仪）<br/>时刻 t 取最近 F 帧"] --> HM["前半段注视轨迹 → 高斯热图堆栈 Q<br/>（只取前 F/2 帧）"]
    IN --> TOK["视频帧 → 卷积 token embedding → 视觉 token"]
    HM --> F1["路径1 通道融合<br/>热图作为额外输入通道加到前 F/2 帧"]
    HM --> F2["路径2 相关融合<br/>热图 → 单个注视 token"]
    F1 --> ENC["Transformer 编码器"]
    TOK --> ENC
    F2 --> ENC
    ENC --> COR["注视-视觉相关模块<br/>仅在注视 token 与视觉 token 间做注意力"]
    COR --> DEC["Transformer 解码器"]
    DEC --> QH["预测注视热图 Q̂（KL 散度监督，真值为后半段轨迹）"]
    QH --> PK["峰值检测 → 预测轨迹 T̂（后半段）"]
    PK --> SC["评分函数：与真实后半段轨迹比较<br/>欧氏距离 / DTW / 热图似然 / 熵（熵无需真值注视）"]
    QH --> SC
    SC --> TH["错误分数 s_t > 阈值 θ 判为错误"]
```

图依据：论文 §3.1–3.2 / Fig.1–2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 120/249 |
| 分组 | 291 Procedural Error Detection |
| 出处 | CVPR 2025 |
| 论文 | <https://arxiv.org/abs/2406.08379> |

## 核心机制（归纳）

### 策展导读要点

First unsupervised mistake detection method leveraging eye-gaze signals for skilled procedural activities

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2406.08379) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **291 Procedural Error Detection** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Gazing Into Missteps」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **291 Procedural Error Detection**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2406.08379 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2504_07892_gazing-into-missteps-leveraging-eye-gaze.md`](../../sources/papers/sun_awesome_ego_2504_07892_gazing-into-missteps-leveraging-eye-gaze.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2406.08379>
- [arXiv PDF](https://arxiv.org/pdf/2406.08379)：已通读方法部分（实验与附录以略读为准）：§3.1–3.2（含 Fig.2、四种评分函数）
- 编号核对（2026-11-02）：上游清单登记的 2504.07892 经 arXiv 官方记录核对为《Orbit design for mitigating interstellar scattering effects in Earth-space VLBI observations of Sgr A*》，与本页论文不符；已更正为 2406.08379《Gazing Into Missteps: Leveraging Eye-Gaze for Unsupervised Mistake Detection in Egocentric Videos of Skilled Human Activities》。

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2406.08379)
