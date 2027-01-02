---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
original:
  - ../../sources/papers/rcl_awesome_wam_1910_11215_robonet-large-scale-multi-robot-learning.md
arxiv: "1910.11215"
venue: "CoRL 2019"
summary: "RoboNet pools robot experience to make visual control transferable. Pretraining improves adaptation with a few hundred target-robot trajectories, but relevant subsets can outperform the broader pool. Its central contribu"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_1910_11215_robonet-large-scale-multi-robot-learning.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
authors:
  - "Sudeep Dasari"
  - "Frederik Ebert"
  - "Stephen Tian"
  - "Suraj Nair"
  - "Bernadette Bucher"
  - "Karl Schmeckpeper"
  - "Siddharth Singh"
  - "Sergey Levine"
  - "Chelsea Finn"
---

# RoboNet

**RoboNet: Large-Scale Multi-Robot Learning** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 118/564** 篇，分组 **Datasets**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:1910.11215v2 作者元数据](https://arxiv.org/abs/1910.11215v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

RoboNet pools robot experience to make visual control transferable. Pretraining improves adaptation with a few hundred target-robot trajectories, but relevant subsets can outperform the broader pool. Its central contribution is a shared dataset evaluated through two distinct control algorithms.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VF | Visual Foresight | 基于视频预测前向模型的无标定视觉规划方法 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RoboNet pools robot experience to make visual control transferable. Pretraining improves adaptation with a few hundred target-robot trajectories, but relevant subsets can outperform the broader pool. Its central contribution is a shared dataset evaluated through two distinct control algorithms.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["多机构多机器人采集<br/>随机动作分布，末端执行器 delta 动作空间"] --> B["RoboNet 数据集<br/>用户可按机器人/夹爪/视角等属性过滤；可上传并经质检"]
    B --> C["训练动作条件视频预测模型<br/>Visual Foresight：It, at:t+h-1 → 未来图像与像素运动"]
    B --> I["训练一步逆模型 T=1<br/>输入上下文帧/动作、当前图、目标图 → 动作 at"]
    C --> D["指定 designated pixels 及其目标位置"]
    D --> E["优化动作序列使像素运动达成目标<br/>image-based MPC"]
    E --> F["执行第一个动作，观察新图像，重新规划"]
    F --> E
    C -.->|"新机器人：300–400 条随机轨迹"| G["在 RoboNet 预训练（留出目标机器人数据）<br/>再微调"]
    I --> H["闭环视觉控制：每步重新预测动作"]
```

图依据：论文 §3、§4、§5.3 与 §5.5（Visual Foresight 与逆模型）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 118/564 |
| 分组 | Datasets |
| 出处 | CoRL 2019 |
| 论文 | <https://arxiv.org/abs/1910.11215> |
| 子类 / 象限 | 跨机器人与多任务数据 · 机器人交互数据 · 不适用 |

## 核心机制（归纳）

### 策展导读要点

RoboNet pools robot experience to make visual control transferable. Pretraining improves adaptation with a few hundred target-robot trajectories, but relevant subsets can outperform the broader pool. Its central contribution is a shared dataset evaluated through two distinct control algorithms.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/1910.11215) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Datasets** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「RoboNet」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Datasets**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区或局限
1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- **跨平台预训练子集选择：** 论文实证表明盲目混入所有异构机械臂未必最优；在目标硬件上微调时，优先过滤与目标夹爪几何、相机视角相近的高相关性子集往往超过全量池混合效果。

## 源码运行时序图

不适用：本页为 RCL Awesome World-Action Models 清单数据集索引节点（RoboNet 多机数据集）；对应数据读取请参照原文 `arXiv:1910.11215` 与官方项目入口。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_1910_11215_robonet-large-scale-multi-robot-learning.md`](../../sources/papers/rcl_awesome_wam_1910_11215_robonet-large-scale-multi-robot-learning.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/1910.11215>
- [arXiv PDF](https://arxiv.org/pdf/1910.11215)：已通读方法部分（实验与附录以略读为准）：§3 数据驱动操作（Visual Foresight / 逆模型）、§4 RoboNet 数据集、§5.1、§5.3、§5.5

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/1910.11215)
