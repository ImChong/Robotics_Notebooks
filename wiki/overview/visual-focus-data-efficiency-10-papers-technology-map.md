---
type: overview
tags: [overview, survey, embodied-ai, visual-policy, technology-map]
status: complete
updated: 2026-12-10
related:
  - ../entities/paper-focuspool.md
  - ../entities/paper-cast-mbrl.md
  - ../entities/paper-memforest.md
  - ../entities/paper-motion-based-messaging.md
  - ../entities/paper-foci-policy.md
  - ../entities/paper-hibridge-dialogue.md
  - ../entities/paper-from-where-to-how.md
  - ../entities/paper-aurora-hand-reconstruction.md
  - ../entities/paper-remomask-2.md
  - ../entities/paper-3dway.md
  - ../methods/imitation-learning.md
  - ../methods/reinforcement-learning.md
  - ../methods/vla.md
sources:
  - ../../sources/blogs/wechat_embodied_station_visual_focus_10_papers_2026-09-09.md
original:
  - ../../sources/blogs/wechat_embodied_station_visual_focus_10_papers_2026-09-09.md
summary: "依据具身智能小站 2026-09-09 十篇盘点：视觉局部读出、MBRL 价值目标、智能体记忆、关系操作、4D 预测与 3D waypoint 的阅读坐标。"
---

# 视觉聚焦与数据效率：10 篇论文的阅读坐标

> **本页定位**：为 [具身智能小站 · 10 篇盘点](https://mp.weixin.qq.com/s/5sh8p1tClXU75U9MB5rDsQ)（2026-09-09）提供 **按问题组织的阅读坐标**；每篇均有独立 `paper-*` 详情节点。

## 一句话定义

**把视觉局部性、规划器经验、记忆压缩与空间/交互中间表示写进训练接口，比单纯堆数据或堆参数更省样本、更可解释。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VP | Visuomotor Policy | 视觉运动端到端策略 |
| MBRL | Model-Based RL | 模型式强化学习 |
| VLA | Vision-Language-Action | 语言条件操作策略 |
| NBV | Next Best View | 主动感知视角选择 |

## 为什么重要

在视觉模仿与强化学习中，端到端暴力堆参数往往样本效率低且难以诊断失效原因；本地图归纳 10 篇聚焦视觉局部特征、规划价值目标与长程压缩记忆的工作，帮助快速定位高性价比中间表示接口。

## 分组索引

| # | 论文 | 开源（入库日） | 详情 |
|---|------|----------------|------|
| 01 | FocusPool | 已开源 | [paper-focuspool](../entities/paper-focuspool.md) |
| 02 | CAST | 未开源 | [paper-cast-mbrl](../entities/paper-cast-mbrl.md) |
| 03 | MemForest | 已开源 | [paper-memforest](../entities/paper-memforest.md) |
| 04 | Motion-based messaging | 部分开源 | [paper-motion-based-messaging](../entities/paper-motion-based-messaging.md) |
| 05 | FOCI Policy | 未开源 | [paper-foci-policy](../entities/paper-foci-policy.md) |
| 06 | HiBRIDGE | 待核实 | [paper-hibridge-dialogue](../entities/paper-hibridge-dialogue.md) |
| 07 | Coherent4D / HIGFlow | 待核实 | [paper-from-where-to-how](../entities/paper-from-where-to-how.md) |
| 08 | AURORA | 未开源 | [paper-aurora-hand-reconstruction](../entities/paper-aurora-hand-reconstruction.md) |
| 09 | ReMoMask-2 | 已开源 | [paper-remomask-2](../entities/paper-remomask-2.md) |
| 10 | 3DWay | 已开源 | [paper-3dway](../entities/paper-3dway.md) |

## 核心原理：架构与路线图

```mermaid
flowchart LR
    Core["视觉聚焦与数据效率核心接口 (10 篇)"]
    Core --> V["视觉局部读出与 3D Waypoint: FocusPool, 3DWay"]
    Core --> M["MBRL 价值目标与规划经验: CAST"]
    Core --> Mem["智能体记忆与对话接口: MemForest, HiBRIDGE"]
    Core --> Rel["关系操作与交互中间表示: Motion-based messaging, FOCI Policy, AURORA"]
    Core --> Dyn["4D 预测与动作生成: Coherent4D / HIGFlow, ReMoMask-2"]
```

## 工程实践与局限

- **选读方式：** 按表中「开源结论」优先切入已开源条目（如 FocusPool、MemForest、ReMoMask-2、3DWay），其余仅作结构参照。
- **局限：** 本总览主要汇总导读定位与开源核查，各篇具体实验消融与硬件协议须以对应 `paper-*` 实体页和原文 PDF 为准。

## 关联页面

- [模仿学习](../methods/imitation-learning.md)
- [强化学习](../methods/reinforcement-learning.md)
- [VLA](../methods/vla.md)

## 参考来源

- [具身智能小站 10 篇盘点（2026-09-09）](../../sources/blogs/wechat_embodied_station_visual_focus_10_papers_2026-09-09.md)

## 推荐继续阅读

- [FocusPool](../entities/paper-focuspool.md) — 文内重点推荐之一
- [CAST](../entities/paper-cast-mbrl.md) — 文内重点推荐之二
- [MemForest](../entities/paper-memforest.md) — 长程智能体记忆
