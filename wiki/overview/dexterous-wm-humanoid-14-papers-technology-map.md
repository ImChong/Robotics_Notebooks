---
type: overview
tags: [overview, survey, embodied-ai, dexterous-manipulation, world-model, humanoid, technology-map]
status: complete
updated: 2026-12-12
related:
  - ../entities/paper-show-harness.md
  - ../entities/paper-imle-vla.md
  - ../entities/paper-farm-failure-readout.md
  - ../entities/paper-evperiscope.md
  - ../entities/paper-unimpa.md
  - ../entities/paper-rapid-dexterous-pen-writing.md
  - ../methods/vla.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md
original:
  - ../../sources/notes/node-health-inbound-2026-12-12-r12.md
summary: "具身智能小站 2026-09-11 十四篇盘点：VLM 语义动作接口、单步 VLA、失败 readout、空地感知、记忆-预测-动作、灵巧示范与人形评测。"
---

# 灵巧手、世界模型与人形控制：14 篇论文阅读坐标

> **本页定位**：为 [公众号 14 篇盘点](https://mp.weixin.qq.com/s/yfJRh-sUy5PgqHWFExqECw) 提供横切面索引；**14 篇各有一页可点开**，本页不替代单篇深读。

## 一句话定义

**本期主线横跨「接口层 VLM/VLA 加速」「世界模型与记忆规划」「灵巧手数据与操作」「人形感知退化与物理接地评测」。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| VLM | Vision-Language Model | 视觉-语言模型 |
| WM | World Model | 世界模型 |
| UMI | Universal Manipulation Interface | 通用操作接口范式 |

## 节点索引（14/14）

- [Show-Harness](../entities/paper-show-harness.md) — arXiv:2609.10522（**已开源**）
- [IMLE-VLA](../entities/paper-imle-vla.md) — arXiv:2609.10915（**待发布**）
- [FARM](../entities/paper-farm-failure-readout.md) — arXiv:2609.11445（**已开源**）
- [EVPeriscope](../entities/paper-evperiscope.md) — arXiv:2609.11920（**已开源**）
- [UniMPA](../entities/paper-unimpa.md) — arXiv:2609.11875（**已开源**）
- [Rapid Dexterous Pen Writing](../entities/paper-rapid-dexterous-pen-writing.md) — arXiv:2609.11775（**已开源**）
- [SEED-UMI](../entities/paper-seed-umi.md) — arXiv:2609.11753（**已开源**）
- [MaP-WAM](../entities/paper-map-wam.md) — arXiv:2609.11561（**已开源**）
- [CAP](../entities/paper-cap-perception-blind-humanoid.md) — arXiv:2609.11553（**待发布**；2026-09-17 再核：GitHub 占位，训练/部署代码未发）
- [DLSRL](../entities/paper-dlsrl.md) — arXiv:2609.11270（**已开源**）
- [Differentiable Charts IK Planning](../entities/paper-differentiable-charts-constraint-manifolds.md) — arXiv:2609.10905（**已开源**）
- [ReactHuman](../entities/paper-reacthuman.md) — arXiv:2609.10895（**部分开源**）
- [Expressive Robotic Pianist](../entities/paper-expressive-robotic-pianist.md) — arXiv:2609.10844（**已开源**）
- [HuRo](../entities/paper-huro.md) — arXiv:2609.10706（**已开源**）

## 流程总览：架构与路线图

```mermaid
flowchart LR
    Root["14 篇横切面主线 (2026-09-11)"] --> L1["接口层 VLM/VLA 加速: Show-Harness / IMLE-VLA / FARM / Differentiable Charts IK"]
    Root --> L2["世界模型与记忆规划: MaP-WAM / UniMPA / DLSRL"]
    Root --> L3["灵巧手数据与操作: SEED-UMI / Rapid Dexterous Pen Writing / Expressive Robotic Pianist"]
    Root --> L4["人形感知退化与物理接地评测: CAP / ReactHuman / EVPeriscope / HuRo"]
```

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md)
- [Generative World Models](../methods/generative-world-models.md)
- [Manipulation](../tasks/manipulation.md)
- [Locomotion](../tasks/locomotion.md)
- [VLM 与操作 11 篇地图](./vlm-manipulation-11-papers-technology-map.md)

## 为什么重要

策略输出格式、推理耗时和能否恢复失败是三个常被混为一谈的指标。先定位出错的是接口、动作生成还是状态观测。

## 工程实践

复看一段长程操作时，保留 VLM 命令、解释器产生的局部目标和机器人状态，才能区分解释错误与动作跟踪错误；对比动作头时单独记推理延迟，不当作端到端响应。

## 局限

原文推荐顺序不是可复现实验目录。项目页演示、评测资源、公开训练代码和同版本权重需要到独立节点逐项查证。

## 参考来源

- [本轮原文核对](../../sources/notes/node-health-inbound-2026-12-12-r12.md)

- [wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md](../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md)

## 推荐继续阅读

- [模仿学习 (Imitation Learning)](../methods/imitation-learning.md)
- [强化学习 (Reinforcement Learning)](../methods/reinforcement-learning.md)
