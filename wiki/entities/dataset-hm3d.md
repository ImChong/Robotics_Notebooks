---
type: entity
tags:
  - dataset
  - 3d-scene
  - navigation
  - habitat
status: complete
updated: 2026-11-18
summary: "1,000 个建筑级三维重建场景，可导航面积 11.25 万平方米，是 Habitat 导航训练的主流场景库。"
related:
  - ../overview/embodied-dataset-panorama-2026-10.md
  - ../entities/habitat-sim.md
  - ../tasks/vision-language-navigation.md
  - ../entities/matterport3d-simulator.md
sources:
  - ../../sources/datasets/dataset-hm3d.md
  - ../../sources/datasets/wechat-embodied-dataset-panorama-2026-10-19.md
original: ../../sources/datasets/dataset-hm3d.md
---

# HM3D（Habitat-Matterport 3D）

## 一句话定义

**HM3D**：由真实建筑扫描重建、可直接在 Habitat 模拟器中使用的大规模三维室内场景集合。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| HM3D | Habitat-Matterport 3D | 数据集名称 |
| Habitat | Habitat 仿真平台 | Meta 的具身仿真平台 |
| RGB-D | RGB + Depth | 彩色与深度图像 |

## 数据集速查

| 维度 | 速查 |
|------|------|
| 机构 | Meta AI、Matterport 等 |
| 时间 | 2021-09（NeurIPS 2021） |
| 许可证 | 文章未注明，以官方页为准 |
| 重定向就绪度 | 未评估：需按目标机器人形态核对动作与观测空间 |
| 规模 | 1,000 个建筑级场景；可导航面积 11.25 万平方米 |
| 对比 | 面积为 Matterport3D、Gibson 的 1.4 至 3.7 倍（文章） |
| 后续 | HM3D-Semantics 语义版 |

## 为什么重要

- 场景数量与可导航面积显著大于 Matterport3D 与 Gibson，是导航智能体训练的常用基础资产。

## 核心原理

对真实建筑做三维重建，渲染逼真度高于同类扫描数据（文章称 20%–85%）。

### 数据流水线与使用流程

```mermaid
flowchart LR
    SCAN["真实建筑扫描"] --> RECON["三维室内场景重建（1,000 个场景 / 11.25 万平方米可导航面积）"]
    RECON --> SEM["扩展 HM3D-Semantics 语义版"]
    RECON --> SIM["接入 Habitat 模拟器渲染"]
    SEM --> SIM
    SIM --> NAV["具身导航智能体训练"]
```

## 源码运行时序图

**不适用**：本节点记录数据集本体规格、采集传感器配置、标注格式与使用许可，未伴随需独立编排的官方可运行策略/仿真源码实现（若含第三方引用工具链亦不冒充数据集本体源码）。

## 工程实践

| 项 | 说明 |
|----|------|
| 获取 | aihabitat.org 数据页（文章给出链接） |
| 仿真 | habitat-sim 仓库 |

## 局限与风险

- 渲染逼真度的量化数字来自论文自述，未经独立核对。
- 本页事实主要转述自 2026-10-19 公众号综述，尚未逐条对照官方页；使用前以官方说明为准。

## 关联页面

- [零样本目标导航（Zero-Shot Object Navigation）](../tasks/zero-shot-object-navigation.md) — HM3D 与语义扩展需分版本使用，目标类别、可导航面积和成功判据应一起固定。

- [具身数据集全景（85 项去重映射）](../overview/embodied-dataset-panorama-2026-10.md)
- [habitat-sim](../entities/habitat-sim.md)
- [vision-language-navigation](../tasks/vision-language-navigation.md)
- [matterport3d-simulator](../entities/matterport3d-simulator.md)

## 参考来源

- [dataset-hm3d](../../sources/datasets/dataset-hm3d.md)
- [2026-10-19 公众号综述：全球 85 个具身智能数据集全景](../../sources/datasets/wechat-embodied-dataset-panorama-2026-10-19.md)

## 推荐继续阅读

- [官方数据页](https://aihabitat.org/datasets/hm3d/)
