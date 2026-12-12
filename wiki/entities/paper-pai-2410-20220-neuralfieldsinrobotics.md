---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper]
status: complete
updated: 2026-12-12
arxiv: "2410.20220"
summary: "从 Occupancy Networks、SDF、NeRF 和 Gaussian Splatting 四类表示出发，讨论机器人怎样从感知重建走到可查询的空间模型。"
related:
  - ../tasks/manipulation.md
  - ../tasks/vision-language-navigation.md
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/pai-audit-2410-20220.md
sources:
  - ../../sources/papers/pai-audit-2410-20220.md
  - ../../sources/papers/pai_awesome_2410_20220_neural-fields-in-robotics.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
---

# 机器人中的神经场综述 | Neural Fields in Robotics: A Survey

## 一句话定义

从 Occupancy Networks、SDF、NeRF 和 Gaussian Splatting 四类表示出发，讨论机器人怎样从感知重建走到可查询的空间模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDF | Signed Distance Field | 到表面有符号距离 |
| NeRF | Neural Radiance Field | 辐射和密度的隐式表示 |
| 3DGS | 3D Gaussian Splatting | 显式空间高斯基元 |

## 为什么重要

NeRF 的视角合成目标不同于 SDF 的距离查询；3DGS 可显式编辑基元，但不自动给出接触物理或 watertight 网格。

## 核心机制（归纳）

§II 对比占用、到表面的有符号距离、隐式辐射/密度及显式高斯基元；§III 按位姿估计、操作、导航、物理与驾驶分组，既有渲染像素也有表面和控制查询。

## 流程总览

```mermaid
flowchart LR
  A["确定机器人所需查询"]
  B["选择神经空间表示"]
  C["用传感器优化地图"]
  D["测量实际任务与查询误差"]
  A --> B --> C --> D
```

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Muhammad Zubair Irshad、Mauro Comi、Yen-Chen Lin 等 |
| arXiv | 2410.20220 |
| 原文 | [核对版本](https://arxiv.org/pdf/2410.20220v1) |
| 策展入口 | [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) |

## 评测与指标

综述覆盖 200 多篇论文，但无统一重跑。Table I 总结操作方法；不同任务对应位姿误差、场景渲染质量或物体操作结果，指标不可相互替代。

## 与其他工作对比

NeRF 的视角合成目标不同于 SDF 的距离查询；3DGS 可显式编辑基元，但不自动给出接触物理或 watertight 网格。

## 工程实践

先确定需要查表面距、可见度还是语义，再向同一控制任务测试位姿误差、地图更新时间和接触误差；保留相机位姿、尺度和遮挡条件。

## 结论

从 Occupancy Networks、SDF、NeRF 和 Gaussian Splatting 四类表示出发，讨论机器人怎样从感知重建走到可查询的空间模型。

- 复现时落实输入与协议：先确定需要查表面距、可见度还是语义，再向同一控制任务测试位姿误差、地图更新时间和接触误差；保留相机位姿、尺度和遮挡条件。
- 对外引用分清证据口径：综述覆盖 200 多篇论文，但无统一重跑。Table I 总结操作方法；不同任务对应位姿误差、场景渲染质量或物体操作结果，指标不可相互替代。
- 不外推超出原文的结论：重建对位姿和覆盖敏感；动态、反光物体、在线更新成本及跨任务泛化，以及高保真图像与下游控制之间的关联仍未统一解决。

## 局限与风险

重建对位姿和覆盖敏感；动态、反光物体、在线更新成本及跨任务泛化，以及高保真图像与下游控制之间的关联仍未统一解决。

## 关联页面

- [方法入口](../tasks/manipulation.md)
- [任务或方法入口](../tasks/vision-language-navigation.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)

## 参考来源

- [原文核对归档](../../sources/papers/pai-audit-2410-20220.md)
- [原策展索引归档](../../sources/papers/pai_awesome_2410_20220_neural-fields-in-robotics.md)，仅保留索引来源。

## 推荐继续阅读

- [核对版本全文](https://arxiv.org/pdf/2410.20220v1)
