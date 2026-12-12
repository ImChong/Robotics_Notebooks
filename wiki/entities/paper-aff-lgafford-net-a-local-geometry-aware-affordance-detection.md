---
type: entity
tags: [paper, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-12
project_id: aff-lgafford-net-a-local-geometry-aware-affordance-detection
doi: "10.1109/CVPRW63382.2024.00535"
venue: "CVPRW 2024"
summary: "局部几何描述与 EdgeConv 语义特征融合，为各类交互独立预测三维点的可供性。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/aff_source_lgafford_full.md
  - ../../sources/papers/affordance_awesome_lgafford-net-a-local-geometry-aware-affordance-detection.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/aff_source_lgafford_full.md
---

# LGAfford-Net: A Local Geometry Aware Affordance Detection Network for 3D Point Clouds / 面向点云的局部几何可供性检测

## 一句话定义

局部几何描述与 EdgeConv 语义特征融合，为各类交互独立预测三维点的可供性。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| Affordance | Action possibility | 对象或环境在给定条件下可支持的交互 |
| RGB-D | Red–Green–Blue and Depth | 同时包含彩色和深度的观测 |
| IoU | Intersection over Union | 预测区域和标注区域交并比 |

## 为什么重要

在同一物体上，抓持区、支撑区和按压区并不等价，单个点也不必只能承担一种用途。

## 核心机制（方法）

作者的 SGC 将局部几何描述与邻域图上的 EdgeConv 特征结合，再用按可供性类别分开的预测头输出逐点结果。联合二元交叉熵和 Dice 项，针对少数前景点容易被背景吞没的问题；不把互相重叠的类别强制归一为一次单选。

```mermaid
flowchart LR
  N0["三维点云"] --> N1
  N1["局部几何与边特征"] --> N2
  N2["逐类预测"] --> N3
  N3["候选区域"]
```

## 实验与评测

表 2 在 3DAffordanceNet 数据上报告平均 mIoU 为 21.7，对照为 17.8；平均 mAP 为 47.8 对 46.4。Grasp 类 mIoU 为 18.3 对 13.9，但该类的 AP 为 38.8 对 43.9，指标并不一致。

## 与其他工作对比

对比的是同一数据下的 3DAffordanceNet，不是语言提示驱动的开放词汇方案。辅助物体分类不用于证明抓取能力。

## 工程实践

上游先保证点云坐标和尺度一致；将各预测头视为候选区域过滤器，并另行验证接近方向和夹爪可达性。

### 源码运行时序图

本次未核实该论文有可审计的官方训练或部署源码。

## 局限与适用边界

表中是离线点云预测；稀疏、低重叠或有遮挡的真机输入仍需评估。

## 结论

局部几何描述与 EdgeConv 语义特征融合，为各类交互独立预测三维点的可供性。实际应用要独立检查论文的中间预测和最终动作，不能将二者当作同一验收指标。

## 关联页面

- [机器人操作任务](../tasks/manipulation.md)：补上区域感知到接触、规划和执行之间的环节。
- [视觉语言动作模型](../methods/vla.md)：区分语义或部件预测，与能在时序闭环中执行的策略。
- [可供性学习综述](paper-affordance-learning-embodied-ai-survey.md)。
- [可供性技术地图](../overview/affordance-awesome-technology-map.md)。

## 参考来源

- [论文全文](https://openaccess.thecvf.com/content/CVPR2024W/DLGC/papers/Tabib_LGAfford-Net_A_Local_Geometry_Aware_Affordance_Detection_Network_for_3D_CVPRW_2024_paper.pdf)；[原文与核对记录](../../sources/papers/aff_source_lgafford_full.md)。
- [原有策展索引](../../sources/papers/affordance_awesome_lgafford-net-a-local-geometry-aware-affordance-detection.md)（只用来保留分类和历史来源）。

## 推荐继续阅读

先从原文的实验协议复核上文对照，再用[可供性技术地图](../overview/affordance-awesome-technology-map.md)对照不同监督与输出模态。
