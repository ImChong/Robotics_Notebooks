---
type: entity
project_id: touch-aoe
arxiv: "2612.37032"
project: https://ant-research.github.io/Touch-AoE/
code: https://github.com/ant-research/Touch-AoE
status: complete
updated: 2026-12-31
tags: [paper, tactile-sensing, contact-rich, manipulation]
summary: "以共享MANO网格输出手姿、表面交互向量、接触和相对响应；独立GT两轨24小时，2,000小时伪标注实验但首批仅100小时公开。"
original: ../../sources/papers/touch-aoe-arxiv-2612-37032.md
sources:
  - ../../sources/papers/touch-aoe-arxiv-2612-37032.md
  - ../../sources/repos/touch-aoe.md
related:
  - ./paper-touchorpose.md
  - ../methods/egoscale.md
  - ../methods/imitation-learning.md
---

# Touch-AoE：从第一视角联合预测手部几何与相对触觉

[原文 arXiv:2612.37032v1](https://arxiv.org/abs/2612.37032v1) · [项目页](https://ant-research.github.io/Touch-AoE/) · [官方源码](https://github.com/ant-research/Touch-AoE)

## 一句话定义

四帧因果RGB与可用相机内参预测最后帧双手在相机坐标的几何、接触与相对触觉，并以域内/域外和独立测量分开验证。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| EHI | Ego Hand Interface | 统一手部表征 |
| SIF | Surface Interaction Field | 最近表面向量 |
| MANO | Model with Articulated Hand and Shape | 手网格 |
| MAE | Mean Absolute Error | 平均绝对误差 |

## 为什么重要

移动手姿不等于接触载荷；图像不能唯一恢复真实力。将近距离几何和实际传感响应映射到共享网格可扩大人视频预训练数据，但不把图像预测等同于传感器测量。

## 核心原理与流程总览

```mermaid
flowchart LR
 A[四帧RGB与内参] --> B[V-JEPA 2.1时序特征]
 B --> C[MANO与SIF]
 B --> D[顶点接触与相对响应]
 C --> E[伪标签预训练]
 D --> E
 E --> F[机器人数据微调]
```

每手21关节及778顶点；21个表面锚点以三角形重心定义，SIF为最近物体点减手锚点。接触为源特定二值，响应由各传感器观测映射及归一化定义。14公共源约293等效小时（30Hz），254.1小时训练；OakInk2/OpenTouch整源留出。FeelFormer 采用V-JEPA 2.1 ViT-B/16，4×512×288 RGB，内参可缺失mask，几何与表面头独立输出。G/T交替优化、有效mask保留观测零值；Hand2Glove与Glove2Hand用MiniMax H3配对，25%编辑、约四分之一双视图，按16手区接触状态监督对比并对辅助特征stop gradient。

## 实验评测与对比

独立GT几何11.81h/239记录，触觉12.19h/406记录（非同一次抓握）；GT几何 MPJPE Full 94.16mm，WiLoR 54.07mm，SIF EPE Naive 31.73mm/Full 32.72mm；GT相对响应 vIoU Full 12.57%（表I）。表II编辑使gloved HumanTouch PA-MPJPE 20.93→17.50mm，bare cIoU 16.16→22.82%；Full 18.91mm/25.20%，非全指标最佳。机器人迁移SharpaDex 620 episodes/31任务、Xp-Teleop 106段、MedTac 168 episodes，各固定1000微调步，0.5/2/8/32小时预训练对照降低位置误差和 active-site MAE，部分触觉曲线8小时即达最低；不是闭环机器人成功率。

## 工程实践

实际发布 FeelFormer-Base，固定 3ee9cfa；CLI `touch-aoe-infer` 读取视频、内参、checkpoint与外部MANO v1.2，历史不足以mask填充，默认batch4，CPU可用FP32。输出NPZ joints/vertices米、anchors/endpoints/field、contact sigmoid、intensity相对响应；`touch-aoe-visualize`需内参投影。HF 24bc48a非gated，GT约186GB、100h伪标注62.4GB/28,047 clips/10,726,364 frames，另1h 0.6GB；原视频另取。代码根无LICENSE，vendor V-JEPA MIT不代表整体；HF自定义数据许可允许署名商用但不授予代码/权重，MANO/HumanCOIN等另受许可，HumanCOIN非商用。

## 局限与风险

几何/触觉GT分轨，响应非牛顿/绝对压力；低光、模糊、手部错位时掌图仍可能看似合理。原论文2,000小时不等于公开100小时；公开推理非完整训练/评估代码，未下载权重或真机运行。

## 结论

以共享MANO网格输出手姿、表面交互向量、接触和相对响应；独立GT两轨24小时，2,000小时伪标注实验但首批仅100小时公开。 以上均为作者报告或公开文件核对，无独立复现。

## 关联页面

- [TouchOrPose](./paper-touchorpose.md)：对视觉预测相较姿态基线做同姿态不同压力及独立动捕审计，提醒共享几何与触觉响应不等于真实载荷可辨识。

- [EgoScale](../methods/egoscale.md)：人视频预训练与机器人映射；区分预测指标和策略执行。
- [模仿学习](../methods/imitation-learning.md)：核对数据监督、输入模态与实际下游验证。

## 参考来源

- [论文通读归档](../../sources/papers/touch-aoe-arxiv-2612-37032.md)
- [官方代码与发布归档](../../sources/repos/touch-aoe.md)

## 推荐继续阅读

- [原文](https://arxiv.org/pdf/2612.37032v1)与[官方源代码](https://github.com/ant-research/Touch-AoE)对照。
