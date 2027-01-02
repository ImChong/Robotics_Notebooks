---
type: entity
tags: [paper, dexterous-grasping, object-agnostic, generative-model, cea-list]
status: complete
updated: 2027-01-02
arxiv: "2608.19759"
related:
  - ../concepts/dexterous-kinematics.md
  - ./paper-cotograsp.md
  - ../tasks/manipulation.md
  - ../overview/video-contact-control-10-papers-technology-map.md
original:
  - ../../sources/papers/next-inbound-health-20261212-218.md
sources:
  - ../../sources/papers/next-inbound-health-20261212-218.md
  - ../../sources/papers/goag_arxiv_2608_19759.md
  - ../../sources/sites/goag-cea-list.md
  - ../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md
summary: "GOAG（arXiv:2608.19759，IROS 2026）：只学夹爪接触流形，推理接入物体特征；MultiDex 86.93%；截至入库日项目页未开源。"
authors:
  - "Julien Merand"
  - "Boris Meden"
  - "Mathieu Grossard"
  - "Liming Chen"
---

# GOAG

**GOAG: Generative and Object-Agnostic Grasp Planner for Dexterous Robotic Manipulation**（[arXiv:2608.19759](https://arxiv.org/abs/2608.19759)，[项目页](../../sources/sites/goag-cea-list.md)）——巴黎-萨克雷大学 CEA-List；里昂中央理工 LIRIS。

> 署名核对（2027-01-02）：[arXiv:2608.19759v1 作者元数据](https://arxiv.org/abs/2608.19759v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**夹爪与物体在接触点共享表面几何——先学夹爪流形，推理再检索可接触区域。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GOAG | Generative Object-Agnostic Grasp | 本文生成式物体无关抓取规划器 |
| BPS | Basis Point Set | 夹爪工作空间点集编码 |
| MultiDex | Multi-Dexterous Grasp Dataset | 多灵巧手抓取评测集 |

## 为什么重要

- 纳入 [具身智能小站 2026-08-22 十篇盘点](../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md) 的「视频→接触→控制→VLA 持续学习」主线。
- 开源状态（入库日）：**未开源**。

## 核心原理

GOAG 在训练时学习抓手可接触表面分布，物体几何在推理时参与匹配；图 5 的实物实验采用 Allegro Hand。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 巴黎-萨克雷大学 CEA-List；里昂中央理工 LIRIS |
| **出处** | arXiv:2608.19759（2026-08） |
| **开源** | **未开源** |

### 流程总览

```mermaid
flowchart LR
  train[仅夹爪点云 + 接触分布] --> cvae[CVAE 接触流形]
  infer[未见物体 BPS] --> sample[采样潜变量 z]
  sample --> contacts[预测接触点 + Link 标签]
  contacts --> grasp[FC + 抓取优化]
```

## 评测

| 项 | 内容 |
|----|------|
| **主基准** | MultiDex，平均抓取成功率 **86.93%** |
| **夹爪覆盖** | 多款夹爪仿真评测 + 真机验证 |
| **效率** | 单次推理可批量生成大量候选抓取，较逐物体优化更快 |

- 数据出处：[ingest 摘录「结果」](../../sources/papers/goag_arxiv_2608_19759.md) 与 [具身智能小站 10 篇盘点](../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md)。
- 与 [CoToGrasp](./paper-cotograsp.md)（DexGraspNet）基准不同，两者只可作方法路线对照，不可直接比成功率。

## 结论

**不绑定物体训练数据，抓取模型才有机会在未见物体上真正泛化。**

- 训练阶段完全不依赖 object-specific 数据
- 推理时物体特征检索与夹爪能力兼容的接触区
- MultiDex 86.93% 且生成大量抓取更快
- 与 CoToGrasp 同 CEA-List 灵巧抓取线对照

## 源码运行时序图

**不适用**（截至 **2026-08-22**）：项目页未列可运行代码仓库。

## 与其他页面的关系

- [dexterous-grasping](../concepts/dexterous-kinematics.md)
- [paper-cotograsp](./paper-cotograsp.md)
- [manipulation](../tasks/manipulation.md)
- [视频–接触–控制 10 篇技术地图](../overview/video-contact-control-10-papers-technology-map.md)

## 工程实践

换抓手时记录训练所面向的运动学结构，并分别评估候选几何可行性、实物稳定性。

## 局限与风险

对未见物体的结果不等于无需任何适配即可换不同指型或执行器。

### 原文核对：证据与适用边界

GOAG 在训练时学习抓手可接触表面分布，物体几何在推理时参与匹配；图 5 的实物实验采用 Allegro Hand。

对未见物体的结果不等于无需任何适配即可换不同指型或执行器。

## 关联页面

- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 参考来源

- [固定版原文核对](../../sources/papers/next-inbound-health-20261212-218.md)

- [goag_arxiv_2608_19759](../../sources/papers/goag_arxiv_2608_19759.md)
- [goag-cea-list](../../sources/sites/goag-cea-list.md)
- [wechat_embodied_station_video_contact_control_10_papers_2026-08-22](../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md)

## 推荐继续阅读

- [arXiv:2608.19759](https://arxiv.org/abs/2608.19759)
