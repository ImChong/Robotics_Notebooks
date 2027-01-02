---
type: entity
tags: [paper, dexterous-grasping, contact-topology, generative-model, cea-list]
status: complete
updated: 2027-01-02
arxiv: "2608.19776"
related:
  - ../concepts/dexterous-kinematics.md
  - ./paper-goag.md
  - ../tasks/manipulation.md
  - ../overview/video-contact-control-10-papers-technology-map.md
sources:
  - ../../sources/papers/cotograsp_arxiv_2608_19776.md
  - ../../sources/sites/cotograsp-cea-list.md
  - ../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md
original: ../../sources/papers/cotograsp_arxiv_2608_19776.md
summary: "CoToGrasp（arXiv:2608.19776，ECCV 2026）：接触拓扑条件 + canonical workspace 物体无关训练；DexGraspNet SOTA；截至入库日项目页未开源。"
authors:
  - "Julien Merand"
  - "Boris Meden"
  - "Liming Chen"
  - "Mathieu Grossard"
---

# CoToGrasp

**CoToGrasp: Contact-Topology-Conditioned Dexterous Grasp Synthesis via Canonical Workspace Learning**（[arXiv:2608.19776](https://arxiv.org/abs/2608.19776)，[项目页](../../sources/sites/cotograsp-cea-list.md)）——巴黎-萨克雷大学 CEA-List；里昂中央理工 LIRIS。

> 署名核对（2027-01-02）：[arXiv:2608.19776v3 作者元数据](https://arxiv.org/abs/2608.19776v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**接触拓扑把「能抓」推进到「为任务而抓」，并与任意物体几何解耦。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CVAE | Conditional Variational Autoencoder | 条件变分自编码生成抓取 |
| BPS | Basis Point Set | 物体/夹爪点云编码 |
| FC | Force Closure | 力闭合稳定性检验 |

## 为什么重要

- 纳入 [具身智能小站 2026-08-22 十篇盘点](../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md) 的「视频→接触→控制→VLA 持续学习」主线。
- 开源状态（入库日）：**未开源**。

## 核心原理

将特征化的 canonical workspace 与接触拓扑条件解耦：在夹爪中心参考域用 CVAE 生成接触模板，结合 label-consistency 与 force closure 过滤后再能量优化关节角配置。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 巴黎-萨克雷大学 CEA-List；里昂中央理工 LIRIS |
| **出处** | arXiv:2608.19776（2026-08） |
| **开源** | **未开源** |

### 流程总览

```mermaid
flowchart LR
  type[接触拓扑类型] --> canon[Canonical Workspace 投影]
  canon --> gen[CVAE 语义接触模板]
  gen --> val[Label-Consistency + FC 过滤]
  val --> opt[能量优化关节配置]
```

## 评测

| 项 | 内容 |
|----|------|
| **主基准** | DexGraspNet 大规模灵巧抓取合成，报 SOTA |
| **真机** | Allegro Hand + YCB 物体集验证 |
| **泛化设定** | 训练不见物体数据，推理阶段 zero-shot 接入未见几何 |

- 定量明细以 [arXiv:2608.19776](https://arxiv.org/abs/2608.19776) 原文表格为准；本页仅记录 [ingest 摘录](../../sources/papers/cotograsp_arxiv_2608_19776.md) 已核实的基准与平台，未复述未经核对的具体数值。
- 与同组 [GOAG](./paper-goag.md)（MultiDex 86.93%）属同一「物体无关训练」对照线，但基准不同，不可直接比大小。

## 结论

**功能意图应在 gripper-centric 域学习，推理时再 zero-shot 接到未见物体。**

- 物体无关训练绕过昂贵 taxonomy 标注
- canonical workspace 解耦功能意图与几何
- DexGraspNet 大规模评测 SOTA
- 项目页无公开代码链

## 源码运行时序图

**不适用**（截至 **2026-08-22**）：项目页未列可运行代码仓库。

## 工程实践

- 训练阶段不依赖目标物体标注，推理阶段直接以 zero-shot 方式匹配未见物体几何并优化 Allegro Hand 等多指灵巧手构型；截至目前未开源代码与权重。

## 局限与风险

- 依赖高精度点云或完整表面接触候选质量；项目页尚无公开代码仓库，复现需自行实现 canonical workspace 映射与能量优化目标。

## 与其他工作的对比

| 对比维度 | CoToGrasp（本文，arXiv:2608.19776） | [GOAG](./paper-goag.md) | 传统物体为中心抓取合成 |
|---|---|---|---|
| **表征域与对齐方式** | **Gripper-centric canonical workspace** 学习功能意图与接触拓扑，推理时 zero-shot 接入未见物体几何 | 物体无关训练对照线，MultiDex 基准报告 86.93% | 依赖目标物体类别或大量 taxonomy 标注 |
| **评测基准与平台** | DexGraspNet 大规模灵巧抓取合成 + Allegro Hand / YCB 真机验证 | MultiDex 等基准（与 DexGraspNet 协议不同，不可直接比数值大小） | 多在特定已知物体集上评测 |
| **开源边界** | 截至核查项目页未提供公开代码与权重 | 各自开源范围见对应实体页 | — |

## 关联页面

- [Grasp Pose Estimation（抓取位姿估计）](../methods/grasp-pose-estimation.md) — 对照接触拓扑条件的灵巧抓取与 6-DoF 抓取候选生成，不能只用腕部位姿描述全部接触。

- [dexterous-grasping](../concepts/dexterous-kinematics.md)
- [paper-goag](./paper-goag.md)
- [manipulation](../tasks/manipulation.md)
- [视频–接触–控制 10 篇技术地图](../overview/video-contact-control-10-papers-technology-map.md)

## 参考来源

- [cotograsp_arxiv_2608_19776](../../sources/papers/cotograsp_arxiv_2608_19776.md)
- [cotograsp-cea-list](../../sources/sites/cotograsp-cea-list.md)
- [wechat_embodied_station_video_contact_control_10_papers_2026-08-22](../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md)

## 推荐继续阅读

- [arXiv:2608.19776](https://arxiv.org/abs/2608.19776)
