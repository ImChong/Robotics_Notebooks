---
type: overview
tags: [vln, navigation, datasets, simulation, category-hub, survey]
status: complete
updated: 2026-12-11
summary: "VLN 10 篇盘点 · 01 数据集与仿真平台（3 篇）— 任务如何定义、评测，并从离散导航图走向连续环境与高层目标定位？"
related:
  - ./vln-10-papers-technology-map.md
  - ./vln-category-02-algorithm-frameworks.md
  - ../entities/paper-vln-01-r2r.md
  - ../entities/paper-vln-02-vln-ce.md
  - ../entities/paper-vln-03-reverie.md
  - ../tasks/vision-language-navigation.md
  - ../entities/paper-humanoidvln.md
sources:
  - ../../sources/blogs/wechat_shenlan_vln_10_papers_survey.md
  - ../../sources/papers/vln_10_papers_catalog.md
  - ../../sources/papers/humanoidvln_arxiv_2608_12860.md
original: ../../sources/blogs/wechat_shenlan_vln_10_papers_survey.md
---

# VLN 分类 01：数据集与仿真平台

> **分类页**：对应 [深蓝具身智能 · VLN 10 项代表性研究](https://mp.weixin.qq.com/s/2_dYaN6IeWn_vvS_jmGqRQ) 的 **01 数据集与仿真平台** 分组；总地图见 [VLN 10 篇技术地图](./vln-10-papers-technology-map.md)。

## 一句话定义

**梳理 VLN 任务从离散导航图与逐步指令（R2R）、迁移到连续底层动作环境（VLN-CE）与高层目标指代定位（REVERIE）的评测与仿真平台演进。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLN | Vision-and-Language Navigation | 依据自然语言在环境中导航的具身任务 |
| R2R | Room-to-Room | Matterport3D 经典逐步导航指令数据集 |
| VLN-CE | VLN in Continuous Environments | 连续动作空间下的 VLN 设定与 benchmark 族 |

## 为什么重要

- **评测基准决定算法假设：** R2R 的离散全景图跳转降低了底层控制与避障门槛，使得早期的序列模型能聚焦跨模态 grounding；VLN-CE 和 REVERIE 则逐步剥离预设拓扑与密集逐步指令，把 VLN 推向连续动作与目标级语义推理。

## 核心原理与演进逻辑

**VLN 任务的基础设施如何演进？** 从离散导航图 + 逐步指令（R2R，21,567 条指令），到连续底层动作（VLN-CE 基于 Habitat），再到高层目标描述 + 物体定位（REVERIE，10,567 个全景位置与 4,140 个目标边界框）——每一步都在拉近仿真设定与真实机器人部署的距离。

## 本组论文（3 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 01 | R2R | [paper-vln-01-r2r.md](../entities/paper-vln-01-r2r.md) | [source](../../sources/papers/vln_survey_01_r2r.md) |
| 02 | VLN-CE | [paper-vln-02-vln-ce.md](../entities/paper-vln-02-vln-ce.md) | [source](../../sources/papers/vln_survey_02_vln_ce.md) |
| 03 | REVERIE | [paper-vln-03-reverie.md](../entities/paper-vln-03-reverie.md) | [source](../../sources/papers/vln_survey_03_reverie.md) |

## 后续物理平台（不在 10 篇盘点内）

策展三篇定义的是 Matterport / Habitat 时代的「测什么」。其后 Isaac 系工作把 **刚体动力学** 拉进 VLN；[HumanoidVLN](../entities/paper-humanoidvln.md)（arXiv:2608.12860）进一步把评测收窄到 **双足专属**：分本体 RL 步态、≥100 m² 可通行筛选、摔倒率（FR）。相对 VLN-PE / VLNVerse 的「多种机器人共用控制代理」，它不把人形当轮式互换 mesh。截至 2026-08-14 **待开源**，不替换本组 R2R / VLN-CE / REVERIE 入门顺序。

## 与算法框架组的分工

| 维度 | 本组（01 数据/平台） | [02 算法框架](./vln-category-02-algorithm-frameworks.md) |
|------|----------------------|----------------------------------------------------------|
| 回答 | **测什么、在哪测、动作空间如何定义** | **模型如何对齐、记忆、规划、扩数据、接 VLM** |
| 代表 | Matterport3D / Habitat / 高层 referring | PREVALENT → NaVid |

## 架构与路线图

```mermaid
flowchart LR
    S1["R2R (Matterport3D): 离散导航图 + 逐步指令"] --> S2["VLN-CE (Habitat): 连续底层动作空间"]
    S2 --> S3["REVERIE: 高层目标描述 + 物体定位"]
    S3 --> S4["后续物理平台 (Isaac 刚体动力学): HumanoidVLN 双足专属评测"]
```

## 工程实践

- **基准选型建议：** 做语言-动作对齐消融可先跑 R2R；验证真实运动控制与避障必须切到 VLN-CE（Habitat）；做「找物体」交互需纳入 REVERIE。
- **物理真实性补齐：** 若面向双足人形导航且关心步态与跌倒风险，需结合后续 [HumanoidVLN](../entities/paper-humanoidvln.md) 等动力学仿真设定。

## 局限与风险

- **离散图与静态扫描局限：** Matterport3D 为静态室内全景扫描，不含动态障碍与真实动力学接触；R2R 预定义导航图在真实部署中往往不可得。

## 关联页面

- [VLN 10 篇技术地图](./vln-10-papers-technology-map.md)
- [算法框架](./vln-category-02-algorithm-frameworks.md)
- [视觉–语言导航（VLN）](../tasks/vision-language-navigation.md)
- [SceneVerse++](../entities/sceneverse-pp.md) — 互联网视频→R2R 风格数据（后续数据扩展路线对照）
- [HumanoidVLN](../entities/paper-humanoidvln.md) — Isaac 人形物理 VLN（后续平台；待开源）

## 参考来源

- [wechat_shenlan_vln_10_papers_survey.md](../../sources/blogs/wechat_shenlan_vln_10_papers_survey.md)
- [vln_10_papers_catalog.md](../../sources/papers/vln_10_papers_catalog.md)
- [HumanoidVLN 论文摘录](../../sources/papers/humanoidvln_arxiv_2608_12860.md)

## 推荐继续阅读

- [VLN 四范式开源复现路径](./vln-open-source-repro-paradigms.md)
