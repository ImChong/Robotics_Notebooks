---
type: overview
tags: [egocentric, exocentric, ego-survey, category-hub, memory, video-generation]
status: complete
updated: 2026-12-10
summary: "Ego 9 篇专题 · 04 Ego+Exo（2 篇）— 第一视角有遮挡与空间盲区；EgoExoMem 与 E³C 指向 Ego+Exo+3D 环境记忆的长期数据与生成形态。"
related:
  - ./ego-9-papers-technology-map.md
  - ./ego-category-03-world-models.md
  - ../entities/paper-ego-08-egoexomem.md
  - ../entities/paper-ego-09-e3c.md
  - ../entities/paper-egoexomocap.md
  - ../concepts/video-as-simulation.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md
  - ../../sources/papers/ego_9_papers_catalog.md
original:
  - ../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md
---

# Ego 分类 04：Ego+Exo 融合

> **分类页**：**04 Ego+Exo**；总地图见 [Ego 9 篇技术地图](./ego-9-papers-technology-map.md)。

## 一句话定义

单看第一视角存在手-物遮挡与空间盲区，本分类索引 EgoExoMem 与 E³C，归纳「Ego + Exo + 3D 环境记忆」在理解推理与世界生成中的互补分工。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称视角感知与控制 |

## 为什么重要（核心问题）

**只看第一视角够不够？** Ego 擅长临场执行细节；Exo 补全人与物体的整体关系，3D 环境记忆抑制空间漂移。

## 本组论文（2 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 08 | EgoExoMem | [paper-ego-08-egoexomem.md](../entities/paper-ego-08-egoexomem.md) | [source](../../sources/papers/ego_survey_08_egoexomem.md) |
| 09 | E³C | [paper-ego-09-e3c.md](../entities/paper-ego-09-e3c.md) | [source](../../sources/papers/ego_survey_09_e3c.md) |

## 核心原理：架构与路线图

```mermaid
flowchart LR
    Ego["第一视角 (Ego): 临场执行细节 (存在遮挡与空间盲区)"] --> Fusion["Ego + Exo + 3D 环境记忆融合 (抑制空间漂移)"]
    Exo["第三视角 (Exo): 补全人与物体的整体关系"] --> Fusion
    Fusion --> Gen["理解、长期记忆与生成形态: EgoExoMem / E3C"]
    Fusion --> Recon["动捕重建互补: EgoExoMoCap (ECCV 2026)"]
```

## 工程实践与局限

- **协同边界：** 第一视角负责临场操作细节与手部接触前景，第三视角与 3D 记忆负责抑制空间漂移与跨时间一致性；硬件同步和外参标定是融合前提。
- **局限：** 本页为专题第 04 组索引页，两篇工作的具体消融与评测数字需分别回到 EgoExoMem 与 E³C 详情页及原文 PDF 核验。

## 关联页面

- [视频作为仿真](../concepts/video-as-simulation.md)
- [世界模型分类 03](./ego-category-03-world-models.md)
- [EgoExoMoCap](../entities/paper-egoexomocap.md) — 分布式 HMD ego-exo **动捕重建**（ECCV 2026 Spotlight）；与 EgoExoMem / E³C 的「理解/生成」互补

## 参考来源

- [wechat_embodied_ai_lab_ego_9_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md)
- [ego_9_papers_catalog.md](../../sources/papers/ego_9_papers_catalog.md)

## 推荐继续阅读

- [Ego 9 篇技术地图](./ego-9-papers-technology-map.md)
- [EgoExoMoCap](../entities/paper-egoexomocap.md)
