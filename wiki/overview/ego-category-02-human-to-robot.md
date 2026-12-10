---
type: overview
tags: [egocentric, ego-survey, category-hub, imitation-learning, vla, mobile-manipulation]
status: complete
updated: 2026-12-10
summary: "Ego 9 篇专题 · 02 人→机器人（3 篇）— 第一视角视频须经对齐与共训才进策略；EgoMimic/EMMA 证 IL 缩放，Gaze2Act 补 VLA 空间意图。"
related:
  - ./ego-9-papers-technology-map.md
  - ./ego-category-01-data-collection.md
  - ./ego-category-03-world-models.md
  - ../methods/imitation-learning.md
  - ../methods/vla.md
  - ../methods/macrodata-egocentric-hand-action.md
  - ../entities/paper-ego-03-egomimic.md
  - ../entities/paper-ego-04-emma.md
  - ../entities/paper-ego-05-gaze2act.md
  - ../entities/paper-egoverse.md
  - ../entities/paper-joyai-ra-05.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md
  - ../../sources/papers/ego_9_papers_catalog.md
  - ../../sources/papers/egoverse_arxiv_2604_07607.md
  - ../../sources/blogs/macrodata_egocentric_video_3d_hand_actions.md
original:
  - ../../sources/papers/ego_survey_03_egomimic.md
  - ../../sources/blogs/macrodata_egocentric_video_3d_hand_actions.md
---

# Ego 分类 02：人→机器人

> **分类页**：**02 人→机器人**；总地图见 [Ego 9 篇技术地图](./ego-9-papers-technology-map.md)。

## 一句话定义

把人类第一视角视频与机器人观测/动作空间对齐并共训，是跨形态操作数据缩放的核心桥梁。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称视角感知与控制 |
| IL | Imitation Learning | 从专家演示学习策略，奖励难定义时的主路线 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |

## 为什么重要与核心问题

**人类第一视角怎么变成机器人可用的策略数据？** 手、身体、视角与机器人不一致；隐含的准备动作与视线需在管线中显式处理。

## 本组论文（3 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 03 | EgoMimic | [paper-ego-03-egomimic.md](../entities/paper-ego-03-egomimic.md) | [source](../../sources/papers/ego_survey_03_egomimic.md) |
| 04 | EMMA | [paper-ego-04-emma.md](../entities/paper-ego-04-emma.md) | [source](../../sources/papers/ego_survey_04_emma.md) |
| 05 | Gaze2Act | [paper-ego-05-gaze2act.md](../entities/paper-ego-05-gaze2act.md) | [source](../../sources/papers/ego_survey_05_gaze2act.md) |

## 核心原理与路线图

```mermaid
flowchart LR
    Raw["人类第一视角视频 (手/身体/视角不一致)"] --> Prep["显式处理准备动作、视线与度量手轨迹 (Gaze2Act / Macrodata)"]
    Prep --> Align["域对齐与人–机共训 (EgoMimic / EMMA / EgoVerse / JoyAI-RA 0.5)"]
    Align --> Policy["机器人策略: IL 缩放与 VLA 空间意图增强"]
```

## 工程实践与局限与风险

- **共训前提：** 人视频与遥操数据直接混训前需显式对齐手部/末端坐标系、视角差异与动作时间尺度，不能忽略隐含准备动作。
- **局限：** 专题综述仅提供 3 篇代表作地图坐标与外链入口，各篇定量指标及真实硬件收益须回到对应实体页及原论文核查。

## 关联页面

- [模仿学习](../methods/imitation-learning.md)、[VLA](../methods/vla.md)
- [世界模型](./ego-category-03-world-models.md)
- [EgoVerse](../entities/paper-egoverse.md) — 联盟级人→机共训研究：共训有效，但缩放依赖域对齐锚定
- [Macrodata Egocentric Hand-Action](../methods/macrodata-egocentric-hand-action.md) — 人视频 → **度量手轨迹** 的开源几何层（尚未含本体 retarget / 策略共训）
- [JoyAI-RA 0.5](../entities/paper-joyai-ra-05.md) — 隐式 latent-action + 显式 130-D 双对齐，把人视频做成通才操作主缩放轴（未开源）

## 参考来源

- [wechat_embodied_ai_lab_ego_9_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md)
- [ego_9_papers_catalog.md](../../sources/papers/ego_9_papers_catalog.md)
- [EgoVerse 论文摘录](../../sources/papers/egoverse_arxiv_2604_07607.md)
- [macrodata_egocentric_video_3d_hand_actions.md](../../sources/blogs/macrodata_egocentric_video_3d_hand_actions.md)

## 推荐继续阅读

- [机器人论文阅读笔记：EgoHumanoid](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/EgoHumanoid__Unlocking_In-the-Wild_Loco-Manipulation_with_Robot-Free_Egocentric_/EgoHumanoid__Unlocking_In-the-Wild_Loco-Manipulation_with_Robot-Free_Egocentric_.html)
- [EgoVerse 项目页](https://egoverse.ai/)
