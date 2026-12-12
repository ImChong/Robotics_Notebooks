---
type: overview
tags: [agibot, motion-control, whole-body-control, category-hub, survey, bfm]
status: complete
updated: 2026-12-12
summary: "智元 2026-06 发布 · 05 身体能力底座 — BFM-2 运动小脑与 AGILE 感控闭环如何补身体层？"
related:
  - ./agibot-june-2026-release-technology-map.md
  - ./agibot-release-category-04-execution-vla.md
  - ./bfm-41-papers-technology-map.md
  - ./humanoid-motion-cerebellum-technology-map.md
  - ../entities/agibot-bfm-2.md
  - ../entities/agibot-agile.md
  - ../concepts/behavior-foundation-model.md
sources:
  - ../../sources/blogs/inbound-next200-061-agibot-release-category-05-body-foundations.md
  - ../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
original: ../../sources/blogs/inbound-next200-061-agibot-release-category-05-body-foundations.md
---

# 智元发布分类 05：身体能力底座

> **分类页**：对应发布会 **两个能力底座**（运动小脑 + 感控闭环）；总地图见 [智元 2026-06 发布技术地图](./agibot-june-2026-release-technology-map.md)。

## 一句话定义

**智元发布分类 05：身体能力底座**：智元 2026-06 发布 · 05 身体能力底座 — BFM-2 运动小脑与 AGILE 感控闭环如何补身体层？

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 行为基础模型，可复用身体能力接口 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 为智元发布分类 05：身体能力底座研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心问题

高层规划完整时，**身体层**仍可能失败：**动作间如何过渡？视觉反馈如何进入控制？** 本组两个底座分别回答。

## 本组项目（2 个 · 能力底座）

| # | 项目 | 角色 | Wiki 实体 |
|---|------|------|-----------|
| 05 | BFM-2 | **运动小脑** — 动作插值与动态闭环 | [agibot-bfm-2.md](../entities/agibot-bfm-2.md) |
| 06 | AGILE | **感控一体** — 视觉进入控制闭环 | [agibot-agile.md](../entities/agibot-agile.md) |

## 与 GO-2 / BFM 学术线分工

| 层 | 项目 | 分工 |
|----|------|------|
| 语义–动作 | [GO-2](../entities/go-2.md) | 规划到可执行动作序列 |
| 运控底座 | BFM-2 | 动作过渡、肌肉记忆式闭环 |
| 感控底座 | AGILE | 眼–身接口、视觉驱动控制调整 |
| 学术脉络 | [BFM 41 篇](./bfm-41-papers-technology-map.md) | awesome-bfm-papers 问题分类 |

## 架构与路线图

```mermaid
flowchart TD
    GO2["语义–动作层: GO-2 (规划到可执行动作序列)"] --> BFM2["运控底座: BFM-2 (运动小脑 / 动作插值与肌肉记忆闭环)"]
    GO2 --> AGILE["感控底座: AGILE (眼–身接口 / 视觉驱动控制调整)"]
    Acad["学术脉络: BFM 41 篇 (awesome-bfm-papers 问题分类)"] --> BFM2
    BFM2 --> Exec["身体层稳定动作过渡与闭环执行"]
    AGILE --> Exec
```

## 核心机制

智元 2026-06 发布 · 05 身体能力底座 — BFM-2 运动小脑与 AGILE 感控闭环如何补身体层？

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 一手资料复核

原文把 BFM-2 列作动作执行底座，AGILE 列作视觉控制闭环底座；GO-2 位于语义规划到执行的接口，并没有因三者在同一发布中就处于同一层。

这是策展文章的分层读法，不等于发布方提供了联合接口规范，也不等于 BFM-2 与 AGILE 均已开源。

## 关联页面

- [运动小脑 64 篇地图](./humanoid-motion-cerebellum-technology-map.md)
- [语义执行基座](./agibot-release-category-04-execution-vla.md)

## 参考来源


- [固定一手资料与原文核对](../../sources/blogs/inbound-next200-061-agibot-release-category-05-body-foundations.md)
- [wechat_embodied_ai_lab_agibot_june_2026_release.md](../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md)
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md)

## 推荐继续阅读

- [BFM-2 视频（B站）](https://www.bilibili.com/video/BV1ZzGe6oEmk/)
- [AGILE 视频（B站）](https://www.bilibili.com/video/BV1SmGD6xEPS/)
