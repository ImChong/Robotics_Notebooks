---
type: entity
tags: [paper, egocentric, ego-survey, embodied-ai, georgia-tech]
status: complete
updated: 2027-01-02
arxiv: "2509.04443"
code: "https://ego-moma.github.io/"
summary: "人类移动操作 Ego 数据 + 静态机器人数据共训，绕开大规模移动机器人遥操作成本。"
original: ../../sources/papers/ego_survey_04_emma.md
sources:
  - ../../sources/papers/ego_survey_04_emma.md
  - ../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md
  - ../../sources/papers/ego_9_papers_catalog.md
related:
  - ../overview/ego-9-papers-technology-map.md
  - ../overview/ego-category-02-human-to-robot.md
authors:
  - "Lawrence Y. Zhu"
  - "Pranav Kuppili"
  - "Ryan Punamiya"
  - "Patcharapong Aphiwetsa"
  - "Dhruv Patel"
  - "Simar Kareer"
  - "Sehoon Ha"
  - "Danfei Xu"
---

# EMMA（跨本体人机迁移 · arXiv:2509.04443）

**EMMA** 收录于 [具身智能研究室 · Ego 9 篇专题](https://mp.weixin.qq.com/s/4JQ1xa-cJ7J1ep_e4txNnA) **第 04/9** 篇，归类为 **02 人→机器人**。

> **命名注意：** 勿与 Waymo 驾驶端到端模型 [EMMA（End-to-End Multimodal Model for Autonomous Driving）](./paper-emma-waymo-e2e.md)（arXiv:2410.23262）混淆。

> 署名核对（2027-01-02）：[arXiv:2509.04443v3 作者元数据](https://arxiv.org/abs/2509.04443v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

人类移动操作 Ego 数据 + 静态机器人数据共训，绕开大规模移动机器人遥操作成本。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称视角感知与控制 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |

## 为什么重要

- 移动操作最贵的地方在于：机器人不只是动手，还要移动身体。让机器人完成移动操作遥操作，成本比固定机械臂高很多。EMMA 的思路是用 **人类移动操作数据 + 静态机器人数据** 共同训练，绕开大规模移动机器人遥操作。
- 这篇让我意识到，Ego 的重要性不是局限在手部操作。只要任务涉及“人怎么走过去、怎么靠近物体、怎么把身体对准操作对象”，第一视角都会比外部视频更贴近执行过程。

## 流程总览

```mermaid
flowchart TD
    HD["人类移动操作数据 D_H：Aria 眼镜（第一视角 RGB、手部位姿 H_p、头部位姿 H_d）"] --> NAVRT["导航重定向：头部位姿投影到地面，优化差速速度指令 (v, ω)"]
    HD --> MANALIGN["操作对齐：动作块转到观测时相机坐标系 + Z-score 归一化"]
    HD --> PHASE["无监督阶段识别：手/头速度比 + GMM → 操作 / 导航阶段标签"]
    RD["机器人静态操作数据 D_R：Aria + 腕部相机 + 关节位置（遥操作）"] --> MANALIGN
    NAVRT --> COT["人-机联合 co-training"]
    MANALIGN --> COT
    PHASE --> COT
    COT --> STEM["模态 stems：共享第一视角视觉 stem + 腕部 / 位姿 / 路点 stems"]
    STEM --> TRUNK["共享 decoder-only Transformer trunk（前置 M 个可学习动作 token）"]
    TRUNK --> H1["机器人双臂关节动作头"]
    TRUNK --> H2["人类末端执行器动作头"]
    TRUNK --> H3["导航动作头 (x, y, ω)"]
    TRUNK --> H4["阶段预测头（辅助）"]
    H3 --> DEP["部署：阶段感知调制导航动作块（操作阶段导航插值为零，导航阶段替换未来操作位置）"]
    H4 --> DEP
```

图依据：论文 §III、§IV-A 至 §IV-C / Fig. 2、Fig. 3、Algorithm 1、式 (1)–(5)。

## 核心机制（归纳）

### 1）策展导读要点

移动操作最贵的地方在于：机器人不只是动手，还要移动身体。让机器人完成移动操作遥操作，成本比固定机械臂高很多。EMMA 的思路是用 **人类移动操作数据 + 静态机器人数据** 共同训练，绕开大规模移动机器人遥操作。

### 2）策展导读要点

这篇让我意识到，Ego 的重要性不是局限在手部操作。只要任务涉及“人怎么走过去、怎么靠近物体、怎么把身体对准操作对象”，第一视角都会比外部视频更贴近执行过程。

### 3）策展导读要点

**未来移动操作最缺的，可能不是某一个抓取动作，而是人如何在空间里组织身体和任务。** 这恰好是 Ego 数据最容易记录下来的部分。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 04/9 |
| 分组 | 02 人→机器人 |
| 出处 | 2025 · arXiv |
| 论文/项目 | <https://arxiv.org/abs/2509.04443> |
| 代码/项目 | <https://ego-moma.github.io/> |

## 结论

**用人类移动操作 Ego 数据与静态机器人数据共训，绕开大规模移动机器人遥操作成本，把「人如何在空间里组织身体和任务」这一最缺的部分补上。**

1. **动机** — 移动操作贵在机器人既动手又移动身体，遥操作成本远高于固定机械臂；EMMA 用人类移动操作 + 静态机器人数据共训规避。
2. **Ego 的价值** — 只要任务涉及人怎么走过去、靠近、把身体对准操作对象，第一视角就比外部视频更贴近执行过程。
3. **清单索引信息** — 具身智能研究室 Ego 9 篇第 04/9，归类 02 人→机器人，2025 arXiv（2509.04443），项目页 ego-moma.github.io。
4. **常见误区** — Ego 视频不天然等于机器人策略数据，须经重建、对齐、重定向与物理过滤。
5. **命名注意** — 勿与 Waymo 驾驶端到端模型 EMMA（arXiv:2410.23262）混淆；量化 benchmark 与实机指标以原文 PDF / 项目页为准。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [ego-9-papers-technology-map](../overview/ego-9-papers-technology-map.md)、[ego-category-02-human-to-robot](../overview/ego-category-02-human-to-robot.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. Ego 视频不会天然等于机器人策略数据；须经过重建、对齐、重定向与物理过滤。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md) — 延伸阅读，对照移动与操作协同任务。
- [遥操作](../tasks/teleoperation.md) — 延伸阅读，了解操作员与机器人之间的控制接口。

## 关联页面

- 技术地图：[ego-9-papers-technology-map.md](../overview/ego-9-papers-technology-map.md)
- 分类 hub：[ego-category-02-human-to-robot.md](../overview/ego-category-02-human-to-robot.md)
- 原始 source：[ego_survey_04_emma.md](../../sources/papers/ego_survey_04_emma.md)

## 参考来源

- [ego_survey_04_emma.md](../../sources/papers/ego_survey_04_emma.md) — Ego 9 篇策展摘录
- [ego_9_papers_catalog.md](../../sources/papers/ego_9_papers_catalog.md) — 9 篇总表
- [wechat_embodied_ai_lab_ego_9_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md) — 微信公众号编译导读
- 论文/项目：<https://arxiv.org/abs/2509.04443>
- [arXiv PDF](https://arxiv.org/pdf/2509.04443)：已通读方法部分（实验与附录以略读为准）：§III 硬件与数据、§IV-A 至 §IV-C

## 推荐继续阅读

- [Ego 9 篇技术地图](../overview/ego-9-papers-technology-map.md)
- [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)
