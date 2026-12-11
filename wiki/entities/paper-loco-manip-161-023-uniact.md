---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "UniAct 把语言指令转成可跟踪的身体目标，并通过策略网络和控制模块训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是把策略网络和控制模块放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。"
original: ../../sources/papers/loco_manip_161_survey_023_uniact.md
sources:
  - ../../sources/papers/loco_manip_161_survey_023_uniact.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-01-motion-base-wbt.md
  - ../tasks/loco-manipulation.md
---

# UniAct

**UniAct** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 023/161** 篇，归类为 **01 运控基座与通用全身跟踪**。

## 一句话定义

UniAct 把语言指令转成可跟踪的身体目标，并通过策略网络和控制模块训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是把策略网络和控制模块放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- UniAct 把语言指令转成可跟踪的身体目标，并通过策略网络和控制模块训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是把策略网络和控制模块放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。
- 人形 Loco-Manip 161 篇 **#023/161** · 运控基座与通用全身跟踪。

## 核心机制（归纳）

### 策展导读要点

UniAct 把语言指令转成可跟踪的身体目标，并通过策略网络和控制模块训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是把策略网络和控制模块放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

### 方法流程图

```mermaid
flowchart LR
    Lang["语言指令"] --> Target["可跟踪身体目标"]
    Target --> Unified["策略网络与控制模块一体化训练/部署链路"]
    Unified --> Out["全身轨迹/动作序列与低层控制器目标"]
```

## 工程实践

### 源码运行时序图

官方仓库 `jnnan/uniact-code` 提供仿真训练与策略运行入口 `robot_client.py`、`infer_robot.py` 与模块 `infer_fsq_ar.py`（检出类/函数 `TokenDecoder, naming, load_finetuned_model`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as robot_client.py
    participant ENV as infer_robot.py
    participant POL as infer_fsq_ar.py
    participant SIM as numpy
    CLI->>ENV: Parse args & initialize environment via naming
    ENV->>SIM: Step physics & sample observations/rewards
    SIM-->>POL: Feed proprioception / visual observation tensor
    POL->>ENV: Compute action via TokenDecoder and log rollout/checkpoint
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 023/161 |
| 分组 | 01 运控基座与通用全身跟踪 |
| 原文题目 | UniAct: Unified Motion Generation and Action Streaming for Humanoid Robots |
| 机构 | Institute for AI, Peking University、Beijing Institute for General Artificial Intelligence (BIGAI)、School of Psychological and Cognitive Sciences, Peking University、School of Computer Science, Peking University |
| 发表日期 | 2025年12月30日 |
| 论文/项目 | https://jnnan.github.io/uniact/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://jnnan.github.io/uniact/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-01-motion-base-wbt.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**UniAct 的取舍是「一条链路到底」：把语言指令→可跟踪身体目标→低层控制器目标的策略网络与控制模块放进同一训练/部署链路，用消除断点换取高层意图与低层动作的一致性。**

- 起作用的是链路合并本身，而不是某个单点模型：输出同时是全身轨迹/动作序列与低层控制器目标，因此它被归到 **01 运控基座与通用全身跟踪** 而非上层规划分组。
- 合并链路不等于底层鲁棒：loco-manip 单篇工作不自动解决 **WBC 鲁棒性**，仍须与运控/接触控制类工作对照阅读。
- 本页为 161 篇 **#023/161** 清单索引条目，未搬运原文量化 benchmark 与实机指标；数值以 [原文 / 项目页](https://jnnan.github.io/uniact/) 为准。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-01-motion-base-wbt](../overview/loco-manip-161-category-01-motion-base-wbt.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-01-motion-base-wbt.md](../overview/loco-manip-161-category-01-motion-base-wbt.md)
- 原始 source：[loco_manip_161_survey_023_uniact.md](../../sources/papers/loco_manip_161_survey_023_uniact.md)
- [Whole-Body Motion Tracking · 人形全身动作跟踪](../methods/whole-body-motion-tracking.md)：对应人形全身动作跟踪基座，将高层语言目标统一映射为可跟踪的全身轨迹与底层控制指令。

## 参考来源

- [loco_manip_161_survey_023_uniact.md](../../sources/papers/loco_manip_161_survey_023_uniact.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [机器人论文阅读笔记：UniAct](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/UniAct__Unified_Motion_Generation_and_Action_Streaming_for_Humanoid_Robots/UniAct__Unified_Motion_Generation_and_Action_Streaming_for_Humanoid_Robots.html)
- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- 同题深读/既有实体：[paper-loco-manip-161-023-uniact](../entities/paper-loco-manip-161-023-uniact.md)
