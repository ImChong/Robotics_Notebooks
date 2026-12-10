---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "HOMIE 主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过PPO/RL 策略训练、全身控制器/WBC/MPC转成可训练、可复用的全身轨迹/动作序列、低层控制器目标、地形/场景表征。关键点是把PPO/RL 策略训练、全身控制器/WBC/MPC放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。"
original: ../../sources/papers/homie_arxiv_2502_13013.md
sources:
  - ../../sources/papers/loco_manip_161_survey_040_homie.md
  - ../../sources/papers/loco_manip_161_survey_129_homie.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
  - ../../sources/papers/homie_arxiv_2502_13013.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-02-upper-body-interface.md
  - ../overview/loco-manip-161-category-07-data-teleop.md
  - ../tasks/loco-manipulation.md
  - ./paper-roboreact.md
---

# HOMIE

**HOMIE** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A)，在该 survey 中出现 **两次**（第 **040/161** 篇归类 **02 上半身中心控制与移动操作接口**，第 **129/161** 篇归类 **07 数据采集与遥操作系统**；策展分类不同，canonical 实体仅此页）。

## 一句话定义

HOMIE 主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过PPO/RL 策略训练、全身控制器/WBC/MPC转成可训练、可复用的全身轨迹/动作序列、低层控制器目标、地形/场景表征。关键点是把PPO/RL 策略训练、全身控制器/WBC/MPC放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- HOMIE 主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过PPO/RL 策略训练、全身控制器/WBC/MPC转成可训练、可复用的全身轨迹/动作序列、低层控制器目标、地形/场景表征。关键点是把PPO/RL 策略训练、全身控制器/WBC/MPC放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。
- 人形 Loco-Manip 161 篇 **#040/161** · 上半身中心控制与移动操作接口；**#129/161** · 数据采集与遥操作系统（同一论文双槽位）。

## 核心机制（归纳）

### 策展导读要点

HOMIE 主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过PPO/RL 策略训练、全身控制器/WBC/MPC转成可训练、可复用的全身轨迹/动作序列、低层控制器目标、地形/场景表征。关键点是把PPO/RL 策略训练、全身控制器/WBC/MPC放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

### 方法流程图

```mermaid
flowchart LR
    Data["同构外骨骼座舱/本体状态/仿真交互数据"] --> Link["PPO/RL 策略训练 + WBC/MPC 一体化链路"]
    Link --> Out["全身轨迹/低层控制器目标/地形与场景表征"]
    Out --> Data
```

## 工程实践

- 复现或选型时直接回到[原文 / 项目页](https://homietele.github.io/)核对外骨骼座舱硬件、数据格式与低层全身控制器接口；本页仅为 161 篇清单索引，未通读原文。
- 作为低层全身跟踪器被下游复用时（见下方关联），需自行验证 WBC 在目标平台上的鲁棒性。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 040/161 与 129/161（同一论文双槽位） |
| 分组 | 02 上半身中心控制与移动操作接口；07 数据采集与遥操作系统 |
| 原文题目 | HOMIE: Humanoid Loco-Manipulation with Isomorphic Exoskeleton Cockpit |
| 机构 | Shanghai AI Laboratory、Multimedia Laboratory, The Chinese University of Hong Kong |
| 发表日期 | 2025年4月28日 |
| 论文/项目 | https://homietele.github.io/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://homietele.github.io/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-02-upper-body-interface.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**HOMIE 的定位是同构外骨骼座舱：把遥操作硬件与 RL 全身控制绑成同一条闭环，因此它既是移动操作接口，也是数据采集系统。**

- 同一篇论文在 161 篇里占两个槽位（**#040** 上半身中心控制与移动操作接口、**#129** 数据采集与遥操作系统）本身就是结论：在这条路线上接口设计与数据管线是同一件事；canonical 实体只此一页。
- 起作用的机制是链路合并：PPO/RL 策略训练与全身控制器/WBC/MPC 放在同一训练/部署链路，减少高层目标到低层动作之间的断点，产出含全身轨迹、低层控制器目标与地形/场景表征。
- 本页为 161 篇清单索引条目，量化 benchmark 与实机指标以 [原文 / 项目页](https://homietele.github.io/) 为准；座舱式接口也不自动解决底层 WBC 鲁棒性，须与运控/接触控制对照。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-02-upper-body-interface](../overview/loco-manip-161-category-02-upper-body-interface.md)、[loco-manip-161-category-07-data-teleop](../overview/loco-manip-161-category-07-data-teleop.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限与常见误区

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-02-upper-body-interface.md](../overview/loco-manip-161-category-02-upper-body-interface.md)、[loco-manip-161-category-07-data-teleop.md](../overview/loco-manip-161-category-07-data-teleop.md)
- 原始 source：[loco_manip_161_survey_040_homie.md](../../sources/papers/loco_manip_161_survey_040_homie.md)
- 下游复用：[RoboReact](./paper-roboreact.md) 把 HOMIE 当低层全身跟踪器，高层技能从生成 egocentric 视频蒸馏（arXiv:2608.03387）。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。

## 参考来源

- [homie_arxiv_2502_13013.md](../../sources/papers/homie_arxiv_2502_13013.md) — arXiv 原文归档
- [loco_manip_161_survey_040_homie.md](../../sources/papers/loco_manip_161_survey_040_homie.md) — 161 篇策展摘录（#040）
- [loco_manip_161_survey_129_homie.md](../../sources/papers/loco_manip_161_survey_129_homie.md) — 161 篇策展摘录（#129）
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
