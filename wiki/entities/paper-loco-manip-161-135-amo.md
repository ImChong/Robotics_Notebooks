---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "AMO 把本体状态与关节序列、仿真交互数据、接触力/触觉信号转成可跟踪的身体目标，并通过PPO/RL 策略训练、ACT/行为克隆模仿学习、全身控制器/WBC/MPC训练或组合全身策略，最终输出全身轨迹/动作序列。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。"
original: ../../sources/papers/loco_manip_161_survey_135_amo.md
sources:
  - ../../sources/papers/loco_manip_161_survey_135_amo.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-08-hardware-deployment.md
  - ../tasks/loco-manipulation.md
  - ./paper-humanoid-touch-dream.md
  - ./paper-homebody.md
---

# AMO

**AMO** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 135/161** 篇，归类为 **08 硬件平台、感知配置与部署扩展**。

## 一句话定义

AMO 把本体状态与关节序列、仿真交互数据、接触力/触觉信号转成可跟踪的身体目标，并通过PPO/RL 策略训练、ACT/行为克隆模仿学习、全身控制器/WBC/MPC训练或组合全身策略，最终输出全身轨迹/动作序列。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- AMO 把本体状态与关节序列、仿真交互数据、接触力/触觉信号转成可跟踪的身体目标，并通过PPO/RL 策略训练、ACT/行为克隆模仿学习、全身控制器/WBC/MPC训练或组合全身策略，最终输出全身轨迹/动作序列。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。
- 人形 Loco-Manip 161 篇 **#135/161** · 硬件平台、感知配置与部署扩展。

## 核心机制（归纳）

### 策展导读要点

AMO 把本体状态与关节序列、仿真交互数据、接触力/触觉信号转成可跟踪的身体目标，并通过PPO/RL 策略训练、ACT/行为克隆模仿学习、全身控制器/WBC/MPC训练或组合全身策略，最终输出全身轨迹/动作序列。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。

### 方法流程图

```mermaid
flowchart LR
    In["本体状态与关节序列 / 仿真交互数据 / 接触力与触觉信号"] --> Target["可跟踪的身体目标表示"]
    Target --> Policy["PPO/RL + ACT/行为克隆 + 全身控制器 WBC/MPC (动作 chunk 与闭环执行)"]
    Policy --> Out["全身轨迹与动作序列"]
```

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 135/161 |
| 分组 | 08 硬件平台、感知配置与部署扩展 |
| 原文题目 | AMO: Adaptive Motion Optimization for Hyper-Dexterous Humanoid Whole-Body Control |
| 机构 | UC San Diego |
| 发表日期 | 2025年5月6日 |
| 论文/项目 | https://amo-humanoid.github.io/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://amo-humanoid.github.io/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-08-hardware-deployment.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**AMO 的关键顺序是「先把目标做成可跟踪的身体指令，再谈学策略」：把本体状态、仿真交互与接触力/触觉统一成身体目标，让 RL、行为克隆与 WBC/MPC 在同一套目标表示上协作。**

- 真正起作用的是目标表示加动作 chunk：示范被压成可监督的动作预测问题，再靠动作 chunk 或闭环执行压住时序抖动。
- 训练栈是混合的（PPO/RL + ACT/行为克隆 + 全身控制器/WBC/MPC），调试面比单一端到端策略大，但也更容易在某一层单独替换。
- 边界：归入 08 类（[硬件平台、感知配置与部署扩展](../overview/loco-manip-161-category-08-hardware-deployment.md)），本页为清单索引条目，hyper-dexterous 全身控制的量化口径以 <https://amo-humanoid.github.io/> 为准。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-08-hardware-deployment](../overview/loco-manip-161-category-08-hardware-deployment.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-08-hardware-deployment.md](../overview/loco-manip-161-category-08-hardware-deployment.md)
- 原始 source：[loco_manip_161_survey_135_amo.md](../../sources/papers/loco_manip_161_survey_135_amo.md)
- [HomeBody](./paper-homebody.md) — 以 AMO 作 System 0 低层的长程 loco-manipulation 系统

## 参考来源

- [loco_manip_161_survey_135_amo.md](../../sources/papers/loco_manip_161_survey_135_amo.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- [HTD 解耦 WBC](paper-humanoid-touch-dream.md) — 项目页将 AMO 作为跟踪误差对照
- 同题深读/既有实体：[paper-loco-manip-161-135-amo](../entities/paper-loco-manip-161-135-amo.md)
