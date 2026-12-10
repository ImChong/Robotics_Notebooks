---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "ToddlerBot 主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过ACT/行为克隆模仿学习、扩散策略/流匹配、分层技能/专家策略转成可训练、可复用的地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。"
original: ../../sources/papers/loco_manip_161_survey_141_toddlerbot.md
sources:
  - ../../sources/papers/loco_manip_161_survey_141_toddlerbot.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-08-hardware-deployment.md
  - ../tasks/loco-manipulation.md
---

# ToddlerBot

**ToddlerBot** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 141/161** 篇，归类为 **08 硬件平台、感知配置与部署扩展**。

## 一句话定义

ToddlerBot 主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过ACT/行为克隆模仿学习、扩散策略/流匹配、分层技能/专家策略转成可训练、可复用的地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- ToddlerBot 主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过ACT/行为克隆模仿学习、扩散策略/流匹配、分层技能/专家策略转成可训练、可复用的地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。
- 人形 Loco-Manip 161 篇 **#141/161** · 硬件平台、感知配置与部署扩展。

## 核心机制（归纳）

### 策展导读要点

ToddlerBot 主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过ACT/行为克隆模仿学习、扩散策略/流匹配、分层技能/专家策略转成可训练、可复用的地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

### 方法流程图

```mermaid
flowchart LR
    Data["本体状态与关节 / 遥操作与外骨骼 / 仿真交互采数"] --> Platform["ToddlerBot 开源 ML 兼容人形平台"]
    Platform --> Policy["ACT 与行为克隆 / 扩散策略与流匹配 / 分层技能与专家策略"]
    Policy --> Out["可训练、可复用的地形与场景表征 (部署验证)"]
    Out --> Data
```

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 141/161 |
| 分组 | 08 硬件平台、感知配置与部署扩展 |
| 原文题目 | ToddlerBot: Open-Source ML-Compatible Humanoid Platform for Loco-Manipulation |
| 机构 | Stanford University |
| 发表日期 | 2025年10月6日 |
| 论文/项目 | https://toddlerbot.github.io |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://toddlerbot.github.io)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-08-hardware-deployment.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**ToddlerBot 的产出是「平台」而不是单一算法：把开源人形做成 ML 友好的采集-训练-部署载体，让遥操作数据与模仿/生成式策略能在同一台机器上跑通。**

- 真正起作用的是数据闭环本身：遥操作/外骨骼、本体状态与仿真交互数据构成采集侧，ACT/行为克隆、扩散策略/流匹配与分层技能构成策略侧。
- 适用边界在「开源可复制」这一侧——它给的是可搭建的实验载体与配套软件栈，而不是某项 loco-manip 指标的上限。
- 同类可对照 [Handroid](./handroid.md)（桌面 ML 平台的双形态手/人形取舍）。
- 边界：本条目为清单索引条目，硬件 BOM、成本与实机指标以 <https://toddlerbot.github.io> 为准。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-08-hardware-deployment](../overview/loco-manip-161-category-08-hardware-deployment.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，了解从示范或参考动作学习。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-08-hardware-deployment.md](../overview/loco-manip-161-category-08-hardware-deployment.md)
- 原始 source：[loco_manip_161_survey_141_toddlerbot.md](../../sources/papers/loco_manip_161_survey_141_toddlerbot.md)
- 同类桌面 ML 平台（双形态手/人形）：[Handroid](./handroid.md)

## 参考来源

- [loco_manip_161_survey_141_toddlerbot.md](../../sources/papers/loco_manip_161_survey_141_toddlerbot.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [机器人论文阅读笔记：ToddlerBot](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/12_Hardware_Design/ToddlerBot_Open-Source_ML-Compatible_Humanoid_Platform_for_Loco-Manipulation/ToddlerBot_Open-Source_ML-Compatible_Humanoid_Platform_for_Loco-Manipulation.html)
- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- 同题深读/既有实体：[paper-loco-manip-161-141-toddlerbot](../entities/paper-loco-manip-161-141-toddlerbot.md)
