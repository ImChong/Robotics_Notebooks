---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "这篇工作把相机图像/多视角观测、本体状态与关节序列、仿真交互数据转成可跟踪的身体目标，并通过世界模型/视频预测、全身控制器/WBC/MPC训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是把世界模型/视频预测、全身控制器/WBC/MPC放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。"
original: ../../sources/papers/loco_manip_161_survey_028_n028.md
sources:
  - ../../sources/papers/loco_manip_161_survey_028_n028.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-01-motion-base-wbt.md
  - ../tasks/loco-manipulation.md
---

# 从专家到通用：走向人形机器人的通用全身控制

**从专家到通用：走向人形机器人的通用全身控制** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 028/161** 篇，归类为 **01 运控基座与通用全身跟踪**。

## 一句话定义

这篇工作把相机图像/多视角观测、本体状态与关节序列、仿真交互数据转成可跟踪的身体目标，并通过世界模型/视频预测、全身控制器/WBC/MPC训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是把世界模型/视频预测、全身控制器/WBC/MPC放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 这篇工作把相机图像/多视角观测、本体状态与关节序列、仿真交互数据转成可跟踪的身体目标，并通过世界模型/视频预测、全身控制器/WBC/MPC训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是把世界模型/视频预测、全身控制器/WBC/MPC放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。
- 人形 Loco-Manip 161 篇 **#028/161** · 运控基座与通用全身跟踪。

## 核心机制（归纳）

### 策展导读要点

这篇工作把相机图像/多视角观测、本体状态与关节序列、仿真交互数据转成可跟踪的身体目标，并通过世界模型/视频预测、全身控制器/WBC/MPC训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是把世界模型/视频预测、全身控制器/WBC/MPC放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

### 方法流程图

```mermaid
flowchart LR
    In["多视角观测/本体状态/仿真交互数据"] --> Target["可跟踪身体目标"]
    Target --> Link["世界模型与视频预测 + WBC/MPC 一体化链路"]
    Link --> Out["全身轨迹/动作序列与低层控制器目标"]
```

## 工程实践

### 源码运行时序图

**不适用**：官方入口 https://github.com/BeingBeyond/BumbleBee 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 028/161 |
| 分组 | 01 运控基座与通用全身跟踪 |
| 原文题目 | From Experts to a Generalist: Toward General Whole-Body Control for Humanoid Robots |
| 机构 | Peking University |
| 发表日期 | 2025年9月2日 |
| 论文/项目 | https://beingbeyond.github.io/BumbleBee/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://beingbeyond.github.io/BumbleBee/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-01-motion-base-wbt.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**这篇工作的主张是「从专家到通才」：与其为每类任务各留一个专家控制器，不如把世界模型/视频预测与全身控制器（WBC/MPC）放进同一条训练与部署链路，消掉高层目标到低层动作之间的断点。**

- 真正起作用的是 **链路一体化** 而非单点更强：预测模块与全身控制器共享同一路径，减少接口转换处的信息损失。
- 输入侧仍以 **相机图像/多视角观测 + 本体状态与关节序列 + 仿真交互数据** 为主，输出是全身轨迹与低层控制器目标。
- 分类坐标是 **01 运控基座与通用全身跟踪**，读它是为了看通用全身控制的组织方式；量化对比以 [原文 / 项目页](https://beingbeyond.github.io/BumbleBee/) 为准。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-01-motion-base-wbt](../overview/loco-manip-161-category-01-motion-base-wbt.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-01-motion-base-wbt.md](../overview/loco-manip-161-category-01-motion-base-wbt.md)
- 原始 source：[loco_manip_161_survey_028_n028.md](../../sources/papers/loco_manip_161_survey_028_n028.md)

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：了解环境预测与动作生成。

## 参考来源

- [loco_manip_161_survey_028_n028.md](../../sources/papers/loco_manip_161_survey_028_n028.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
