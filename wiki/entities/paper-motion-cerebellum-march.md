---
type: entity
tags: [paper, motion-cerebellum-survey, humanoid, motion-control, tufts]
status: complete
updated: 2026-12-10
arxiv: "2606.10288"
summary: "底座：模型辅助稀疏落脚控制。student 输入是 32×24 深度图、5 步本体感觉历史和速度指令（teacher 另有特权参考轨迹与高度图；依据 arXiv:2606.10288 v1/v2 §4.3、§5，两版一致）；实现上用模型辅助强化学习指导足端放置和身体运动，让策略在复杂地形上减少盲目探索；它把模型知识放进感知落脚控制。"
original: ../../sources/papers/motion_cerebellum_survey_04_march.md
sources:
  - ../../sources/papers/motion_cerebellum_survey_04_march.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
related:
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-01-locomotion-base.md
---

# MARCH

**MARCH** 收录于 [具身智能研究室 · 运动小脑 64 篇长文](https://mp.weixin.qq.com/s/Kx9myecE1Z0eGqOapoqQnA) **第 04/64** 篇，归类为 **A 走路底座**。

## 一句话定义

底座：模型辅助稀疏落脚控制。student 输入是 32×24 深度图、5 步本体感觉历史和速度指令（teacher 另有特权参考轨迹与高度图；依据 arXiv:2606.10288 v1/v2 §4.3、§5，两版一致）；实现上用模型辅助强化学习指导足端放置和身体运动，让策略在复杂地形上减少盲目探索；它把模型知识放进感知落脚控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| RL | Reinforcement Learning | 通过与环境交互学习策略的范式 |
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |

## 为什么重要

- 底座：模型辅助稀疏落脚控制。student 输入是 32×24 深度图、5 步本体感觉历史和速度指令（teacher 另有特权参考轨迹与高度图；依据 arXiv:2606.10288 v1/v2 §4.3、§5，两版一致）；实现上用模型辅助强化学习指导足端放置和身体运动，让策略在复杂地形上减少盲目探索；它把模型知识放进感知落脚控制。
- 运动小脑 64 篇 **#04/64** · 底座：模型辅助稀疏落脚控制。

## 流程总览

```mermaid
flowchart LR
    subgraph REF["步骤1：模型生成参考轨迹"]
        R1["期望速度 v_D + 高度图<br/>安全落脚区域"] --> R2["单积分器模型<br/>随机射击求落脚点与步时 (N=4)"]
        R2 --> R3["Bezier 摆动足轨迹"]
        R2 --> R4["HLIP 模型插值质心轨迹"]
        R3 --> R5["参考 y_ref：足端 / 质心 / 骨盆 / 足姿态 / 上身"]
        R4 --> R5
    end
    subgraph TEA["步骤2：特权 teacher（PPO）"]
        R5 --> T1["teacher：MLP actor-critic<br/>本体感觉历史 + 特权参考"]
        T2["跟踪误差 η = y_sim - y_ref"] --> T3["CLF 启发奖励 r_clf, r_dclf<br/>+ 常规运动奖励"]
        T3 --> T1
    end
    subgraph STU["步骤3：蒸馏 student"]
        T1 -->|"动作监督，负对数似然"| S1["student：CNN 处理深度图<br/>Transformer 融合本体感觉历史<br/>MDN 输出多模态动作"]
        S0["32x24 深度图 + 本体感觉历史 + 速度指令"] --> S1
    end
    S1 --> D["部署：Unitree G1 稀疏落脚"]
```

图依据：论文 §4 Methodology / Fig.2

## 核心机制（归纳）

### 1）策展导读要点

底座：模型辅助稀疏落脚控制。student 输入是 32×24 深度图、5 步本体感觉历史和速度指令（teacher 另有特权参考轨迹与高度图；依据 arXiv:2606.10288 v1/v2 §4.3、§5，两版一致）；实现上用模型辅助强化学习指导足端放置和身体运动，让策略在复杂地形上减少盲目探索；它把模型知识放进感知落脚控制。

### 2）策展导读要点

机构：塔夫茨大学

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 04/64 |
| 分组 | A 走路底座 |
| 机构 | 塔夫茨大学 |
| 论文/项目 | https://arxiv.org/abs/2606.10288（v1 2026-06-09；v2 2026-10-13，student 输入定义两版一致） |

## 结论

**MARCH 的赌注是「模型知识可以替 RL 省掉盲目探索」：在稀疏落脚目标下用模型预测信息指导足端放置，而不是让策略在复杂地形上硬试。**

- 关键机制是三步模型辅助 RL：简化模型生成安全参考轨迹 → CLF 奖励引导的特权 teacher → 蒸馏为只依赖深度图与本体感觉的视觉 student（依据 arXiv:2606.10288 摘要、§4）。
- 适用边界是 **A 走路底座** 这一层的落脚控制，属身体层问题，不替代上层任务规划。
- 本页在策展编译基础上做机制归纳，量化 benchmark、消融与实机指标以 [原文（arXiv:2606.10288）](https://arxiv.org/abs/2606.10288) 为准。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [humanoid-motion-cerebellum-technology-map](../overview/humanoid-motion-cerebellum-technology-map.md)、[motion-cerebellum-category-01-locomotion-base](../overview/motion-cerebellum-category-01-locomotion-base.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 运动小脑条目解决 **身体层** 问题，不替代 VLA/世界模型的任务规划。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [强化学习](../methods/reinforcement-learning.md) — 延伸阅读，了解基于奖励的策略训练。

## 关联页面

- 技术地图：[humanoid-motion-cerebellum-technology-map.md](../overview/humanoid-motion-cerebellum-technology-map.md)
- 分类 hub：[motion-cerebellum-category-01-locomotion-base.md](../overview/motion-cerebellum-category-01-locomotion-base.md)

## 参考来源

- [motion_cerebellum_survey_04_march.md](../../sources/papers/motion_cerebellum_survey_04_march.md)
- [motion_cerebellum_64_catalog.md](../../sources/papers/motion_cerebellum_64_catalog.md)
- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)
- [arXiv PDF](https://arxiv.org/pdf/2606.10288)：已通读方法部分（实验与附录以略读为准）：摘要、§1 引言、§3 Preliminaries、§4 Methodology（参考生成 / 奖励塑形 / 蒸馏）、§5 训练设置、§6 仿真结果略读
- 核对（2026-11-02）：对照 arXiv:2606.10288 v1 与 v2 §4.3/§5，student 输入为 32×24 深度图 + 5 步本体感觉历史 + 速度指令，两版一致；已改正「稀疏落脚目标/模型预测信息」为输入的说法，链接改为不带版本号。

## 推荐继续阅读

- [运动小脑技术地图](../overview/humanoid-motion-cerebellum-technology-map.md)
- [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)
