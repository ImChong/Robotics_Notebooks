---
type: entity
project_id: sight-rlt
tags: [paper, robot-learning, cityu, sydney, dexmal]
status: complete
updated: 2027-01-02
arxiv: "2612.07033"
code: https://github.com/theSleepyPig/Sight-RLT
project: https://thesleepypig.github.io/Sight-RLT-web/
original:
  - ../../sources/papers/sight-rlt.md
sources:
  - ../../sources/papers/sight-rlt.md
  - ../../sources/repos/sight-rlt.md
  - ../../sources/sites/sight-rlt.md
related:
  - ../methods/reinforcement-learning.md
  - ../tasks/manipulation.md
summary: "从同一个冻结 π0.5 读出全局隐藏特征均值和示范动作监督的局部线索，再通过依赖当前上下文的后融合训练控制器。"
authors:
  - "Zixuan Huang"
  - "Yanxiang Ma"
  - "Jianyuan Guo"
  - "Jiaqi Liu"
  - "Leyang Wang"
  - "Jiahang Bai"
  - "Ze Chen"
  - "Kaixin Liu"
  - "Erjin Zhou"
  - "Chang Xu"
---

# 从冻结视觉语言动作模型提取面向控制的强化学习表征 / Sight-RLT: Control-Oriented RL Tokens from Vision-Language-Action Models

> 署名核对（2027-01-02）：[arXiv:2612.07033v2 作者元数据](https://arxiv.org/abs/2612.07033v2)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

从同一个冻结 π0.5 读出全局隐藏特征均值和示范动作监督的局部线索，再通过依赖当前上下文的后融合训练控制器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RLT | Reinforcement Learning Token | 以自编码重建作为读出对照 |
| TD3 | Twin Delayed Deep Deterministic Policy Gradient | 仓库在线强化学习实现家族 |
| VLA | Vision-Language-Action | 本工作冻结的基础策略 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 香港城市大学、悉尼大学、Dexmal |
| 作者或维护者 | Zixuan Huang、Yanxiang Ma、Jianyuan Guo、Jiaqi Liu、Leyang Wang、Jiahang Bai、Ze Chen、Kaixin Liu、Erjin Zhou、Chang Xu |

## 核心原理

先用有效 token 的通道均值作为无需训练的全局读出，Action-Q 则用动作示范训练视图内注意力，保留夹爪与物体附近的局部几何线索。Actor 与 critics 可根据当前条件决定如何使用各读出，而不是仅以重建原隐藏特征为目标。

```mermaid
flowchart LR
  N0["冻结 π0.5 得到表征与基础动作"] --> N1
  N1["有效 token 均值保留全局变化"] --> N2
  N2["Action-Q 读取局部视觉线索"] --> N3
  N3["在 actor 与 critics 内做后融合"] --> N4
  N4["执行动作块并用环境奖励更新强化学习"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant P0 as run.py 读取任务配方
  participant P1 as evaluate 整理检查点及测试配置
  participant P2 as worker 启动评估模块
  participant P3 as 环境执行动作并写出评测结果
  P0->>P1: 传递配置与固定种子
  P1->>P2: 执行案例
  P2->>P3: 收集结果
```

固定入口：[scripts/run.py](https://github.com/theSleepyPig/Sight-RLT/blob/99b0c81bbfe6b547d1a4be5f75b2bf6a1334865f/scripts/run.py)。

## 工程实践

作者发布 ManiSkill-Fine 训练与评估、示范及检查点；本次只核对公开仿真入口，不把它认作真机复现。

## 评测

论文表 1，ManiSkill-Fine 四任务见过初始化平均成功率 61.84% 对 RLT 的 50.57%，未见初始化 40.52% 对 31.98%，均是仿真。表 3 的三项真机任务平均为 67.8% 和 53.3%，属不同实验，并非上述仿真套件的真机结果。

## 对比与消融

公开代码以相同基础策略、交互预算和评测设置比较读出，不能把差值解读为任意 VLA 或任务都改善。公开数据 1,300 条是四项仿真任务的示范，不是完整真机轨迹。单独评估局部敏感度、RLT 的压缩损失与后融合的贡献。

## 局限与风险

冻结基础模型和任务数据的选取限制了外推；仿真和物理任务不可视为重复试验。

## 结论

把 **执行动作块并用环境奖励更新强化学习** 作为单独验证步骤。

- 对照原文或项目固定条件复现 **冻结 π0.5 得到表征与基础动作**。
- 报告 **在 actor 与 critics 内做后融合** 时保留本页给出的数据与环境边界。
- 区分论文或维护者报告与本次静态核对，不将后者写成运行复现。

## 关联页面

- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)
- [Manipulation](../tasks/manipulation.md)

## 参考来源

- [sight-rlt · papers](../../sources/papers/sight-rlt.md)
- [sight-rlt · repos](../../sources/repos/sight-rlt.md)
- [sight-rlt · sites](../../sources/sites/sight-rlt.md)

## 推荐继续阅读

- [Sight-RLT: Control-Oriented RL Tokens from Vision-Language-Action Models](https://arxiv.org/abs/2612.07033v1)
