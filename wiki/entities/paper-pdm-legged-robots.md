---
type: entity
project_id: pdm-legged-robots
tags: [paper, humanoid, amp, adversarial-imitation, sim2real, hku, engineai]
status: complete
updated: 2026-12-01
arxiv: "2611.37622"
original:
  - ../../sources/papers/pdm_legged_robots_arxiv_2611_37622.md
related:
  - ../methods/amp-reward.md
  - ../tasks/humanoid-locomotion.md
  - ../methods/sim2real-transfer-workflow.md
sources:
  - ../../sources/papers/pdm_legged_robots_arxiv_2611_37622.md
summary: "并行训练跟踪专家与任务策略，用同一仿真器中的随机 rollout 对齐状态分布，部署只保留任务策略。"
---

# PDM：用并行策略分布匹配改进足式机器人对抗模仿

*PDM: Improved Adversarial Imitation Learning for Legged Robots via Parallel-Policy Distribution Matching*

## 一句话定义

并行训练跟踪专家与任务策略，用同一仿真器中的随机 rollout 对齐状态分布，部署只保留任务策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PDM | Parallel-Policy Distribution Matching | 本文并行策略分布匹配框架 |
| AMP | Adversarial Motion Priors | 以动作参考训练判别器的基线 |
| PPO | Proximal Policy Optimization | 分别更新两套 actor–critic |
| MDP | Markov Decision Process | 两支共享动力学但目标和观察不同 |

## 为什么重要

原始重定向动作与机器人物理轨迹可能有易区分的伪差，导致判别器过早饱和。让跟踪专家生成可执行状态而非直接对比运动文件，并用随机探索增加重叠，可改善对抗奖励。

## 核心信息

| 项目 | 内容 |
|---|---|
| 英文标题 | PDM: Improved Adversarial Imitation Learning for Legged Robots via Parallel-Policy Distribution Matching |
| 机构 | 香港大学自适应机器人控制实验室（ArcLab）、众擎机器人 |
| 原文 | [arXiv:2611.37622 v1](https://arxiv.org/abs/2611.37622) / [PDF](https://arxiv.org/pdf/2611.37622v1) |
| 首次提交 | 2026-11-27 |

## 核心原理

1. **双支从头并行（§III、算法 1）：** 每次环境重置按固定概率分配给参考跟踪专家或下游任务。两支共享机器人动力学和动作空间，观察、奖励和 PPO 更新独立。
2. **判别器监督与随机样本（§III–V）：** 对齐三步状态历史，用两个缓冲训练单一判别器；下游支使用分布匹配奖励，实验默认专家权重 βE=0，只优化参考跟踪与正则。随机探索加大状态覆盖但过大噪声损害动作保真。
3. **实体部署（§IV D、VI、VII）：** 采用 IsaacLab、RSL-RL 和域随机化训练；部署只用任务策略、本体感知与任务命令，不附参考动作相位或专家。PM01 23 关节，与仿真的 G1 是不同实验。

## 流程总览

```mermaid
flowchart TD
  A["参考动作"] --> E["跟踪专家与专用 PPO"]
  B["任务命令与奖励"] --> T["下游策略与专用 PPO"]
  C["每次 reset 重新分配共享仿真环境"] --> E
  C --> T
  E --> ET["专家随机 rollout 状态缓冲"]
  T --> TT["下游随机 rollout 状态缓冲"]
  ET --> D["训练同一判别器"]
  TT --> D
  D -->|匹配奖励| T
  D -.->|可选专家奖励，主实验关闭| E
  T --> H["真机只部署下游 actor"]
```

## 源码运行时序图

**不适用**：本次未核实公开的官方实现与可运行入口。流程图依据论文算法 1，不是源码调用图。

## 实验与评测

| 场景 | 作者结果 | 边界 |
|---|---|---|
| 三类仿真人形体、12 个动作片段 | PDM 相对 AMP 在 7/12 片段跟踪误差更低；AMP-Rollout 为 6/12 | 不能理解为 PDM 每项最佳；AMP-Rollout 在部分高动态动作精度更高 |
| 运动仿真，步速 0.5 / 1.0 / 1.5 m/s | 显示窗口机械 CoT：PDM 1.83 / 1.98 / 2.72；AMP 3.74 / 2.66 / 3.03 | 同任务奖励，取 20 秒回合内 5 秒稳态窗口，不是真机能耗 |
| 众擎 PM01 真机 | 同策略翻越 0.40 和 0.56 m 平台；展示行走、跳跃、爬行、扰动恢复、跌倒后起身及前翻 | 真机展示不是统一成功率；非 G1 真机 |

## 与其他工作对比

原 AMP 用重定向参考样本；AMP-Rollout 先单独训练专家再以其采样；PDM 不要求先训完专家，而是并行更新两支。更小的判别 logit 间距只是诊断量，不是通用准确度排名。

## 结论

并行训练跟踪专家与任务策略，用同一仿真器中的随机 rollout 对齐状态分布，部署只保留任务策略。

- 先核对跟踪参考动作与仿真器中的物理执行轨迹。
- 将专家随机噪声作为显式消融，分别报告覆盖、跟踪误差与任务成功。
- 下游接口只依赖部署可取得的信号；真机与模拟结果分开验证。

## 工程实践

作者报告 PM01 策略使用 8,192 环境在单张 RTX 4090 训练，约 20 小时/技能量级；每次重置 1:1 期望分配。不建议从单段真机演示推断跨机型兼容性。

## 局限与风险

每任务单独训练判别器，存在行为模式收缩；并行更新的单次迭代约为单策略的 1.5–2 倍。暂未核实官方训练/部署实现、权重或项目页，不能直接复现实验。

## 关联页面

- [AMP 奖励](../methods/amp-reward.md)
- [人形机器人行走](../tasks/humanoid-locomotion.md)
- [Sim2Real 迁移](../methods/sim2real-transfer-workflow.md)
- [相关纵深路线](../../roadmap/depth-imitation-learning.md)

## 推荐继续阅读

- [Isaac Lab 官方文档](https://isaac-sim.github.io/IsaacLab/)

## 参考来源

- [论文 v1 归档](../../sources/papers/pdm_legged_robots_arxiv_2611_37622.md)
