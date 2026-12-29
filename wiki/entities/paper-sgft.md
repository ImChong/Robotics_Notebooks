---
type: entity
project_id: sgft
arxiv: "2502.02705"
project: https://weirdlabuw.github.io/sgft/
code: https://github.com/WEIRDLabUW/sgft
status: complete
updated: 2026-12-29
tags: [paper, robotics, uw, microsoft]
summary: "冻结仿真价值函数作为势函数，缩短在线真实RL的有效搜索视野，以短模型滚动适应低层动力学错设。"
original:
  - ../../sources/papers/sgft.md
sources:
  - ../../sources/papers/sgft.md
  - ../../sources/sites/sgft.md
  - ../../sources/repos/sgft.md
related:
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/model-based-rl.md
---

# SGFT：仿真价值引导真机微调 / Rapidly Adapting Policies to the Real World via Simulation-Guided Fine-Tuning

## 一句话定义

冻结仿真价值函数作为势函数，缩短在线真实RL的有效搜索视野，以短模型滚动适应低层动力学错设。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| SGFT | Simulation-Guided Fine-Tuning | 仿真引导微调 |
| PBRS | Potential-Based Reward Shaping | 势函数奖励塑形 |
| MPC | Model Predictive Control | 短视野重规划 |

## 为什么重要

不准确的模拟器仍能提供有用的结构先验；将信息辨识、真实适配与闭环策略任务指标分离，可减少昂贵真机交互。

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 华盛顿大学（University of Washington）、微软研究院（Microsoft Research） |
| 作者 | Patrick Yin、Tyler Westenbroek、Simran Bagaria、Kevin Huang、Ching-an Cheng、Andrey Kolobov、Abhishek Gupta |
| 原文 | [arXiv](https://arxiv.org/abs/2502.02705v1) |

## 核心原理与流程总览

将真实奖励改写为 r+γVsim(s′)−Vsim(s)，有限 H 步累积等价于终端价值加真实短期奖励（初始势函数不随候选动作变化）。与无限时域 PBRS 不同，有限 H 主动引入仿真任务结构偏差。Dyna-SGFT 从真实回放状态短分支生成合成数据，用 SAC 优化；MPC-SGFT 使用学习的真实动力学和仿真价值作为短期在线规划终端。定理需要 Vsim 可改进、价值误差和学习动力学误差有界，短 H 才能得到近优界；价值排序错或动作无法实现有效状态转换时会失效。

```mermaid
flowchart TD
    A["仿真训练策略和价值"] --> B["冻结仿真价值作为势函数"]
    C["真实短期交互转移"] --> D["塑形真实奖励"]
    B --> D
    D --> E["短视野模型与策略优化"]
    E --> C
```

## 评测与对比

论文五个 Franka FR3 真机任务包括锤击、桌腿插入、圆盘推动、毛巾和软球推动；5Hz 策略，锤击和推动一小时内达到 100%，插入两小时内达70%（论文学习曲线，非固定新对象泛化）。附录 C先采20条预训练策略真实轨迹，SAC 重置 critic、冻结 Vsim、继续 actor与动力学训练，单真实采样并额外生成5个短分支；实际100%不是所有任务同一数据量下成功。项目页的“<5 min fine-tuning data”与累计壁钟时长不是同口径。

## 结论

**关键是明确从仿真保留什么、真机需要额外修正什么。**

1. 以真实可达状态验证价值排序是否保留。
2. 缩短规划视野降低模型累积误差，但须控制价值偏差。
3. 区分真机采集分钟数、训练壁钟时间、实际成功率分母。

## 工程实践

tdmpc2/train.py 初始化 make_env、TDMPC2、Buffer、Logger 并 OnlineTrainer.train；启用 sgft 时 OnlineTrainer 另建 base_agent 并 load(sgft_checkpoint)，env.step 后用基座 encode/pi/Q 得到当前与下一状态范数匹配的 detached value，加到 reward 后保存 TensorDict；agent.update(buffer) 更新新策略。公开代码的 trainer 初始化未将同一预训练权重自动载入新 agent，基座 checkpoint 供塑形，因此应检查论文初始化与发版脚本差别。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant T as tdmpc2/train.py
    participant O as OnlineTrainer
    participant E as Environment
    participant V as base_agent
    participant A as TDMPC2 agent
    T->>O: initialize and train
    O->>V: load sgft checkpoint
    O->>E: env.step action
    E-->>O: observation and reward
    O->>V: encode pi Q for two states
    V-->>O: detached values
    O->>O: shape reward and append TensorDict
    O->>A: update buffer
```

以固定提交的[源码归档](../../sources/repos/sgft.md)为依据；运行路径为已发布子集，而非论文所有真机实验。

## 局限与风险

官方 MIT 代码只演示 DMC sim-to-sim TD-MPC2；不是论文真实FR3的完整源码，SAC真机版本及具体权重未见发布。代码默认配置 horizon=3；论文 MPC 实验 H=4，不可将配置直接当作复现实验。实际奖励依赖对象姿态或位置，不是从任意原始RGB直接学奖励。

## 关联页面

- [sim2real-transfer-workflow](../methods/sim2real-transfer-workflow.md)
- [model-based-rl](../methods/model-based-rl.md)
- [纵深路线](../../roadmap/depth-sim2real.md)

## 参考来源

- [论文归档](../../sources/papers/sgft.md)
- [项目页归档](../../sources/sites/sgft.md)
- [代码归档](../../sources/repos/sgft.md)

## 推荐继续阅读

- [完整原文与附录](https://arxiv.org/html/2502.02705v1)
