---
type: entity
status: complete
updated: 2026-12-01
project_id: roboharness-rl
arxiv: "2611.32016"
project: https://aim-uofa.github.io/RoboHarness-RL/
code: https://github.com/aim-uofa/RoboHarness-RL
tags: [paper, manipulation, agentic, reinforcement-learning, robotwin, libero, zju]
original:
  - ../../sources/papers/roboharness_rl_arxiv_2611_32016.md
sources:
  - ../../sources/papers/roboharness_rl_arxiv_2611_32016.md
  - ../../sources/sites/roboharness-rl.md
  - ../../sources/repos/roboharness-rl.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/grpo.md
  - ../tasks/manipulation.md
  - ./paper-robo-harness.md
  - ./paper-agentic-roborl.md
  - ./robotwin.md
summary: "RoboHarness-RL 让 Qwen3.5-9B 通过 LiteHarness 的感知、规划和控制工具操作机械臂，先学教师示范，再用多回合仿真交互优化工具策略，不依赖 VLA 或 WAM 执行动作。"
---

# RoboHarness-RL：视觉语言模型操控的智能体强化学习（Agentic Reinforcement Learning for VLM-Based Robot Manipulation）

## 一句话定义

用分层记忆压缩工具交互历史，在教师示范监督微调后，以仿真回合结果继续优化 VLM 的多轮工具调用策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | 决定调用什么工具及其参数 |
| SFT | Supervised Fine-Tuning | 学习教师示范里的工具调用 |
| GRPO | Group Relative Policy Optimization | 同一任务状态组内比较回合回报，更新策略 |
| VLA | Vision-Language-Action | 对比系统可用的学习型执行器，本系统不委托给它 |
| RPC | Remote Procedure Call | 运行时与仿真后端之间的接口 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Liyang Li、Mingyu Liu、Xiaoman Li、Zhiyue Zhao、Jin-Chuan Shi、Canyu Zhao、Haokai Zhang、Jinyuan Tian、Linhao Zhong、Hao Chen、Chunhua Shen |
| 机构 | 浙江大学（CAD&CG 国家重点实验室） |
| 版本 | arXiv:2611.32016v1，2026-11-24 |
| 开放状态 | 官方发布 LiteHarness、训练/评测入口和两套基准检查点；截至 2026-12-01 未核实公开教师轨迹数据 |

## 为什么重要

用工具的视觉语言模型会反复调用成本高的感知与运动工具，遇到错误还可能在同一动作上循环。这项工作对照的是**相同模型与相同工具**补上交互式 RL 后能否改变这些行为，不把增益归给新的规划器或更大的底座。

## 核心原理

1. **LiteHarness。** 感知、几何和运动工具给出结构化回执；最近几轮保留完整信息，较早历史压成摘要，重复失败另作记录，保留有意义的视觉锚点。读工具与改变机器人状态的工具分开记账。
2. **教师示范。** 从成功教师回合重建学生可见的历史、图像与工具接口，在 Qwen3.5-9B 上做 SFT。后续 RL 不再添加教师示范，也没有学习型 VLA 或世界-动作模型代替其选动作。
3. **多轮 RL。** 从相同任务和初始状态采样一组回合，用终结结果和对停滞的区分形成组内优势。把回放重建为逐次模型调用的训练行；逐调用仍使用所属回合的优势。论文还分开限制模型调用和机器人动作，并按训练表现调度任务。

```mermaid
flowchart TD
  t["成功教师轨迹"] --> s["重建学生视角并 SFT"]
  s --> v["Qwen3.5-9B 选择工具"]
  v --> h["LiteHarness 执行感知、规划或运动"]
  h --> m["新观测、回执和分层记忆"]
  m --> v
  h --> e["同初始状态采样一组回合并评估终局"]
  e --> r["按回合计算优势并重建逐调用样本"]
  r --> g["多轮 GRPO 更新"]
  g --> v
```

## 实验与结果

| 范围 | 基座 → SFT → SFT+RL | 口径 |
|---|---|---|
| RoboTwin 2.0 clean | 20.0% → 31.2% → 44.0% | 50 项，每条件 250 个回合；训练用干净场景 |
| RoboTwin 2.0 randomized | 15.6% → 26.4% → 38.0% | 相同工具；随机场景未用于训练 |
| LIBERO-Pro | 1.8% → 57.8% → 73.3% | 800 个 Task/Swap 回合；同初始状态配对比较有 155 个由失败变成功、31 个反向 |
| 重复工具调用 | clean 10.4%→2.8%，randomized 10.9%→2.5%，LIBERO-Pro 9.1%→5.7% | SFT 对比 RL，论文的行为指标，不是平台服务延迟 |

## 结论

在固定 LiteHarness 和底座的仿真配对评估中，多回合 RL 改善工具策略，但不支持把它等同于某个端到端 VLA 的真机效果。

- 在同一任务、同一初始状态比较 SFT 和 RL，另记成功和反向退化。
- 把动作预算、模型调用预算和回合耗时分开报告。
- 将工具失败回执与随后的重试方式纳入评估，避免只看总成功率。
- 保留长程、精密操作失败和 sim-to-real 尚未验证的边界。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant CLI as liteharness CLI
  participant C as coordinator.run_episode
  participant E as EpisodeLoop
  participant N as NativeTurnLoop
  participant P as 模型 Provider
  participant A as 仿真 EnvironmentSession
  CLI->>C: 解析配置并运行 episode
  C->>A: 绑定环境会话与工具运行时
  C->>E: run sessions
  loop 预算内且未终止
    E->>N: 当前观测与预算，经策略会话
    N->>P: 投影上下文并发模型请求
    P-->>N: 工具调用
    N-->>E: 返回待执行动作提议
    E->>A: dispatch_action
    A-->>E: 动作回执及新观测
  end
  E-->>CLI: 记录回合结果
```

入口与方法对应 [固定版本源码归档](../../sources/repos/roboharness-rl.md)。已运行官方 synthetic/scripted CPU 冒烟命令，返回 completed、无基准判定；它检验本地协调器链路，不是上图中 Native/VLM 分支的动态验证，也不复现仿真分数。

## 工程实践

官方 [模型组织页](https://huggingface.co/RoboHarness-RL) 有 RoboTwin 与 LIBERO-Pro 两组任务权重；LIBERO-Pro 的八个 Task/Swap 条件各 100 回合。不要跨基准混用检查点或把仓库许可扩展到第三方依赖。

先运行无模型依赖的冒烟，再用官方任务和种子表评测对应模型。给 [Robot Agent Harness](../methods/robot-agent-harness.md) 记录工具名、耗时、结构化回执、重试与 [操作任务](../tasks/manipulation.md) 的终局判定，并保持基础工具和初始状态固定。仿真 SDK、感知模型与规划后端需独立配置，不把 Linux CPU 冒烟当作完整评测。

## 与其他工作对比

[RoboAgentLab](./paper-roboagentlab.md) 提供 Pi 上的接口与实验记录；RoboHarness-RL 则固定 LiteHarness，比较同底座 SFT 与 RL。

[RoboHarness](./paper-robo-harness.md) 是 2607.18060，编排多个异构学习技能；这里由一个微调 VLM 调用 LiteHarness 基础工具。与 [AgenticRoboRL](./paper-agentic-roborl.md) 的 VLA 辅助控制相比，本工作不需要学习型低层执行器；论文跨系统比较并非同接口同预算消融。

## 局限与风险

- 全部定量结果在仿真；机器人动作预算压不住现实中的接触不确定性，不代表真机可部署。
- RL 从强教师演示初始化，外部教师训练数据不等于公开。
- 精密堆叠和长程任务仍失败，逐任务也存在退化。

## 关联页面

- [GRPO](../methods/grpo.md) · [RoboTwin](./robotwin.md)
- [VLA 纵深 Stage 4](../../roadmap/depth-vla.md)：对照基于底层工具和委托 VLA 的两类执行框架。

## 参考来源

- [论文来源归档](../../sources/papers/roboharness_rl_arxiv_2611_32016.md) · [项目页归档](../../sources/sites/roboharness-rl.md) · [源码归档](../../sources/repos/roboharness-rl.md)

## 推荐继续阅读

- [官方评测指南](https://github.com/aim-uofa/RoboHarness-RL/blob/ad7e1ddad944be8c638bd0715b7edb4e919bde3e/docs/evaluation.md)
