---
type: entity
project_id: insync-agentic-robotics
title: "InSync: Aligning System 1 and System 2 in Agentic Robotics via Reinforcement Learning / InSync：用强化学习对齐机器人高层规划与低层执行"
arxiv: "2612.04415"
project: https://insync-robotics.github.io/
code: https://github.com/InSync-robotics/InSync
tags: [paper, agentic-robotics, reinforcement-learning, vision-language-action, world-action-models]
status: complete
updated: 2026-12-05
summary: "用训练期世界状态验证器标记与实际执行不一致的规划轮，给冻结低层策略上方的视觉语言规划器分配细粒度强化学习反馈。"
original:
  - ../../sources/papers/insync_arxiv_2612_04415v1.md
sources:
  - ../../sources/papers/insync_arxiv_2612_04415v1.md
  - ../../sources/sites/insync-robotics.md
  - ../../sources/repos/insync-robotics.md
related:
  - ../methods/agent-planning-feedback.md
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
---

# InSync: Aligning System 1 and System 2 in Agentic Robotics via Reinforcement Learning / InSync：用强化学习对齐机器人高层规划与低层执行

## 一句话定义

先固定负责操作的 System 1，再用仿真状态标记高层 System 2 哪一轮的指令与环境事实冲突，让规划器学会根据执行结果修正下一步。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLM | Vision-Language Model | 以任务、画面和历史为输入的高层规划器 |
| VLA | Vision-Language-Action Model | 把视觉和语言映射为控制动作的低层策略 |
| WAM | World Action Model | 联合表示未来环境与动作的模型；论文用 Cosmos3-Nano-Policy 作为低层执行器 |
| GRPO | Group Relative Policy Optimization | 从同一起始状态的多条轨迹构造组内相对反馈 |
| SFT | Supervised Fine-Tuning | 监督微调；EB-ALFRED 训练从 SFT 初始化 |

## 为什么重要

抓空却继续发出放置指令，或夹爪已持物仍发新抓取，可能不妨碍完整回合最终成功。只用成败训练时，成功回合里的错误轮也可能被一同强化。InSync 将「最终做成没有」和「这轮是否正确理解执行状态」分开作为训练依据。

## 核心机制

- System 2 根据相机画面、目标和历史出一轮语言指令，冻结的 System 1 以符号技能、π₀.₅ 或 Cosmos3-Nano-Policy 执行。对符号技能，候选序列遇到无效动作会中断；对学习策略，每轮是一段低层控制窗口，再用新画面返回规划。
- 规则验证器结合命令先前暗含的状态、夹爪与物体真值、执行后的变化，对不一致轮计数。例如未抓到却命令放置。它不是另一个 VLM 评委。
- 在组内最终奖励中计成功和不一致惩罚，并给成功回合奖励设下限；每轮分享任务结果，额外扣分按该轮引入的违规占比归因，而非平摊到所有轮。相同起点多次采样，舍弃最终奖励完全一样的组，再更新规划器。
- 推理只走规划和执行回路，不依赖验证器或仿真真值；离线算不一致率时仍可用验证器打分。RoboLab 实际奖励也用部分进度、有上限的动作罚项及单独格式罚项。

```mermaid
flowchart LR
  A["任务、画面、执行历史"] --> B["System 2 规划器产生指令"]
  B --> C["冻结的 System 1 执行"]
  C --> D["新画面与状态"]
  D --> A
  B -.-> E["训练期状态验证"]
  D -.-> E
  E --> F["标记引入不一致的轮次"]
  F --> G["结合回合成败计算每轮优势"]
  G --> H["只更新 System 2"]
```

## 评测与对比

| 仿真设定 | 作者报告 | 口径 |
|---|---|---|
| EB-ALFRED，Qwen3.5-4B，官方 300 个验证回合 | GRPO 72.7% 成功 / 7.65% 不一致；仅加回合惩罚 75.7% / 7.85%；轮级归因 83.7% / 2.18% | GiGPO 为 79.7% / 4.92%；不一致分母是已执行动作，不能直接横比 RoboLab |
| EB-ALFRED 收敛 | 匹配 GRPO 最佳成功率和最低不一致率分别约少用 3.9×、4.5× 训练 FLOPs | 两个目标各有基线阈值，不是墙钟速度倍数 |
| RoboLab-120，模糊指令，120 项×3 次，固定 π₀.₅ | Qwen 零样本 13.9%，GRPO 25.6%，InSync 30.3%；InSync 不一致 2.9% | 23 项用于训练，97 项留出，30.3% 为全体；不一致分母是规划决策 |
| RoboLab-120，固定 Cosmos3-Nano-Policy | 单独执行器 20.6%；π₀.₅ 上训出的规划器不重训直接切换为 35.8%（不一致 4.3%）；在 Cosmos3 上训练的版本 40.8% | 零样本迁移与同执行器训练是两个设定，不代表任意执行器都能替换 |
| EB-Habitat 与 LIBERO-PRO | Qwen 的 EB-ALFRED 规划器迁移到 EB-Habitat 为 56.3%，对照 GRPO 43.3%；LIBERO-PRO 中 RoboLab 规划器成功率 27.9%，π₀.₅ 单独使用为 25.4% | 后者成功率差异较小，与更低的不一致率分开读 |

## 工程实践

先在同一场景固定 System 1、相机、任务及规划周期，对比 SFT、仅回合奖励与带轮级校验的三种配方。把步骤合理性、执行失败后是否重规划、最终任务成败分别记录。规则覆盖有限，抽样人工检查时同时找漏判和误判。把系统 2 的语言指令与可执行动作边界定义清楚；物理风险另由独立控制器及安全机制约束。

仓库包含三个仿真分支：EmbodiedBench 的 SFT/RL 和测试、RoboLab 的策略服务器与强化学习、LIBERO-PRO 的零样本评测。作者 HF 组织公开规划器及训练数据条目，运行依赖参见 [源码归档](../../sources/repos/insync-robotics.md)。

## 源码运行时序图

下图对应固定版本的 RoboLab 训练入口，不是 YAM 实机实现。CPU 逻辑冒烟不等同跑通这个训练栈。

```mermaid
sequenceDiagram
  participant T as verl trainer
  participant L as robolab_nextgoal agent loop
  participant P as RoboLab env pool
  participant X as Frozen executor
  participant J as World-state judge
  T->>L: train.sh 启动同一任务的采样组
  L->>P: /claim 与 /reset 取得初始观测
  loop 一个规划轮对应一段低层执行
    L->>L: 生成规划 JSON
    L->>P: /step 提交指令
    P->>X: 查询动作块并推进仿真
    X-->>P: 动作块
    P-->>L: 新画面及结束标志
  end
  L->>P: /close 结束并取评分
  P->>J: 用记录的前后状态核对指令
  J-->>P: 返回规则命中与格式问题
  P-->>L: 回合奖励和各轮扣分
  L-->>T: 轮级输出与归因字段
  T->>T: 补丁分配优势并更新规划器
```

## 局限与风险

RoboLab 验证器被人工抽查的 152 条已标记命令有 144 条确为不一致；这不是在全部命令上的准确率或召回率。选错任务对象等未覆盖问题不会体现在该指标中。仿真真值作为训练信号的有效性，不能外推到受遮挡、漂移或漏检影响的真机传感。作者主页的双臂 YAM 演示中，System 2 不重训，π₀.₅ 却用真实遥操作数据微调；只展示两例，不证明真机成功率或安全性。

## 结论

核心是把高层规划和实际低层执行是否一致当作轮级训练目标。它补充了成功率，但不能代替技能接口定义、闭环状态估计或物理安全验证。

## 关联页面

- [智能体规划与反馈](../methods/agent-planning-feedback.md) · [机器人 Agent Harness](../methods/robot-agent-harness.md) · [具身智能体评测](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [论文全文与证据归档](../../sources/papers/insync_arxiv_2612_04415v1.md)
- [作者站和实机演示核查](../../sources/sites/insync-robotics.md)
- [固定源码、权重和数据归档](../../sources/repos/insync-robotics.md)

## 推荐继续阅读

- [论文 §2.2–2.3、附录 B/C](https://arxiv.org/html/2612.04415v1) · [RoboLab 训练入口与配置](https://github.com/InSync-robotics/InSync/blob/86bd980f89ad73e7619d829e1c7c6e61280e6f56/robolab/TRAINING.md)
