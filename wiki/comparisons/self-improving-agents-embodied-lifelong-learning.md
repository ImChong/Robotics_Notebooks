---
type: comparison
status: complete
title: 自我改进智能体与具身终身学习
updated: 2026-12-22
tags: [self-improvement, lifelong-learning, robot-learning, reinforcement-learning]
summary: "比较智能体代码、记忆、策略及仿真资产的更新闭环，区分真机交互、想象训练与人类示范。"
related:
  - ../concepts/recursive-self-improvement.md
  - ../concepts/data-flywheel.md
  - ../entities/paper-arcadia.md
  - ../entities/paper-sa-2602-11075-rise-self-improving-robot-policy-with-compositio.md
  - ../entities/paper-rcl-2401-16013-serl-a-software-suite-for-sample-efficient-robot.md
  - ../methods/reinforcement-learning.md
original:
  - ../../sources/papers/dgm_arxiv_2505_22954v3.md
  - ../../sources/papers/agentic-2306-11706_arxiv_2306_11706.md
  - ../../sources/papers/sun_awesome_wm_2602_11075_rise-self-improving-robot-policy-with-co.md
  - ../../sources/papers/rcl_awesome_wam_2401_16013_serl-a-software-suite-for-sample-efficie.md
  - ../../sources/papers/arcadia_arxiv_2512_00076.md
  - ../../sources/sites/alldaynav.md
sources:
  - ../../sources/papers/dgm_arxiv_2505_22954v3.md
  - ../../sources/papers/agentic-2306-11706_arxiv_2306_11706.md
  - ../../sources/papers/sun_awesome_wm_2602_11075_rise-self-improving-robot-policy-with-co.md
  - ../../sources/papers/rcl_awesome_wam_2401_16013_serl-a-software-suite-for-sample-efficie.md
  - ../../sources/sites/alldaynav.md
  - ../../sources/papers/self_improving_agents_embodied_lifelong_learning.md
  - ../../sources/papers/arcadia_arxiv_2512_00076.md
---

# 自我改进智能体与具身终身学习

## 一句话定义

**自我改进闭环**将交互经验或评测反馈用于更新智能体；具身场景还必须处理真实机器人采集、复位、硬件约束和部署验证。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RSI | Recursive Self-Improvement | 系统迭代改进自身的能力 |
| RL | Reinforcement Learning | 从环境反馈优化策略 |
| VLA | Vision-Language-Action | 将视觉、语言和动作关联的模型 |
| CQL | Conservative Q-Learning | 用保守价值估计学习策略的离线 RL 方法 |
| DGM | Darwin Gödel Machine | 以代码修改与经验评测探索智能体改进 |

## 为什么重要

一台导航机器人第二次更快找到门，可能只是检索到了上次拍的门，也可能是策略参数改变了。二者对换楼层或换任务的预期不同，需要分开验证。

## 核心机制

沿一次任务追踪反馈究竟写入哪里。保留模型版本、记忆快照和场景版本，就可以在相同起点拆开测试。

```mermaid
flowchart LR
  F["交互经验 / 评测反馈"] --> B{"更新对象落点"}
  B -->|"外围结构 (DGM / AllDayNav)"| P["代码 / 提示词 / 多模态记忆"]
  B -->|"策略参数 (RoboCat / SERL)"| L["人类示范自采轨迹或真机 RL"]
  B -->|"想象与仿真资产 (RISE / Arcadia)"| W["世界模型 rollout 或场景重建回写"]
  P & L & W --> V["独立评测集 + 旧任务回归防遗忘"]
```

| 工作 | 更新对象与反馈 | 更新过程 | 实验或工程边界 |
|------|----------------|----------|----------------|
| [DGM](https://arxiv.org/abs/2505.22954) | 智能体代码；编程基准反馈 | 档案采样 → 改代码 → 评测 → 扩充档案 | 评测得分是经验验证，非改动有益的形式证明；不是机器人实验证据 |
| [RoboCat](https://arxiv.org/abs/2306.11706) | 通才策略与训练数据；任务轨迹 | 人类示范 → 任务微调 → 自采轨迹 → 通才再训练 | 新任务仍需示范；任务与机器人分布限制结论 |
| [RISE](../entities/paper-sa-2602-11075-rise-self-improving-robot-policy-with-compositio.md) | 机器人策略；世界模型想象轨迹及进度价值 | 动力学预测 → 价值评估 → 想象空间策略更新 → 真机验证 | 想象训练降低交互负担，但模型误差与真实部署差距仍需测量 |
| [SERL](../entities/paper-rcl-2401-16013-serl-a-software-suite-for-sample-efficient-robot.md) | 真机策略；奖励及交互数据 | off-policy RL 与奖励、复位、控制基础设施 | 是样本高效训练工具，不单独构成跨任务终身学习系统 |
| [Arcadia](../entities/paper-arcadia.md) | 场景资产与共享表示；部署反馈 | 采集 → 场景生成 → 共享学习 → sim-from-real 反馈 | 部分代码开放；完整闭环和真机性能须按现有实体页的边界解读 |
| [AllDayNav](https://arxiv.org/abs/2606.10927) | 多模态记忆和导航策略；生成目标与奖励 | 记忆累积 → 自生成指令和目标 → CQL 策略更新 | 项目页接近 100% 指特定仿真场景；截至 2026-12-22 未列实现下载链接 |

## 工程实践

以 RoboCat 表 3 为例，RoboCat-lim 的真机蓝块叠绿块任务从零样本的 0% 到 100 条示范微调的 82%。这组对照衡量的是示范适配。核验自我改进要另看 §5.3 的自采数据和离线再训练，采集期间策略被冻结。


1. **先定义反馈来源。** 成功判定、奖励、人工接管和环境复位都需要工程实现；仅保存数据不产生可靠监督。
2. **选择训练环境。** 真机 RL（SERL）得到直接交互，但要计入硬件、复位和安全成本；RISE 用世界模型生成训练轨迹，需用独立真机试验检查模型偏差。
3. **区分适应和累积。** RoboCat 的新任务需要示范且要再训练；AllDayNav 同时更新记忆和策略；Arcadia 还将场景资产写回。它们改变的系统部件不同。
4. **保留基线和旧任务。** 比较更新前后同条件成功率、轨迹效率、样本及人力成本，并复测旧任务，才能发现遗忘或性能回退；单次新任务提升不能证明无限持续改进。
5. **隔离候选版本。** 借鉴 DGM 的版本档案与独立评测，在仿真、离线日志和受控真机分阶段验证后再部署；编程基准结果不能直接推断机器人安全性。

## 局限

代码基准、已知场景中的重复导航和跨任务操作各自改变了不同变量。AllDayNav 的比较依据作者项目页，五个仿真场景的结果不能代入三个实机环境。SERL 的复位策略还依赖任务近似可逆。两者都需要另测旧任务保持率。

## 关联页面

- [递归自我改进](../concepts/recursive-self-improvement.md)：自我修改与评估的更一般视角。
- [具身数据飞轮](../concepts/data-flywheel.md)：数据采集、训练、部署与反馈。
- [强化学习](../methods/reinforcement-learning.md)：策略、奖励和交互基础。

## 参考来源

各系统的原始记录见 [DGM v3](../../sources/papers/dgm_arxiv_2505_22954v3.md) · [RoboCat v2](../../sources/papers/agentic-2306-11706_arxiv_2306_11706.md) · [RISE v2](../../sources/papers/sun_awesome_wm_2602_11075_rise-self-improving-robot-policy-with-co.md) · [SERL v4](../../sources/papers/rcl_awesome_wam_2401_16013_serl-a-software-suite-for-sample-efficie.md) · [Arcadia v1](../../sources/papers/arcadia_arxiv_2512_00076.md) · [AllDayNav 作者系统说明](../../sources/sites/alldaynav.md)

- [论文组归档：自我改进智能体与具身终身学习](../../sources/papers/self_improving_agents_embodied_lifelong_learning.md)

## 推荐继续阅读

- [Ren 等：Self-Improvements in Modern Agentic Systems](https://arxiv.org/abs/2607.13104)
- [Fang 等：A Comprehensive Survey of Self-Evolving AI Agents](https://arxiv.org/abs/2508.07407)
