---
type: entity
status: complete
updated: 2026-12-01
project_id: wiser-rl
project: https://baaiy0610.github.io/WISER-RL/
arxiv: "2611.34043"
tags: [paper, manipulation, reinforcement-learning, imitation-learning, hku, hkust, huawei, sustech]
original:
  - ../../sources/papers/wiser_rl_arxiv_2611_34043.md
sources:
  - ../../sources/papers/wiser_rl_arxiv_2611_34043.md
  - ../../sources/sites/wiser-rl.md
related:
  - ../methods/diffusion-policy.md
  - ../methods/ppo.md
  - ../tasks/manipulation.md
  - ./libero-benchmark.md
summary: "WISER-RL 从单条人工示范出发，采集时以动作分歧触发冻结 VLM 接管，训练时降低冲突模仿目标的权重，再用离线 RL 与在线 PPO 固化无需 VLM 的执行策略。"
---

# WISER-RL：从单条示范进行唤醒–睡眠式机器人强化学习（A Wake–Sleep Learning Mechanism for Robot Reinforcement Learning from One Demonstration）

## 一句话定义

以冻结视觉语言模型在学习者卡住时接管采集，再把成功与失败经验用于改进可独立执行的扩散策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 用交互奖赏优化策略 |
| BC | Behavior Cloning | 模仿轨迹中的动作 |
| CAER | Conflict-Aware Experience Reweighting | 降低相似观测下较低效的冲突模仿样本权重 |
| DiT | Diffusion Transformer | 学习并生成动作块 |
| EMA | Exponential Moving Average | 平滑采集期的动作分歧 |
| PPO | Proximal Policy Optimization | 最后一阶段用自主交互精炼 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Kwunhang Wong、Yang Bai、Qingyang Bao、Liudi Yang、Chenzhi Liu、Jiehong Lin、Wei Huang、Lin Li、Ziyuan Liu、Yujie Yang、Gitta Kutyniok、Zhongrui Wang、Xiaojuan Qi |
| 机构 | 香港大学、慕尼黑大学、慕尼黑机器学习中心、弗赖堡大学、香港科技大学、华为海森堡研究中心（慕尼黑）、南方科技大学 |
| 版本 | arXiv:2611.34043v1，2026-11-25 |
| 开放状态 | 截至 2026-12-01，所核对的一手材料未列可验证的官方代码、权重或数据入口 |

## 为什么重要

单示范训练出的策略往往达不到稀疏终点奖励，但把每次动作交给外部模型又会增加推理开销。这里把外部模型放在**经验获取**一侧，目标是让最终策略在评估中完全脱离该模型。

## 核心原理

1. **启动。** 将一条成功人工示范作为冻结 GPT-6-Astra 的上下文，由它补采回合并初始化 DiT。这里的“单示范”仅指人工示范数，不是总训练轨迹数。
2. **Wake。** 同一观测和任务下独立采样候选动作块；用高斯核分歧的 EMA 判定接管。阈值首次被超过时，GPT 基于示范、检索到的经验与实时观测继续同一回合，不是每步向教师查询。
3. **Sleep。** CAER 在成功轨迹间以冻结 CLIP 特征匹配相似观测；若动作方向冲突且完成任务的剩余步数不同，则降低较慢窗口的 BC 权重。合法的成功和失败都用于离线优势引导 RL；这与丢弃安全检查未通过的轨迹不同。
4. **自主精炼。** 使用离线阶段选定策略继续在线 PPO；正式自主评估关闭 GPT 接管和检索。

```mermaid
flowchart TD
  demo["一条人工示范"] --> boot["冻结 GPT 启动采集并初始化 DiT"]
  boot --> wake["DiT 采样候选动作块并评估分歧"]
  wake -->|"首次越阈"| teach["检索经验并由 GPT 接管当前回合"]
  wake -->|"未越阈"| own["当前策略继续执行"]
  teach --> replay["记录合法回放与结果"]
  own --> replay
  replay --> bc["成功窗口用 CAER 加权模仿"]
  replay --> rl["合法成功与失败用于离线 RL"]
  bc --> rl
  rl -->|"继续收集"| wake
  rl --> ppo["自主在线 PPO"]
  ppo --> deploy["关闭 GPT 与检索，独立执行"]
```

## 实验与结果

| 范围 | 作者结果 | 口径 |
|---|---|---|
| LIBERO 选定六项，表 1 | 启动 BC 195/300，GPTDAgger 248/300，加 CAER 260/300，在线 PPO 后 300/300 | 单项各 50 个评测状态；离线为各变体选定检查点；不是整个 LIBERO |
| 真机 SO-101，表 2 | C 形块叠放 5/20→15/20→20/20；香蕉与红椒入篮 6/20→17/20→20/20 | 依次为启动 BC、最佳离线、在线 PPO；GPT 辅助采集成功率另计 |

## 结论

论文说明了少量人工示范如何通过**额外环境交互**换来较强自主策略，不是展示了无交互的单示范泛化。

- 报告人工示范、GPT 辅助回合和在线交互三个独立预算。
- 分开报告辅助采集成功率、最佳离线自主成功率和在线精炼结果。
- 比较相同接管阈值的触发率；阈值从 0.6 升至 0.8 时，token 下滑本身不能证明能力已固化。
- 将真机人工复位和异常干预纳入实验记录。

## 源码运行时序图

**不适用。** 未找到可核验的官方独立实现；上图仅表达论文流程。

## 工程实践

给 [Diffusion Policy](../methods/diffusion-policy.md) 记录观测、候选分歧、接管边界和动作执行窗口；在同一套 [操作任务](../tasks/manipulation.md) 初始状态上分别关停接管和 CAER，比较离线阶段后，再接 [PPO](../methods/ppo.md) 观察增益。

## 与其他工作对比

论文的 RL100 对照不调用 GPT，真机以每项 20 条人工示范启动，再用自身轨迹扩充；WISER-RL 用 1 条人工示范再由 GPT 补采，每项真机任务在启动阶段额外采集 20 条轨迹（图 7），后续仍有策略采集和在线交互；二者起始人力和外部模型成本不同。与始终调用 VLM 的代理相比，WISER-RL 的 VLM 不在最终动作环里。

## 局限与风险

- 真机只测两项任务；操作员承担回合间复位并处理硬件或控制故障。
- 视觉近邻不确保动力学或任务阶段相同；CAER 对中期轨迹只是重加权，不是最优性判据。
- 外部模型可用性、推理预算和采集阶段的复位成本都会影响可复现性。

## 关联页面

- [LIBERO](./libero-benchmark.md)：作为仿真评测来源。
- [具身自进化纵深 Stage 2](../../roadmap/depth-rsi.md)：对照把新交互写回权重的边界。

## 参考来源

- [WISER-RL v1 来源归档](../../sources/papers/wiser_rl_arxiv_2611_34043.md)
- [官方项目页与评测演示归档](../../sources/sites/wiser-rl.md)

## 推荐继续阅读

- [RL-100 原论文](https://arxiv.org/abs/2510.14830)：无外部 GPT 协助的真实交互改进对照。
