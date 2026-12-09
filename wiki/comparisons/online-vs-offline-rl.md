---
type: comparison
tags: [rl, offline-rl, online-rl, data-efficiency, distribution-shift, locomotion]
status: complete
updated: 2026-12-09
related:
  - ../entities/paper-roman-flow.md
  - ../methods/intentional-updates-streaming-rl.md
  - ../concepts/rl-runner.md
  - ../methods/reinforcement-learning.md
  - ../methods/imitation-learning.md
  - ../concepts/sim2real.md
  - ../comparisons/rl-vs-il.md
  - ../entities/paper-rove-humanoid-vla-intervention.md
  - ../entities/paper-splc.md
  - ../entities/paper-smpc2rl-loco-manipulation.md
  - ../entities/paper-rlinf-user.md
  - ../entities/paper-reform-iclr-2026.md
  - ../overview/sergey-levine-diffusion-expressive-policies.md
sources:
  - ../../sources/personal/rl_runner_types.md
  - ../../sources/papers/smpc2rl_arxiv_2608_12063.md
  - ../../sources/papers/intentional_streaming_rl.md
  - ../../sources/papers/locomotion_rl.md
  - ../../sources/papers/policy_optimization.md
  - ../../sources/papers/rove_arxiv_2606_17011.md
  - ../../sources/papers/splc_arxiv_2607_01925.md
  - ../../sources/papers/rlinf_user_arxiv_2602_07837.md
  - ../../sources/courses/sergey_levine_diffusion_rl_robotics_simons_youtube.md
original:
  - ../../sources/papers/td3-bc-v2-primary-audit.md
  - ../../sources/papers/td3-v3-primary-audit.md
summary: "在线与离线强化学习：数据如何进入训练、如何控制分布偏移、如何验证真机迁移。"
---

# Online RL vs Offline RL｜在线与离线强化学习

## 一句话定义

在线 RL 让训练过程持续或分阶段采集新交互来更新策略；离线 RL 在训练阶段只使用冻结数据集，两者都以累积回报为目标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| OOD | Out-of-Distribution | 分布外样本/未见场景，泛化评测关注点 |
| PPO | Proximal Policy Optimization | 人形/足式 locomotion 中最常用的 on-policy 策略梯度算法 |
| SAC | Soft Actor-Critic | 连续控制常用的 off-policy 最大熵算法 |
| BC | Behavior Cloning | 将状态映射到动作的监督式模仿，易受分布偏移影响 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| IL | Imitation Learning | 从专家演示学习策略，奖励难定义时的主路线 |

## 为什么重要

是否采集新交互决定了能否主动补足训练分布，以及是否必须为采集承担环境算力、复位、人力和硬件风险。这与 on-policy / off-policy 是两个维度：在线 TD3 可以复用历史回放，离线 TD3+BC 则不把评估 rollout 写回训练。

## 核心机制

```mermaid
flowchart LR
  subgraph ON["Online RL (PPO / SAC / TD3)"]
    P1["当前策略 pi"] -->|"主动探索生成 rollout"| E1["环境/仿真器"]
    E1 -->|"新转移纳入训练"| P1
  end
  subgraph OFF["Offline RL (CQL / IQL / ReFORM)"]
    D["固定离线数据集 D<br/>(演示或历史策略)"] -->|"加保守/支撑约束抑 OOD"| P2["离线更新策略"]
    P2 -->|"训练结束后独立评测"| R2["真实环境"]
  end
```

| 维度 | Online RL | Offline RL |
|------|----------|-----------|
| **数据来源** | 策略与环境实时交互生成 | 固定数据集（人类演示 / 旧策略轨迹） |
| **探索** | ✅ 主动探索（exploration） | ❌ 无法探索，只能从已有数据学 |
| **数据效率** | 新交互成本取决于采集与 replay 复用 | 不新增训练交互，但原有数据的采集和清洗仍有成本 |
| **分布偏移** | 可以用新反馈纠正部分偏移；旧回放、训练/部署差异仍存在 | 数据覆盖不足时，OOD 动作缺少反馈 |
| **仿真依赖** | 可用仿真或真机收集；取决于任务与安全预算 | 可用历史数据，不等于无需仿真或真机评估 |
| **性能上限** | 可以主动补采缺失的行为，但受探索、奖励与交互预算限制 | 受覆盖和估值误差限制；不一定低于数据行为策略 |
| **安全性** | 实机采集须约束探索、人工接管与复位 | 训练不引入额外实机探索风险；部署安全须另外验证 |
| **代表算法** | PPO、SAC、TD3 | CQL、IQL、TD3+BC、Decision Transformer、[ReFORM](../entities/paper-reform-iclr-2026.md)（flow + support-by-construction） |

## Online RL

### 工作原理

```
策略 π → 执行动作 → 环境反馈 r,s' → 更新 π → 循环
```

策略自己探索环境，收集数据，不断自我改进。

### 优势

- **可超越数据集**：可以探索并发现初始数据中没有的好行为，但不保证找到
- **可主动补采**：策略可为当前失效工况采新数据，但不消除回放滞后或仿真到实机的偏移

### 劣势

- **仿真器依赖**：真实机器人做 online RL 成本高（磨损、安全风险），通常需要仿真
- **样本效率低**：仿真步数、并行环境数与实际墙钟时间应分开报告
- **探索危险**：早期随机动作可能损坏机器人（真实环境）

### 机器人场景适用性

✅ **最适合**：仿真中训练 locomotion 策略（Isaac Lab、legged\_gym），Sim2Real 后部署

⚠️ **真机在线训练**：应先验证回合终止、动作约束、人工接管和复位，再按预算小范围采集。

**全流式 online（无 replay、每步只消费当前一条转移）** 与「仿真里开几千环境再拼 minibatch」不是同一难度：前者没有批量平均压低梯度噪声，优化器与步长设计更关键。若研究或系统约束落在这一极端，可对照 [Intentional Updates for Streaming RL](../methods/intentional-updates-streaming-rl.md) 的意图步长构造。

## Offline RL

### 工作原理

```
固定数据集 D = {(s,a,r,s')} → 从数据中学策略 → 部署
```

关键挑战：**分布偏移（distributional shift）**——学到的策略可能访问数据集中没有的状态-动作对，没有真实反馈无法纠正。

### 分布偏移问题

```
数据集 D: {(s₁,a₁), (s₂,a₂), ...}  ← 旧策略或人类生成

新策略 π 可能选择: (s_new, a_ood)  ← Out-Of-Distribution
                        ↑
              没有真实 Q 值，bootstrap 误差无法校正
```

常用解决路径不只有惩罚 Q：也可以约束 actor 靠近数据动作，或像 IQL 一样在值函数更新中避免查询未见动作。

### 代表方法

| 方法 | 保守性机制 |
|------|---------|
| **CQL**（Conservative Q-Learning） | 对 OOD 动作的 Q 值加惩罚项 |
| **IQL**（Implicit Q-Learning） | 不显式评估 OOD 动作，用 expectile regression |
| **TD3+BC** | 行为克隆正则项约束策略不偏离数据集 |
| **Decision Transformer** | 条件 sequence model，直接生成动作序列 |
| **[ReFORM](../entities/paper-reform-iclr-2026.md)** | BC flow 有界源刻画 support + reflected 噪声在 support 内最大化 Q（无行为策略距离正则） |

### 机器人场景适用性

✅ **适合**：
- 有大量历史遥操作数据（manipulation / 灵巧手）
- 策略 fine-tuning（先 offline 预训练，再 online 微调）
- 真机采集昂贵且已有代表性历史数据的场景（上线仍需独立安全评估）

❌ **不适合**：
- 关键接触、失效恢复或目标任务在数据中完全缺失
- 不同采集版本的动作单位、时钟或奖励定义无法对齐

## Offline → Online 混合策略

实践中越来越常见的方案：

```
1. Offline 预训练（大量历史数据 → 合理初始策略）
2. Online 微调（在受控条件下补充真实或仿真交互）
```

代表工作：IQL + online fine-tuning、Cal-QL、AGIBOT [LWD](../methods/lwd.md)（车队级 offline-to-online RL，offline 与 online 共用同一个 RL 学习器，把部署中产生的成功/失败/人为干预统一喂回训练）、[ROVE](../entities/paper-rove-humanoid-vla-intervention.md)（人形 VLA：三阶段干预标注 + OVE 状态价值，从次优 MoCap 接管轨迹中提取 advantage-conditioned 策略，arXiv:2606.17011）、[SMPC-to-RL](../entities/paper-smpc2rl-loco-manipulation.md)（仿真 SMPC 专家只负责冷启动，成功率过 ~10% 后撤出，让稀疏 FastTD3 超过教师；Spot/G1 真机，arXiv:2608.12063）。

优点：
- 利用已有数据，减少从零探索的危险
- 有机会覆盖原始数据未出现的状态和动作，但收益需单独评测
- 在真机车队场景下，offline 提供稳定底盘，online 暴露真实部署分布，两段共用一个学习器更易稳定

## TD3+BC 源码运行时序

```mermaid
sequenceDiagram
  participant D as 冻结的 D4RL 数据
  participant T as main.py
  participant U as TD3_BC.train
  participant E as 独立评估环境
  T->>D: 读取数据并计算状态归一化统计量
  loop 每个梯度步
    T->>U: 从固定回放批采样并更新双 critic
    opt 达到延迟更新间隔
      U->>U: 更新 actor（Q 加 BC）和目标网络
    end
    opt 达到评估间隔
      T->>E: 使用训练统计量和当前策略运行若干回合
      E-->>T: 返回归一化得分，不回填训练数据
    end
  end
```

## 工程实践

上线前锁定数据集版本及观测、动作、时间戳和终止语义，按任务／场景／采集会话分割训练与留出集；至少同时保留 BC 和训练后策略的固定场景回放。切换在线阶段时，单列新增交互回合、人工接管／复位次数、成功率与安全违规，区分实际交互步数和学习器梯度步数。不要用训练损失、D4RL 归一化回报或仿真成功率替代真机验收。

### 在人形机器人中的选择依据

| 场景 | 推荐范式 | 原因 |
|------|---------|------|
| 仿真训练 locomotion | Online RL（PPO） | 仿真成本低，需要探索 |
| 真实机器人 fine-tuning | Offline RL + Online | 保守起步，有限探索 |
| Manipulation（遥操作数据） | Offline RL | 高质量演示数据充足 |
| 人形 VLA 部署干预（次优接管） | Offline / 迭代离线 RL + 价值筛选 | 干预含 adaptation 噪声，不宜直接 BC（见 ROVE） |
| 新任务 / 新机体 | Online RL（先仿真） | 没有先验数据 |
| 稀疏奖励全身 loco-manip | Offline→Online（规划器演示冷启动） | 从零摸不到目标；专家须单模态且要按时撤出（见 [SMPC-to-RL](../entities/paper-smpc2rl-loco-manipulation.md)） |
| 低数据预算 | Offline RL | 数据复用效率高 |
| 人群社交导航（奖励难手调） | Offline RL + 偏好学奖励 | 避免真人交互探索；见 [SPLC](../entities/paper-splc.md)（自动准则偏好 → IQL/CQL/TD3BC） |

## 局限

- TD3+BC 正文表 2 是 D4RL v0 仿真结果。例如 Hopper-medium 的 99.5 对 BC 的 30.0 是归一化回报，不代表实机成功率；附录 C.3 的 D4RL v2 对照不能与 v0 表直接比较。
- 固定数据上 IQL 可以优于行为基线，但缺失恢复轨迹时仍不能假设自动学会安全恢复。对生成式动作策略，还需区分单步动作支持与长序列闭环覆盖；两者不能互相替代。
- 本次为原文与源码阅读，没有运行训练、仿真或真机。

## 参考来源

- Levine et al., *Offline Reinforcement Learning: Tutorial, Review, and Perspectives* (2020) — Offline RL 综述
- Kumar et al., *Conservative Q-Learning for Offline Reinforcement Learning* (2020) — CQL 原始论文
- [Kostrikov et al., *Offline Reinforcement Learning with Implicit Q-Learning*](https://arxiv.org/html/2110.06169v1) — IQL 的 expectile 价值更新与优势加权策略提取
- [TD3+BC 原文与源码核对档案](../../sources/papers/td3-bc-v2-primary-audit.md) · [原文 v2](https://arxiv.org/abs/2106.06860v2) · [作者代码](https://github.com/sfujim/TD3_BC)
- [原始 TD3 原文核对档案](../../sources/papers/td3-v3-primary-audit.md)
- AGIBOT Research, *Learning while Deploying: Fleet-Scale Reinforcement Learning for Generalist Robot Policies* (2026) — 车队级 offline-to-online RL
- [sources/papers/lwd.md](../../sources/papers/lwd.md) — LWD 论文 ingest 档案
- [sources/papers/intentional_streaming_rl.md](../../sources/papers/intentional_streaming_rl.md) — 无 replay 流式 RL 的意图更新步长（arXiv:2604.19033）
- [sources/papers/rove_arxiv_2606_17011.md](../../sources/papers/rove_arxiv_2606_17011.md) — ROVE 人形 VLA 干预后训练（arXiv:2606.17011）
- [sources/papers/splc_arxiv_2607_01925.md](../../sources/papers/splc_arxiv_2607_01925.md) — SPLC 人群导航 Offline RL + 自动社交偏好奖励（arXiv:2607.01925）
- [sources/papers/smpc2rl_arxiv_2608_12063.md](../../sources/papers/smpc2rl_arxiv_2608_12063.md) — SMPC 专家冷启动 + 稀疏 FastTD3（arXiv:2608.12063）
- [sources/courses/sergey_levine_diffusion_rl_robotics_simons_youtube.md](../../sources/courses/sergey_levine_diffusion_rl_robotics_simons_youtube.md) — Levine：生成式动作头近期同样抬升 offline / offline-to-online RL

## 关联页面

- [Intentional Updates for Streaming RL](../methods/intentional-updates-streaming-rl.md) — 无 replay、batch=1 时的稳定更新视角
- [RL Runner（训练循环编排）](../concepts/rl-runner.md) — Offline Runner 读固定数据集、不 `env.step`；与 Online 的 on/off-policy 循环对照
- [Reinforcement Learning](../methods/reinforcement-learning.md) — Online RL 的主流算法（PPO、SAC）
- [Imitation Learning](../methods/imitation-learning.md) — Offline RL 与 BC 的边界：IL 不需奖励，Offline RL 需要奖励标注
- [Sim2Real](../concepts/sim2real.md) — Online RL 依赖仿真；Offline RL 可缓解仿真依赖
- [RL vs IL](./rl-vs-il.md) — 三角关系：Online RL / Offline RL / IL 的数据与监督信号对比
- [LWD](../methods/lwd.md) — 车队级 offline-to-online RL 后训练框架的代表
- [robomimic](../entities/robomimic.md) — 固定示范数据上的离线 RL 与 BC 对照框架；其研究提醒验证损失不能代替策略回放，检查点选择应结合环境执行评估
- [ROVE（人形 VLA 干预后训练）](../entities/paper-rove-humanoid-vla-intervention.md) — 次优全身 MoCap 接管轨迹的 OVE + advantage conditioning
- [HIL-HARC（真机在线 RL）](../entities/paper-hil-harc.md) — RLPD + CTDE/HRA；大随机下相对 HIL-SERL 抬升成功率
- [RLinf-USER（真机在线系统）](../entities/paper-rlinf-user.md) — HAL + 全异步 pipeline + 持久 buffer；RSS 2026；开源于 RLinf/RLinf（arXiv:2602.07837）
- [SPLC（人群导航社交偏好 Offline RL）](../entities/paper-splc.md) — 自动准则偏好学奖励后挂 IQL/CQL/TD3BC
- [SMPC-to-RL](../entities/paper-smpc2rl-loco-manipulation.md) — 仿真 SMPC 演示冷启动稀疏 loco-manip；专家过早/过久都有害
- [Data Flywheel](../concepts/data-flywheel.md) — 数据飞轮的"模仿式"与"RL 式"两种范式
- [MobileGym](../entities/mobilegym.md) — 移动 GUI Agent 场景下 GRPO + 数百并行浏览器实例的在线 RL 环境范例（arXiv:2605.26114）
- [WCM](../entities/paper-wcm-world-critic-model.md) — 同一 critic 同时接 on-policy（Flow-SDE / PPO）与 off-policy（RECAP / AWR），说明瓶颈在 critic 表征而非算法族
- [Sergey Levine：表达力更强的连续动作策略](../overview/sergey-levine-diffusion-expressive-policies.md) — 扩散/flow 动作头如何同时服务 IL 与 offline / O2O RL

## 继续阅读

- [TD3](../methods/td3.md)：先了解在线 off-policy 的双 critic、延迟更新和目标平滑，再比较 TD3+BC 的数据与 actor 变化。
- [RoMAN-Flow](../entities/paper-roman-flow.md)：继续看采用条件流生成动作的离线 RL 路线。
