# 人形强化学习运动控制（Humanoid RL Locomotion）

**首屏导读**：

- **为谁**：想用强化学习快速上手人形 locomotion 的人。
- **路径**：Stage 0–5 · RL 基础 → locomotion 概念 → RL + Locomotion 方法 → Sim2Real → 进阶；MPC / WBC + RL 为可选分支。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支。

## 按目标选读

<a id="study-guide"></a>

- **起步**　有 Python 环境即可用 CPU 跑平面样例。读[部分可观测决策](../wiki/concepts/mdp-pomdp.md)，指出仿真真值和策略在本拍实际能读到的量。
- **任务选读**　按[配对协议](#lab-d15)复跑相同指令（T3），先查终止原因，再算速度误差。平面失稳标记只适用于简化模型。有人形策略时另做关节级仿真，混合控制选读 Stage 3。
- **研究复现**　从单帧反馈扩展到历史观测。用 [RSL-RL](../wiki/entities/rsl-rl.md) 固定 PPO 训练步数、奖励和随机扰动，比较两种输入在留出延迟下的跌倒率与推理耗时。
- **带回主线**　向 [M07](motion-control.md#module-m07) 提交权重版本、初态种子、跟踪曲线和一次限幅前后的命令。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>RL 基础准备<br/><em>PPO / SAC 跑通</em>"]
  S1["<b>Stage 1</b><br/>locomotion 概念<br/><em>了解平衡 / 接触切换</em>"]
  S2["<b>Stage 2</b><br/>RL + Locomotion 方法<br/><em>仿真里走起来</em>"]
  S3["<b>Stage 3</b><br/>MPC / WBC + RL<br/><em>和传统控制结合</em>"]
  S4["<b>Stage 4</b><br/>Sim2Real 迁移<br/><em>DR / 延迟处理</em>"]
  S5["<b>Stage 5</b><br/>进阶方向<br/><em>跑酷 / 视觉 / 多平台</em>"]

  S0 --> S1 --> S2 --> S4 --> S5
  S2 -. "可选：混合控制" .-> S3
  S3 --> S4

  classDef stage fill:#142a3a,stroke:#00d4ff,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 目标读者是有编程基础、想快速把 RL 和人形 locomotion 串起来的人
- 不需要从头学完所有控制理论，但 RL 基础和 locomotion 概念必须有
- 准备训练前，先用 [Stage 2 的配对协议](#lab-d15)锁定评测输入。已有策略可以直接复跑留出场景并标明权重来源。
- 最短部署路径是 **Stage 0 → 1 → 2 → 4**；Stage 3 供需要显式规划/约束的混合控制方案选读，运动模仿则接 Stage 5 方向 B。

**和主路线的关系：**
- 本路径是主路线的"快速分支版本"
- 如果你在某个阶段遇到理论卡点，回到 [主路线：运动控制 → 物理智能全栈成长路线](motion-control.md) 查对应章节

---

## Stage 0 RL 基础准备

**如果已经有 RL 基础，可以跳过这个阶段。**

### 前置知识
- Python 熟练
- 深度学习基础（知道 MLP、loss、梯度反向传播是什么）
- 一点概率统计直觉

### 核心问题
- RL 在解决什么问题
- Policy gradient 和 Q-learning 的核心区别是什么
- PPO 为什么是当前最主流的机器人 RL 算法

### 推荐做什么
- 用 Stable-Baselines3 或 Spinning Up 跑一个倒立摆或 HalfCheetah 环境
- 对比 on-policy（PPO）和 off-policy（SAC）的训练曲线

### 推荐读什么
- [马尔可夫与部分可观测决策过程（MDP / POMDP）](../wiki/concepts/mdp-pomdp.md) — 区分仿真器状态与机载传感观测，再判断策略是否需要历史或状态估计。
- [强化学习工程实践：环境、训练、调参与 ROS 2 落地](../wiki/overview/guyueju-rl-engineering-ros2.md) — 在调算法前先自检 step/reset、终止与截断，再对照训练、独立评估和安全接入。

- [Xbotics 第14讲：强化学习入门](../wiki/entities/xbotics-handbook-lecture-14.md) — 以 G1 仿真行走串起策略梯度和 PPO。

- [动手学强化学习（蘑菇书）](../wiki/entities/hands-on-rl-book.md) — 中文：MDP → PPO/SAC 章节 + [hrl.boyuai.com](https://hrl.boyuai.com/chapter) 在线 notebook；配套 [伯禹免费视频课](https://www.boyuai.com/elites/course/xVqhU42F5IDky94x)
- Spinning Up (OpenAI) — Part 1: Key Concepts
- [Reinforcement Learning](../wiki/methods/reinforcement-learning.md)
- [强化学习史（试错学习 / 最优控制 / 时序差分三脉汇合）](../wiki/concepts/reinforcement-learning-history.md) — Sutton & Barto §1.6；读懂谱系有助于区分 RL 与监督学习及 model-based 控制
- [PPO](../wiki/methods/ppo.md) · [SAC](../wiki/methods/sac.md)；原论文逐项对照：[PPO 2017](../wiki/entities/paper-proximal-policy-optimization.md) · [SAC ICML 2018](../wiki/entities/paper-soft-actor-critic.md)
- [Query：机器人任务里 PPO 与 SAC 怎么选](../wiki/queries/ppo-vs-sac-for-robots.md)

### 学完输出什么
- 能解释什么是 MDP、policy、value function、return
- 能在简单环境里用 PPO 训练一个可用的策略

---

## Stage 1 人形 locomotion 概念基础

**不做 model-based control 的人形 RL，也需要懂 locomotion 在解决什么问题。**

### 前置知识
- Stage 0 内容
- 刚体动力学基本直觉（力、力矩、加速度）

### 核心问题
- 人形机器人在 locomotion 时面临的核心挑战是什么
- 为什么平衡、接触切换、高维动作空间是难题
- RL 在 locomotion 里能解决什么问题、不能解决什么

### 推荐做什么
- 读 2-3 篇 recent humanoid RL 论文的 related work / introduction（不用全懂，大概知道大家在解决什么问题）
- 在 Isaac Lab 或 MuJoCo 里跑通一个人形环境；Isaac Gym / legged_gym 主要用于复现依赖旧版本的工作

### 推荐读什么
- [Locomotion](../wiki/tasks/locomotion.md)
- [WBC vs RL](../wiki/comparisons/wbc-vs-rl.md)

### 学完输出什么
- 能解释为什么 RL 适合做 locomotion
- 能在仿真里让一个人形模型站起来走几步

---

## Stage 2 RL + Locomotion 核心方法

### 前置知识
- Stage 0 + Stage 1 内容
- 理解 reward shaping、termination condition、observation space 设计

### 核心问题
- 人形 RL 的 reward 怎么设计（平衡 reward + 前进 reward + 平滑 reward）
- 观测空间怎么构建（关节角、角速度、IMU、接触状态）
- 动作空间是 position、velocity 还是 torque
- 训练不稳定的原因是什么（sparse reward、early termination、exploration）

<a id="lab-d15"></a>

### 先固定评测，再调奖励

**CPU 起步。** 在仓库根目录运行 `python3 examples/roadmap/run.py`。按[共用样例](../examples/roadmap/README.md)的测试种子 10–14 与工况配对，比较解析反馈、由其示范拟合的行为克隆（BC），以及从 BC 初值继续训练的 PPO-Clip。从 `runs/roadmap/summary.json` 对照质心误差、饱和占比和失败原因。这个 5 秒实验中的 PPO 只学平面质心反馈。关节级 PPO 步态和全身动作跟踪需要分别验证。

**冻结策略，换观测。** 复跑[接触辅助状态估计](depth-state-estimation.md#lab-n1)。在 `runs/roadmap/n1/metrics.csv` 选 `controller=ppo`，对齐 `seed` 与 `condition`，按 `estimator` 分组。先数 `fall_proxy`，再比较完整回合的 `estimation_rmse_m_s` 和 `velocity_rmse_m_s`。用同一份 `steps.csv` 核实策略只得到估计状态。更换估计器时不重训策略，避免把输入质量和策略变化混在一起。

**人形 PPO 练习。** 先在独立校准集上试跑，按机型确定可达的前向速度 `v`、偏航角速度 `w`、控制周期、限位和停稳容差，写入配置后冻结。训练、调参与最终评测使用不同的种子。以下给出一份可直接复用的平地仿真协议。

| 项目 | 两套控制器共用的条件 |
|---|---|
| 初态与预算 | 预留 5 个测试种子，每个种子保存一份初态和扰动序列。每套控制器从相同快照分别跑下列 4 组指令，共 20 回合，每回合 30 秒。比较两种学习方法时还要固定训练环境步数和选权重规则。 |
| 指令 | 每回合前 5 秒和最后 5 秒静止。中间 20 秒分别测直行、转向、变速、启停。直行保持 `(v, 0)`，转向保持 `(v/2, w)`，变速在第 15 秒从 `(v/2, 0)` 切到 `(v, 0)`，启停在第 15 秒从 `(v, 0)` 切到零。 |
| 接口与终止 | 固定机器人、地形、接触参数、观测权限、控制周期及关节位置、速度和力矩上限。预先列出触地即判跌倒的部位（如躯干和骨盆）。跌倒、越过硬限位或控制超时立即终止并计入失败。 |
| 结果 | 每回合报有效时长、终止原因、前向速度与偏航角速度的均方根误差、相邻控制周期的力矩变化和停稳时间。误差只算已执行时段，未停稳单列。按指令组联报完成率、跌倒率与误差，保留失败回放。 |

**带回 [M07](motion-control.md#module-m07) 和 [M08](motion-control.md#module-m08)。** 提交冻结配置、全部回合及一条失败复盘。只有完成全程且满足预设跟踪和停稳条件才记成功。两种控制器共用的任务才进入对照，超出任一方能力的指令另列。按[配对报告](depth-embodied-eval.md#lab-d27)给出差值和区间。20 回合仅覆盖 5 个初态，独立训练次数另报。

### 推荐做什么
- 用独立的训练和调参场景在 Isaac Lab 或 MuJoCo Humanoid 中训练 PPO，选定权重后再打开留出评测集
- 对比不同 action space（position / velocity / torque）的训练效果
- 调一调 reward weight 看看对步态的影响

### 推荐读什么

- [MimicDuo](../wiki/entities/paper-mimicduo.md) — 学习解析可微物理与长短窗课程协同；比较热缓存、同协议失败数、全局误差与真机定性证据。
- [DiffTau](../wiki/entities/paper-difftau.md) — 将接触事件发生时刻的导数经 saltation matrix 传递给 actor 和 critic，HalfCheetah 结果不能外推至人形真机。
- "Emergence of Locomotion Behaviours in Rich Environments" (Heess et al., 2017)
- [legged_gym](../wiki/entities/legged-gym.md) 与 [Isaac Lab](../wiki/entities/isaac-lab.md)（实体页 + 官方代码）
- [Isaac Lab 默认环境清单](../wiki/entities/isaac-lab-default-environments.md) — 查足式任务 ID 与起手基线（如 `Isaac-Velocity-Rough-Unitree-Go2-v0`）；复现或解读其配置时须以实际版本源码为准（如 `v2.3.2` 中 Go2 为对称 Actor-Critic、`base_com = None`、关节重置固定默认姿态且父配置摩擦上下界相等未实际随机化），勿混用父类默认值或不同版本文档
- [RSL-RL](../wiki/entities/rsl-rl.md)（ETH RSL × NVIDIA）— legged_gym / Isaac Lab / mjlab 默认后端的那一份 GPU PPO 实现，PPO 与蒸馏共用同一套 runner 抽象；读它才知道训练脚本里几行 runner 配置到底在做什么，可选 BF16 autocast 单次 update 2.39×、显存 −33%；BSD-3-Clause 已开源
- [Reward Design](../wiki/concepts/reward-design.md)
- [Query：locomotion reward 设计指南](../wiki/queries/locomotion-reward-design-guide.md)
- [Query：Humanoid RL Cookbook](../wiki/queries/humanoid-rl-cookbook.md) — 观测/动作空间、超参与训练技巧速查
- [Lagrange](../wiki/entities/paper-lagrange.md) — 用 G1 混合地形和推车实验核对每桶丢样率、显存峰值，以及达到同一学习阈值所需的时间。
- [XSoma：可微世界模型的 G1 粗糙地形速度跟踪](../wiki/entities/paper-xmimic-xsoma-2611-20452.md) — 联合论文中的 locomotion 部分，四卡 H100 训练约 0.77 分钟达 Holosoma 指标；不包含启动/编译与真机部署。
- [FDDC](../wiki/entities/paper-fddc.md) — 把 capture point 改写成支撑足相对、机载可重构的动态 CoM 观测直接进 actor，配人体科学奖励（MoS/TTB/踝→膝 rate）；单腿平衡基准 Perfect 95.6%，八个通用 SOTA（含 SONIC）均 0%，去掉动态 CoM 观测掉 40 pt；G1 无蒸馏部署，宣称开源但入库日无 URL
- [SGS（Success-Guided Sampling）](../wiki/entities/paper-sgs-2610-12465.md) — PPO 外层按配置近期成功率自适应 reset 采样，聚焦策略能力前沿（四足多地形）
- [HuMBLE](../wiki/entities/paper-humble-human-motion-driven-behavior.md) — 人体步态蒸馏为本体感知 + SE(2) 速度指令策略，再双任务 RL 扩展全向可控；Atlas / G1 验证
- [Push the Limit](../wiki/entities/paper-push-the-limit-humanoid-sprinting.md) — 人形高速跑步：因果多头注意力 + 航向方向奖励 + 技能条件 Multi-AMP 解决时序估计、转弯奖励与技能塌缩（CoRL 2026）
- [DexScale](../wiki/entities/paper-dexscale.md) — NVIDIA：解耦仿真采样、GPU 经验缓存与学习器，支持作业运行中热改奖励、任务与扩缩容并明确状态保留边界
- [MOZI 墨子桌面双足](../wiki/entities/mozi-desktop-biped.md) 与 [小小白桌面双足](../wiki/entities/xiaoxiaobai.md) — 低成本开源桌面双足 RL 学习样本：`mozi_rl` 公开 19 关节 MuJoCo 模仿/RL；小小白以 MjLab 训练行走/轮滑并在树莓派运行 ONNX

### 学完输出什么
- 一个平地行走策略和[留出测试报告](#lab-d15)。注明是自行训练还是复用公开权重。
- 保持训练预算不变，只改一项奖励，在调参集检查饱和、跌倒与跟踪误差是否同步改善。

---

## Stage 3 MPC / WBC + RL 组合框架

**本阶段是可选分支：需要显式规划、约束或可预测响应时，比较混合控制与直接策略；并非所有 RL 部署都需要 MPC/WBC。**

### 前置知识
- Stage 2 内容
- 理解 MPC 和 WBC 是什么（不需要能写，但需要懂基本思想）

### 核心问题
- RL 策略和 MPC / WBC 怎么组合
- 常见框架：MPC 给低层 RL 下发命令、RL 调 MPC 参数、或在名义控制器上学习残差；先画清谁输出什么
- 什么时候该用 RL，什么时候该用 MPC

### 推荐做什么
- 对照两种组合：RL 调 MPC 权重（rl-mpc-locomotion）与 MPC 指挥冻结 RL 策略（ReCo），标出训练期/部署期模块及控制量
- 在已有仿真基线上比较直接策略与混合控制的误差、约束违反和整链路延迟；不把四足结果直接外推为人形验证

### 推荐读什么
- [rl-mpc-locomotion](../wiki/entities/rl-mpc-locomotion.md) — 高层 RL 调低层 MPC 权重的四足开源实例；仓库不含真机迁移代码
- [ReCo](../wiki/entities/paper-reco.md) — 策略响应整形与辨识后，由 MPC 联合规划底盘命令和机械臂速度；Go2+机械臂实例
- [Residual Policy Learning](../wiki/methods/residual-policy-learning.md) — 名义控制器 + 学习残差的另一种接口
- [Whole-Body Control](../wiki/concepts/whole-body-control.md)
- [Model Predictive Control (MPC)](../wiki/methods/model-predictive-control.md)
- [Query：什么时候用 WBC、什么时候用 RL](../wiki/queries/when-to-use-wbc-vs-rl.md)

### 学完输出什么
- 能解释 RL 和 MPC / WBC 各自的适用场景
- 能判断一个新问题是适合 RL 解还是 MPC 解

---

## Stage 4 Sim2Real 迁移

- [OpenMotion](../wiki/entities/paper-openmotion.md)：先检查模型、关节名和控制周期，再以任务完成而非直立时长评价；配方复用不等于跨动作同权重泛化。

**仿真里能跑是真机部署的前提，但不是全部。**

### 前置知识
- Stage 2 内容；仅混合控制方案需要先完成 Stage 3
- 理解 Domain Randomization 的原理

### 核心问题
- 为什么 sim2real gap 存在（物理参数不准、执行延迟、传感噪声）
- Domain Randomization 的正确打开方式（随机化哪些参数、范围怎么定）
- 动作延迟怎么处理
- 在线微调什么时候有用、什么时候没用

### 推荐做什么
- 用 [Stage 2 的指令与初态](#lab-d15)先跑未改动的策略，再按[迁移纵深的失败复跑步骤](depth-sim2real.md#lab-d23)检查观测时序。已用于排错的失败样本转入回归集，比较改进效果时另留新测试集。
- 给 Stage 2 训练好的策略加 DR，再零样本迁移到更难的仿真地形
- 调 DR 范围，观察策略鲁棒性变化

### 推荐读什么
- [Sim2Real](../wiki/concepts/sim2real.md)
- [Domain Randomization](../wiki/concepts/domain-randomization.md)
- [System Identification](../wiki/concepts/system-identification.md)
- [Actuator Network](../wiki/methods/actuator-network.md) 与 [Implicit vs Explicit 执行器建模](../wiki/concepts/implicit-explicit-actuator-modeling.md) — 执行器 gap 是 sim2real 的第一大坑
- [RIPPLE：弹性床面上的人形 Sim2Real](../wiki/entities/paper-ripple-elastic-terrain.md) — 对照局部软接触与有状态支撑，分开看仿真刚度扫掠和零样本真机。
- [Fault-Tolerant Locomotion](../wiki/entities/paper-fault-tolerant-locomotion.md) — 执行器功率损失下的非对称 actor–critic + 可学习步态频率；KYON 68 kg 真机平地（未开源）
- [FlashSAC](../wiki/methods/flashsac.md) — scaling 式 off-policy SAC 改进：少更新 + 大模型 + 范数约束，G1 盲行走 sim2real 训练由小时级压到约 20 分钟
- [PACE（足式系统化 Sim2Real）](../wiki/entities/paper-pace-sim2real-legged-robots.md) — chirp 悬空数据辨识紧凑关节动力学参数 + 四项物理能量 reward，无需动力学域随机化即可零样本部署
- [Flexion FUSE](../wiki/entities/flexion-fuse.md) — Real2Sim 场景变体 + 定制 Newton 高吞吐并行 RL + 真机评估与跨本体重训闭环的商业工程管线参考
- [Query：Sim2Real 部署检查清单](../wiki/queries/sim2real-checklist.md)
- [Query：腿式/人形 RL 的 PD 增益设置](../wiki/queries/legged-humanoid-rl-pd-gain-setting.md)

### 学完输出什么
- 一份标明验证层级的实验记录：跨地形属仿真泛化，跨仿真器属 sim2sim；只有真实机器人试验才记为 sim2real
- 对 DR 参数设置的直觉

---

## Stage 5 进阶方向

### 前置知识
- Stage 4 内容

根据研究方向选一个深入：

**方向 A：更复杂的 locomotion / 感知越障**
- 跑、跳、楼梯、崎岖地形；带深度相机/LiDAR 的感知策略
- 关键词：[Extreme Parkour](../wiki/entities/extreme-parkour.md)、[DreamWaQ++](../wiki/entities/dreamwaq-plus.md)、[GaitSpan（从行走到跑步的技能生长）](../wiki/entities/paper-gaitspan-humanoid-locomotion-walking-running.md)、teacher-student
- 独立路线页：[感知越障纵深路线](depth-perceptive-locomotion.md)

**方向 B：模仿学习初始化 / 动作跟踪**

- [LuBan](../wiki/entities/paper-luban-quadruped.md)：对照四足 PPO 初始化与世界模型反传，分别看速度、落地和下蹲误差。
- [TrackerLab SuperMimic](../wiki/entities/trackerlab-supermimic.md) 与 [SuperMimic AMP](../wiki/entities/supermimic-amp-jonnyding.md)：区分 PhysX 指定动作跟踪与 G1 命令式速度、起身训练。


- [StyleWarp](../wiki/entities/paper-stylewarp.md) — 由少量周期步态构造相位对齐、速度可控的运动参考。
- 用 MoCap 数据初始化 RL 策略，或全身动作跟踪
- 关键词：ASE、CALM、[DeepMimic](../wiki/methods/deepmimic.md)、[BeyondMimic](../wiki/methods/beyondmimic.md)、[Sonic](../wiki/entities/nvidia-sonic.md)
- 独立路线页：[模仿学习纵深路线](depth-imitation-learning.md)

**方向 C：视觉 + locomotion**
- 端到端视觉策略
- 关键词：perception、terrain mapping、learning-based navigation

**方向 D：跨形态适配（cross-embodiment）**
- 一个策略迁移到不同机器人形态
- 关键词：domain randomization、meta-learning、multi-task RL
- 选型参考：[Query：跨形态迁移策略](../wiki/queries/cross-embodiment-transfer-strategy.md)

### 推荐读什么
- [SuperMimic Speedrun：单卡 H100 全身跟踪竞速](../wiki/entities/metacircle-supermimic-speedrun.md) — 固定 BONES-SEED、任务与全库回报门槛，分开比较固定预算训练时间和失败动作。
- [MA-BPTT](../wiki/entities/paper-ma-bptt.md) — 将单人形预测动力学复制到团队，跨智能体反传团队回报；对比 MAPPO 与同模型对照，区分协作与底层控制。
- [ReLoco：统一行走、跌倒起身与继续任务](../wiki/entities/paper-reloco-unified-locomotion-fall-recovery.md) — Stage 5 恢复闭环：仿真精炼人体动作 + 姿态条件双头 AMP，以单策略在天工 3.0 恢复行走；明确区分硬件保护事件与有效恢复。
- [BlinkMimic：可微世界模型 + CUDA Graph 的分钟级训练](../wiki/entities/blinkmimic.md) — 对照 SuperMimic/InstantTrack 的仿真训练时间与失败片段清除机制。
- [MimicNow](../wiki/entities/paper-mimicnow.md) — 900 秒已预热训练与单独物理评价；比较尾部失败、初始腿分离及全库与真机口径。
- [FlashMimic](../wiki/entities/paper-flashmimic.md) — 以无模型离策略经验复用和真实刚体仿真提高运动精度；比较 Uni/Strict、根漂移、计时、PD 对齐与独立 Real 权重。
- [NablaPO：基于环境梯度的 G1 跟踪](../wiki/entities/paper-nablapo.md) — 在固定回报门槛下对照 PPO 和世界模型，区分计时边界与真机检查点。
- [NDM Gym：可微状态动力学与训练计时](../wiki/entities/ndm-gym.md) — 在同一仿真管线上比较 SuperTrack / SuperMimic，区分达到回报阈值、单步推理与规划耗时。
- [坍塌地形反应式撤退](../wiki/entities/paper-collapse-retreat-hybrid-terrain.md) — 轮足 Go2W 的混合地形并行 RL 与失支撑恢复。
- [DashFORL](../wiki/entities/paper-dashforl.md) — 截断接触点/框梯度 + 收敛求解 IFT + BatchSHAC 截断批处理，MJX 上以 PPO 1/10–1/20 步数超越其回报（初步结果）。
- 这四个方向各有独立纵深页：见主路线的[可选纵深索引](motion-control.md#depth-optional-index)

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | RL 基础 | [Reinforcement Learning](../wiki/methods/reinforcement-learning.md) |
| Stage 1 | locomotion 概念 | [Locomotion](../wiki/tasks/locomotion.md) |
| Stage 2 | RL + locomotion 方法 | [Reinforcement Learning](../wiki/methods/reinforcement-learning.md) |
| Stage 3 | RL + 控制组合 | [Whole-Body Control](../wiki/concepts/whole-body-control.md) |
| Stage 4 | Sim2Real | [Sim2Real](../wiki/concepts/sim2real.md) |
| Stage 5 | 进阶方向 | [楼梯与障碍 Locomotion](../wiki/tasks/stair-obstacle-perceptive-locomotion.md) · [Loco-Manipulation](../wiki/tasks/loco-manipulation.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [Sim2Real](depth-sim2real.md) — 本路线 Stage 4 的完整展开
  - [感知越障](depth-perceptive-locomotion.md) — 盲走基线之上的外感知
  - [Loco-Manipulation](depth-loco-manipulation.md) — 行走策略接到操作
  - [传统模型控制](depth-classical-control.md) — WBC/MPC 与 RL 的组合与对照
  - [BFM](depth-bfm.md) — 跟踪/技能先验，常作 RL 的运动底座
  - [模型架构](depth-model-architecture.md) — 横切视角：为什么低层高频策略至今仍常是小 MLP

## 参考来源

- [Reinforcement Learning](../wiki/methods/reinforcement-learning.md)
- [Locomotion](../wiki/tasks/locomotion.md)
- [WBC vs RL 对比](../wiki/comparisons/wbc-vs-rl.md)
- [Sim2Real](../wiki/concepts/sim2real.md)
- [四足机器人开源项目技术地图（36 个 GitHub 项目）](../wiki/overview/quadruped-open-source-projects-technology-map.md) — 可复现的四足/轮足 RL 与 MPC 起步项目：[rl-mpc-locomotion](../wiki/entities/rl-mpc-locomotion.md) · [Wheel-Legged-Gym](../wiki/entities/wheel-legged-gym.md)
- [ABS（Agile But Safe）](../wiki/entities/abs-agile-but-safe.md) · [SuperMimic Parkour](../wiki/entities/supermimic-parkour.md) — 安全敏捷与跑酷跟踪的 RL locomotion 实例
- [AMP 官方项目](https://xbpeng.github.io/projects/AMP/) 与 [DeepMimic 官方项目](https://xbpeng.github.io/projects/DeepMimic/) — 运动模仿/风格奖励，归 Stage 5 方向 B，不作为 MPC/WBC 组合的证据
- [rl-mpc-locomotion 官方 README](https://github.com/silvery107/rl-mpc-locomotion) — 高层权重策略与低层 MPC 的实际接口
