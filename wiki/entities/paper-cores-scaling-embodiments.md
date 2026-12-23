---
type: entity
project_id: cores-scaling-embodiments
arxiv: "2612.31577"
project: https://albertboai.com/embodiment-scaling/
status: complete
updated: 2026-12-23
topic: [manipulation, vla]
tags: [paper, cross-embodiment, manipulation, vla, flow-matching, sim2real, scaling-laws, stanford, princeton]
summary: "CORES（arXiv:2612.31577v1）从 50 款真机机械臂拟合统计分布并物理派生 8.6 万个仿真本体、收集 140 万条示范，以显式本体 token 条件化 π0.5 并联合 DROID/MolmoB0T 训练，在 Kinova、xArm7 与 YAM 三台未见真机上实现 71% 平均零样本成功率。"
original:
  - ../../sources/papers/cores-scaling-embodiments-arxiv-2612-31577.md
sources:
  - ../../sources/papers/cores-scaling-embodiments-arxiv-2612-31577.md
  - ../../sources/sites/cores-embodiment-scaling.md
related:
  - ../tasks/manipulation.md
  - ../methods/vla.md
  - ../concepts/embodied-scaling-laws.md
  - ../concepts/sim2real.md
  - ../concepts/flow-matching-embodied-policy.md
  - ../overview/hub-cross-embodiment.md
  - ./paper-pi05-open-world-vla.md
  - ./rax-scaling-online-exploration.md
  - ./paper-molmobot.md
  - ./paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md
  - ./tidybot2.md
  - ./paper-open-x-embodiment.md
  - ./paper-transformer-transformer.md
---

# CORES：Scaling Embodiments for Robot Manipulation

## 一句话定义

**CORES**（*Cross-embOdiment generalization via Robot Embodiment Scaling*）是一个跨本体操作策略训练框架：从真实机械臂集合拟合统计分布并在仿真中物理一致地生成约 **8.6 万个本体、140 万条示范**，再把每个本体的物理与控制参数作为显式条件编码注入 **$\pi_{0.5}$** 骨干与真机数据联合训练，实现面向未见真机机械臂的零样本操作迁移。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CORES | Cross-embOdiment generalization via Robot Embodiment Scaling | 本文框架：通过规模化仿真本体与显式本体条件化实现跨本体操作 |
| VLA | Vision-Language-Action | 视觉-语言-动作基础策略模型，本文基于 $\pi_{0.5}$ 骨干扩展 |
| KDE | Kernel Density Estimation | 核密度估计，用于拟合 50 款真机机械臂连续设计变量的边缘分布 |
| CLR | Centered Log-Ratio | 中心对数比变换，项目页注明用于拟合连杆长度占比分布 |
| DROID | Distributed Robot Interaction Dataset | 本文真机共训数据来源（79K episodes） |
| RAX | Scaling Online Exploration for Robot Agents | 本文对比的智能体代码探索基线（arXiv:2610.22496） |
| LAP | Language-Action Pre-training | 本文对比的语言动作跨本体 VLA 基线（arXiv:2602.10556） |

## 为什么重要

- **补上操作侧“本体数量缩放”的关键实证**：此前 [Embodiment Scaling Laws](https://arxiv.org/abs/2505.05753)（CoRL 2025，同一第一作者 Bo Ai）在腿足运动中验证了增加训练本体数可带来更强零样本泛化，但视觉操作领域仍长期受限于数十个真机本体的稀疏覆盖。CORES 把这一思路推到视觉-语言操作与真机零样本迁移。
- **直面“隐式推断本体”的歧义边界**：少量视觉差异明显的机器人可以靠图像猜本体，但当规模扩大到外观相近、动力学/执行器/控制频率不同的本体（尤其是同一观察对应 5–50 Hz 不同时间步长）时，显式物理参数条件化成为消除控制歧义的关键。
- **避免逐本体归一化阻断零样本**：与 [OpenVLA](./paper-openvla.md) 等按机器人分桶统计归一化的做法不同，CORES 采用全局动作归一化统计量 + 规范模型坐标系相对关节目标 + 动作维度掩码，让未见本体无需采集统计量即可推理。

| 项目 | 内容 |
|---|---|
| 主论文 | *Scaling Embodiments for Robot Manipulation*，arXiv:2612.31577v1（2026-12-18，cs.RO，7 页） |
| 作者 | Bo Ai\*、Shresth Grover\*、Darin Djapri、Etienne Casanova、Marcel Torne、Yixuan Huang、Jiankai Sun、Tom Silver、Anirudha Majumdar、Dhruv Shah、Chelsea Finn |
| 机构 | 斯坦福大学（Stanford University）、普林斯顿大学（Princeton University） |
| 基座模型 | $\pi_{0.5}$（预训练权重初始化，flow matching 动作专家） |
| 训练数据 | ~86K 生成本体（1.4M 仿真示范）+ 0.55M MolmoB0T 仿真轨迹 + 79K DROID 真机轨迹 |
| 开放状态 | 论文与[项目页](https://albertboai.com/embodiment-scaling/)已公开；**代码/权重/数据未发布**（项目页标注 `Code soon`，截至 2026-12-23） |

## 核心原理

### 1. 两阶段本体分布拟合与物理派生

研究对象为 5–7 自由度刚性全驱动旋转关节串联臂 + 夹爪，安装于固定基座或仿 [TidyBot++](./tidybot2.md) 的全向移动底盘。由于真实机器人的几何、质量、力矩与控制器参数高度耦合，独立采样会产生大量物理不一致的本体，而仅有数十款参考臂又无法直接估计数百维联合分布。CORES 将生成拆解为两阶段：

$$
x = g(d, \xi), \qquad (d, \xi) \sim p(d)\,p(\xi \mid d)
$$

1. **统计采样 $(d, \xi)$**：按公开数据集占比（[OXE](./paper-open-x-embodiment.md)、[DROID](./paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md)、BridgeData V2）、通用策略使用情况及开源仿真模型（MuJoCo Menagerie、`robot_descriptions.py`）筛选出 **50 款常见真机机械臂**。
   - 离散变量 $d$（关节构型、偏置布局、轴符号与零位、执行器类型、重力补偿、夹爪型号、控制频率 5/10/15/20/30/50 Hz、固定/移动基座）按经验频率拟合类别分布。
   - 连续变量 $\xi$（相机外参、可达半径/连杆几何、质量密度、力矩裕度、减速比/速度限位、摩擦/阻尼、伺服带宽与阻尼比等）以边缘 KDE 拟合，并通过 **高斯 copula** 保持变量相关性：
     $$z \sim \mathcal{N}(0, \Sigma), \qquad \xi_j = F_j^{-1}\big(\Phi(z_j)\big)$$
   - 其中详细变量子项见[官方项目页归档](../../sources/sites/cores-embodiment-scaling.md)（页面注明对应论文附录，v1 PDF 暂未附附录）。
2. **确定性物理构造 $g(d, \xi)$**：按“几何 → 质量/惯量 → 驱动力矩 → 控制增益”的工程依赖顺序推导。由于更大力矩的执行器自身更重、反过来增加近端关节负载，力矩定型采用**定点迭代求解**；最后按目标带宽与阻尼比为各关节和底盘轴计算伺服增益，并**直接剔除目标响应不可达**的采样本体。

### 2. 显式本体条件化与统一动作空间

CORES 扩展 [$\pi_{0.5}$](./paper-pi05-open-world-vla.md) 骨干，建模条件动作块分布 $\pi_\theta(A_t \mid o_t, \ell, q_t, e)$：

- **本体编码 $e$**：§III-B 指出 $e$ 为每个控制维度包含一个向量（关节位置、轴方向、限位、所驱动质量与惯量、摩擦、力矩限位、伺服增益），并在末尾附加一个机器人级向量（总质量、整体尺寸、控制频率、夹爪开合范围），追加到图像和语言前缀 token 中。（注：摘要与图 2b 图注概括为“single additional token”，§III-B 描述为逐控制维度向量 + 机器人级向量；v1 未给出具体投影维度与 token 排列实现。）
- **动作空间与归一化**：输出规范机器人模型坐标系下相对当前关节状态 $\phi_t$ 的未来 $H$ 步关节位置目标（避免假设逆运动学或任务类型）、归一化夹爪闭合度以及（移动机器人）平面底盘速度。采用**全局归一化统计量**，避免逐本体统计量妨碍零样本迁移。

### 3. 数据采集与 Flow Matching 联合训练

对采样本体先做任务可行性与目标可见性筛选，再由运动规划器求解任务、由本体自身控制器按采样控制频率执行，生成配对本体编码的仿真数据集 $\mathcal{D}_{\text{sim}}$。最终在 $\mathcal{D} = \mathcal{D}_{\text{sim}} \cup \mathcal{D}_{\text{real}}$ 上用 [Flow Matching](../concepts/flow-matching-embodied-policy.md) 联合训练：

$$
A_u = (1 - u)A + u\epsilon, \qquad
\mathcal{L}(\theta) = \mathbb{E}_{(c_t, A)\sim\mathcal{D},\, u,\, \epsilon}\!\left[\left\|v_\theta(A_u, u, c_t) - (\epsilon - A)\right\|_W^2\right]
$$

其中 $c_t = (o_t, \ell, q_t, e)$，掩码矩阵 $W$ 将回归误差限制在该机器人实际具备的动作维度上。

## 流程总览

```mermaid
flowchart TD
    R50["50 款常见真机机械臂<br/>(运动学/惯量/厂商规格/控制器)"] --> FIT["统计分布拟合<br/>离散类别分布 + 连续 KDE & 高斯 Copula"]
    FIT --> SAMP["采样设计变量 (d, ξ)"]
    SAMP --> DER["确定性物理构造 g(d, ξ)<br/>定点迭代力矩定型 + 增益计算 + 可达性剔除"]
    DER --> SIM["~86,000 个生成仿真本体"]
    ENV["实验室 Real-to-Sim 重建<br/>+ MolmoB0T 家庭场景"] --> PLAN["运动规划器求解 + 本体自身控制器执行<br/>(按采样控制频率)"]
    SIM --> PLAN
    PLAN --> DSIM["D_sim: 1.4M 仿真示范<br/>(含本体编码 e)"]
    EXTRA["辅助数据<br/>0.55M MolmoB0T 仿真 + 79K DROID 真机"] --> MIX["混合训练集 D"]
    DSIM --> MIX
    PI["π0.5 预训练骨干"] --> FM["Flow Matching 联合训练<br/>(前缀拼接 e + 全局归一化 + 动作掩码 W)"]
    MIX --> FM
    FM --> EVAL["零样本部署至未见真机<br/>TidyBot++ Kinova / xArm7 / Static YAM"]
```

## 源码运行时序图

**不适用**（截至 2026-12-23）：官方[项目页](https://albertboai.com/embodiment-scaling/)的页头与页脚 `Code` 按钮均标记为 **`Code soon`**（禁用状态），尚未公开 GitHub 仓库、模型权重或仿真数据集下载链接，无可读取的官方训练/推理入口源码。

## 实验与评测

### Q1：真机零样本跨本体迁移（图 1、图 4、项目页 `FACTS.real`）

全量策略从 $\pi_{0.5}$ 初始化，在 1.4M（86K 本体）+ 0.55M [MolmoB0T](./paper-molmobot.md) + 79K DROID 上训练 **320K** 步（batch size **2,048**），直接零样本部署到 3 个训练期从未出现的真机平台：

| 平台与任务 | CORES | RAX | LAP | OmniAct | $\pi_{0.5}$ |
|---|---:|---:|---:|---:|---:|
| TidyBot++ Kinova Gen3（Pick-place） | **68%** | 20% | 12% | 0% | 0% |
| TidyBot++ xArm7（Whole-arm drawer closing） | **74%** | 0% | 0% | 0% | 0% |
| Static YAM（Pick-place） | **72%** | 64% | 16% | 10% | 0% |
| **三项平均（图 1）** | **71%** | 28% | 9% | 3% | 0% |

**基线失效分析（据 §IV-A）：**
- **$\pi_{0.5}$**：受限于窄范围真机形态，无法泛化到未见运动学与底层控制器（三项均 0%）。
- **OmniAct**（并发工作，arXiv:2611.33158）：虽在每台平台专门标定了相机外参（CORES 不需要），但缺少动力学与控制参数条件化；Kinova 上无法到达有效抓取位姿或闭合夹爪，YAM 上频发过早释放掉落，xArm7 上倾斜盘子或推力过大导致失稳。
- **RAX**（[详情](./rax-scaling-online-exploration.md)）：仅在生成仿真本体上探索以对齐评测设定；Kinova 上受深度误差、提前闭合和手臂遮挡影响，xArm7 上因末端轨迹表示无法表达“手肘推抽屉同时平衡盘子”的全身臂协调而结构性失败。

### Q2：显式本体条件化消融（仿真，§IV-B、图 6）

| 任务与分布变化 | 已见本体：CORES vs 无条件 $\pi_{0.5}$ | 未见本体：CORES vs 无条件 $\pi_{0.5}$ |
|---|---|---|
| Open drawer（1,581 本体，变构型/尺寸/动力学/增益） | 81% vs 79% | **61%** vs 46% |
| Pick-and-place（仅随机控制频率 5–50 Hz） | **78%** vs 44% | **77%** vs 38% |

关键观察：当差异无法从视觉/本体状态直接观测（如控制频率 5–50 Hz 改变动作块时间跨度）时，无条件策略即便在**已见频率**上也大幅崩溃（44%），而显式条件化几乎无损迁移到未见频率（78% → 77%）。

### Q3：训练本体数量缩放（仿真，§IV-C、图 8、项目页 `FACTS.scaling`）

**Open drawer（变构型/尺寸/动力学/增益）：**

| 训练本体数 | 49 | 99 | 198 | 395 | 790 | 1,581 |
|---|---:|---:|---:|---:|---:|---:|
| 未见本体成功率 | 10% | 19% | 32% | 38% | 50% | **61%** |
| 已见本体成功率 | 55% | 63% | 70% | 70% | 77% | **82%** |
| 泛化差距（pp） | 45 | 44 | 38 | 32 | 27 | **21** |

*注：论文图 6a 将 1,581 本体的已见成功率标为 81%，§IV-C 与图 8a/项目页标为 82%。*

**Pick-and-place（仅变控制频率 5–50 Hz）：**

| 训练控制频率数 | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 未见频率成功率 | 5% | 34% | 77% | **79%** |
| 已见频率成功率 | 13% | 51% | 78% | **86%** |

## 结论

**CORES 证明在视觉操作中，用统计拟合 + 物理派生的仿真本体把覆盖规模从“数十”推到“数万”，并显式注入物理与控制参数，可以直接换来未见真机机械臂的零样本能力——且在 1,581 本体规模下仍未见饱和。**

1. **物理一致性比盲目随机化更关键**：串联臂几何、惯量、执行器力矩与 PD 增益强耦合；先拟合 50 臂低维统计分布（KDE + 高斯 copula）再用定点迭代物理构造，是避免生成“假机器人”的可复用范式。
2. **外观相近但动力学/频率不同时必须显式条件化**：控制频率从 5 到 50 Hz 的消融（未见 77% vs 38%）说明，仅靠视觉推断本体在跨控制器部署时必然失效。
3. **动作归一化不能依赖目标机统计量**：采用规范坐标系相对关节目标 + 全局归一化 + 动作维度掩码，才能真正做到无需目标机校准数据的零样本切换。
4. **区分“仿真本体缩放”与“真实世界免采集”**：全量模型仍依赖 $\pi_{0.5}$ 预训练先验、79K DROID 真机共训与实验室 real-to-sim 重建；不要误读为纯仿真从零训练即可泛化全场景。
5. **现阶段复现仍需等待代码/数据**：截至 2026-12-23 官方标记 `Code soon`，且 v1 未披露试验次数与超参；工程选型可先借鉴其“统计拟合 + 物理派生 + 显式参数前缀 + 全局归一化”配方，暂不可直接依赖官方 checkpoint。

## 与其他工作对比

| 维度 | CORES（本文） | OmniAct（并发，2611.33158） | LAP（2602.10556） | RAX（2610.22496） | $\pi_{0.5}$（2504.16054） |
|---|---|---|---|---|---|
| 跨本体机制 | 统计拟合+物理派生 86K 本体 + 显式物理/控制 token | 程序化范围随机 + 相机系运动学图 | 语言动作预训练 | 智能体在线探索写控制代码 | 多真机数据隐式推断 |
| 是否需标定相机外参 | 否 | 是（论文对比中逐平台标定） | — | — | 否 |
| 是否建模动力学/控制参数 | 是（质量/惯量/力矩/摩擦/伺服增益/频率） | 否（仅运动学图） | 否 | 依赖末端轨迹表示 | 否 |
| 真机零样本三任务均值 | **71%** | 3% | 9% | 28% | 0% |
| 全臂协调任务（xArm7 肘推抽屉） | **74%** | 0% | 0% | 0%（末端表示局限） | 0% |

与 [Transformer Transformer](./paper-transformer-transformer.md)（共设计与统一轨迹跟踪）互补：后者关注运动条件下的机器人共设计与跟踪，CORES 关注视觉-语言闭环操作策略的跨本体零样本泛化。与 [MolmoB0T](./paper-molmobot.md) 的关系则是**协同复用**：CORES 直接复用了 MolmoB0T 的家庭场景与 0.55M 仿真轨迹，同时把单/少本体扩展到 8.6 万个生成本体。

## 工程实践

- **构建自己的多本体仿真资产时**：不要独立均匀采样连杆长度、质量与 PD 增益；优先参考 CORES 的两阶段法（从目标产品家族统计拟合几何/比例 + 定点迭代计算力矩/执行器质量 + 根据期望带宽/阻尼比反算增益），并过滤响应不可达样本。
- **训练跨频率/跨控制器策略时**：务必把控制频率 $f_c$ 与关键伺服参数（带宽、阻尼、力矩限位）作为显式输入 token，并统一使用全局统计量与相对关节目标，避免把“频率差异”混入视觉外观偏移。
- **部署前核查物理参数来源**：CORES 推理依赖目标机的真实运动学、惯量、摩擦、力矩限位与增益描述；真机接入时需确认这些参数与实测（或系统辨识结果）一致，并配合关节速度/力矩安全限幅。

## 局限与风险

- **形态边界明确**：目前仅覆盖 5–7 DoF 刚性全驱动旋转关节串联臂 + 夹爪（固定或全向移动底盘），未覆盖灵巧手、双臂协调、足式/人形、欠驱动或柔性结构。
- **v1 报告细节缺口**：arXiv v1 仅 7 页且无附录，未报告真机与仿真评测的试验次数与置信区间、模型投影维度、动作块长度 $H$、优化器/学习率、$\mathcal{D}_{\text{sim}}$ 与 $\mathcal{D}_{\text{real}}$ 批次配比，以及 50 款参考机械臂完整清单（项目页画廊展示了部分机型）。
- **物理参数辨识误差未消融**：测试时需输入目标本体的动力学与控制参数；论文未消融参数存在偏差（如摩损、背隙、负载变化）时策略的退化幅度。
- **开源尚未落地**：项目页标注 `Code soon`，截至 2026-12-23 无公开代码、权重或 1.4M 仿真数据，尚无法独立复现。
- **内部表述微差**：论文摘要与图 2b 称本体编码为“single additional token”，§III-B 则描述为“逐控制维度向量 + 机器人级向量”；图 6a 与图 8a 对 1,581 本体已见成功率的报告相差 1 pp（81% vs 82%）。
- **评测任务面仍窄**：真机定量评测聚焦 Pick-place 与 Whole-arm drawer closing 两类任务共 3 组结果，接触密集型装配或长时程多阶段家务尚未验证。

## 关联页面

- [操作任务](../tasks/manipulation.md)
- [视觉-语言-动作模型（VLA）](../methods/vla.md)
- [具身规模法则](../concepts/embodied-scaling-laws.md)
- [Sim2Real](../concepts/sim2real.md)
- [流匹配具身策略](../concepts/flow-matching-embodied-policy.md)
- [跨具身迁移知识链](../overview/hub-cross-embodiment.md)
- [π0.5（Open-World VLA）](./paper-pi05-open-world-vla.md)
- [RAX（Scaling Online Exploration）](./rax-scaling-online-exploration.md)
- [MolmoB0T](./paper-molmobot.md)
- [DROID](./paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md)
- [TidyBot++](./tidybot2.md)
- [Open X-Embodiment](./paper-open-x-embodiment.md)
- [Transformer Transformer](./paper-transformer-transformer.md)
- [跨本体迁移纵深路线](../../roadmap/depth-cross-embodiment.md)

## 参考来源

- [CORES 论文 v1 归档（arXiv:2612.31577）](../../sources/papers/cores-scaling-embodiments-arxiv-2612-31577.md)
- [CORES 官方项目页归档（albertboai.com/embodiment-scaling）](../../sources/sites/cores-embodiment-scaling.md)

## 推荐继续阅读

- [arXiv 原文（2612.31577）](https://arxiv.org/abs/2612.31577)
- [官方项目页与真机零样本视频](https://albertboai.com/embodiment-scaling/)
- [Towards Embodiment Scaling Laws in Robot Locomotion（arXiv:2505.05753）](https://arxiv.org/abs/2505.05753) — 同一第一作者在腿足运动上的前序本体缩放研究
