---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2027-01-02
arxiv: "2604.11090"
summary: "仿真训出来的腿足策略一上真机就掉点，根源是仿真与真实动力学有偏差。常见做法是去改策略（域随机化、在线适配），本文反其道：去改仿真器——让仿真更像真机，再在校准后的仿真里训策略就能直接迁移。难点在于「怎么衡量仿真像不像真机」：传统做法要逐时刻对齐轨迹，依赖动捕/特权传感、对时间对齐敏感。本文提出本体感知分布匹配（Proprioceptive Distribution Matching）：把真机与仿真各自跑一段，只看「关节观测 + 动作」的统计分布像不像，无需时间对齐、无需外部传感。用黑盒优化在这个分布距离上辨识仿真参数（或学习 action-delta / 残差执行器模型），不到 5 分钟真机数据就能显著降低漂移，效果可比肩用特权状态对齐的基线。"
original: ../../sources/papers/humanoid_pnb_simulator-adaptation-via-proprioceptive-distribu.md
sources:
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/papers/humanoid_pnb_simulator-adaptation-via-proprioceptive-distribu.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
related:
  - ../overview/paper-notebook-category-10-sim-to-real.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
authors:
  - "Jeremy Dao"
  - "Alan Fern"
---

# Simulator Adaptation for Sim-to-Real Learning of Legged Locomotion via Proprioceptive Distribution Matching

**Simulator Adaptation for Sim-to-Real Learning of Legged Locomotion via Proprioceptive Distribution Matching** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：10_Sim-to-Real），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

> 署名核对（2027-01-02）：[arXiv:2604.11090v1 作者元数据](https://arxiv.org/abs/2604.11090v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

仿真训出来的腿足策略一上真机就掉点，根源是仿真与真实动力学有偏差。常见做法是去改策略（域随机化、在线适配），本文反其道：去改仿真器——让仿真更像真机，再在校准后的仿真里训策略就能直接迁移。难点在于「怎么衡量仿真像不像真机」：传统做法要逐时刻对齐轨迹，依赖动捕/特权传感、对时间对齐敏感。本文提出本体感知分布匹配（Proprioceptive Distribution Matching）：把真机与仿真各自跑一段，只看「关节观测 + 动作」的统计分布像不像，无需时间对齐、无需外部传感。用黑盒优化在这个分布距离上辨识仿真参数（或学习 action-delta / 残差执行器模型），不到 5 分钟真机数据就能显著降低漂移，效果可比肩用特权状态对齐的基线。

## 英文缩写速查

| 缩写 | 全称 | 解释 |
|---|---|---|
| Proprioception | 本体感知 | 机器人自身关节角/角速度/动作等内部观测，无需外部传感 |
| System ID | System Identification | 系统辨识：估计仿真器物理参数使其贴近真机 |
| Action-Delta Model | 动作增量模型 | 学一个对动作的修正量，补偿仿真-真实差异 |
| Residual Actuator Model | 残差执行器模型 | 在理想执行器之上学残差，刻画真实电机非线性 |
| Black-box Optimization | 黑盒优化 | 不需梯度、只看目标函数值的优化（如 CMA-ES 类） |

## 为什么重要

- **「改仿真」是另一条主线**：与「改策略（域随机化）」互补：把仿真校准好，下游可直接用标准 RL，流程更清晰
- **只用本体感知**：不依赖动捕/特权传感，降低系统辨识门槛，更适合现场快速校准
- **分布优于轨迹**：比较分布而非逐帧轨迹，规避时间对齐难题，对噪声/相位差更鲁棒
- **可迁人形**：方法不限四足，「少量本体数据 + 分布匹配」范式可推广到人形 sim-to-real 校准

## 流程总览

```mermaid
flowchart TD
    A["在名义仿真器 M(θ0) 中用 RL 训练策略 π0"]
    B["在真机上执行 π0：采集本体感知轨迹 D_hw（仅关节观测与动作，无需动捕、无需时间对齐）"]
    C["在仿真器中执行 π0：采集 D_sim = D(π0, θ)"]
    A --> B
    A --> C
    subgraph COST["分布匹配代价 C_S2R"]
        F["特征：关节位置 / 关节速度 / 策略动作，按真机统计量归一化到 [-1, 1]"]
        W["逐维 1D Wasserstein 距离取平均，三类特征求和"]
        F --> W
    end
    B --> F
    C --> F
    subgraph MOD["可调的仿真器修改（三选一）"]
        M1["静态仿真参数（摩擦、armature 等）"]
        M2["Action-Delta 模型：策略频率下的残差动作目标"]
        M3["Residual Actuator 模型：仿真频率下的残差力矩"]
    end
    W --> OPT["CMA-ES 黑盒优化：调整 θ 以最小化 C_S2R"]
    MOD -.->|"被优化的参数"| OPT
    OPT -->|"更新后的仿真器 θ1"| RT["在适配后的仿真器中重训策略，得到 π1"]
    RT -.->|"可迭代：重新采集轨迹"| B
```

图依据：论文 §III（问题设定与迭代流程）、§IV-A（Wasserstein 代价）、§IV-B（三类仿真器修改）、§IV-C（CMA-ES 优化）

## 核心机制

1. **分布匹配替代轨迹匹配**：用「本体感知 (观测+动作) 的统计分布」衡量 sim-real 差距，**摆脱时间对齐与特权/外部传感**依赖，工程上更易落地。
2. **黑盒优化的仿真器自适应框架**：在分布距离上统一驱动**参数辨识 / Action-Delta / 残差执行器**三类自适应手段。
3. **极省数据**：**不到 5 分钟**真机数据即可显著降低真机漂移。
4. **可比肩特权基线**：在仅用本体感知的前提下，效果接近用「特权状态对齐」的方法；并成功适配**双腿站立行走**等高难行为。

方法拆解（深读笔记小节）：A. 核心思想：分布匹配，而非轨迹匹配；B. 三种仿真器自适应手段；C. 黑盒优化闭环。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 解决什么问题

- **现象**：仿真训练的腿足策略在硬件上常**性能下降**，因为仿真与真实**动力学不一致**（摩擦、电机、延迟等）。 - **两条路线**：① 改**策略**（域随机化让策略变鲁棒 / 在线适配）；② 改**仿真器**（系统辨识让仿真更准）。本文走**第二条**：校准仿真器后，标准 RL 训出的策略可直接迁移。 - **传统系统辨识的痛点**：多数方法靠**逐时刻轨迹对齐**来比较仿真与真机，需要**精确时间对齐**和**特权/外部传感（动捕等）**，工程上昂贵且脆弱。

**目标**：找一种**只用机载本体感知、少量真机数据、无需时间对齐**的方式，衡量并缩小仿真-真实差距。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 10_Sim-to-Real |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/Simulator_Adaptation_via_Proprioceptive_Distribution_Matching/Simulator_Adaptation_via_Proprioceptive_Distribution_Matching.html> |
| arXiv | <https://arxiv.org/abs/2604.11090> |
| 机构 | Jeremy Dao、Alan Fern（Oregon State University，腿足运动学习方向） |
| 发表 | 2026-04-13（arXiv v1） |
| 项目主页 | 暂未公开 |
| 源码 | 暂未开源（截至记录日未检索到官方仓库） |
| 笔记阅读日期 | 2026-06-26 |

## 实验与评测

- 本页是深读笔记的摘要，没有搬运原文的量化结果；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**这篇走的是「改仿真器」而非「改策略」那条路，真正的解锁点是把相似性度量从逐时刻轨迹换成本体感知的统计分布，从而甩掉时间对齐与动捕/特权传感这两个工程负担。**

- 关键机制是分布匹配：只比较「关节观测 + 动作」的统计分布，再用黑盒优化在这个距离上统一驱动参数辨识、action-delta、残差执行器三类自适应手段。
- 最有说服力的数字是数据量：**不到 5 分钟**真机数据即可显著降低漂移，效果可比肩用特权状态对齐的基线——这决定了它能不能当作现场快速校准来用。
- 校准完成后下游可直接跑标准 RL，流程比域随机化 / 在线适配更清晰；代价是所有 sim-real 差异都必须能被那三类手段表达出来。
- 适用边界与推广：本页验证在腿足运动（含双腿站立行走这类高难行为），方法本身不限四足，「少量本体数据 + 分布匹配」的范式可推广到人形 sim-to-real 校准。
- 落地状态需注意：截至记录日无项目主页、未检索到官方仓库，短期内只能按论文自行复现。

## 与其他工作对比

- 与 [paper-notebook-category-10-sim-to-real](../overview/paper-notebook-category-10-sim-to-real.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md)、[freedof-sim2real-44-papers-technology-map](../overview/freedof-sim2real-44-papers-technology-map.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [腿足运动控制](../tasks/locomotion.md) — 延伸阅读，对照腿足移动任务。

## 关联页面

- 分类父节点：[paper-notebook-category-10-sim-to-real](../overview/paper-notebook-category-10-sim-to-real.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_simulator-adaptation-via-proprioceptive-distribu.md](../../sources/papers/humanoid_pnb_simulator-adaptation-via-proprioceptive-distribu.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/Simulator_Adaptation_via_Proprioceptive_Distribution_Matching/Simulator_Adaptation_via_Proprioceptive_Distribution_Matching.html>
- 论文：<https://arxiv.org/abs/2604.11090>
- [arXiv PDF](https://arxiv.org/pdf/2604.11090)：已通读方法部分（实验与附录以略读为准）：§III 问题设定、§IV 分布式 sim-to-real 方法（A 代价函数、B 仿真器修改、C 优化）
- [freedof_sim2real_44_catalog](../../sources/papers/freedof_sim2real_44_catalog.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)

## 推荐继续阅读

- [机器人论文阅读笔记：Simulator Adaptation for Sim-to-Real Learning of Legged Locomotion via Proprioceptive Distribution Matching](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/Simulator_Adaptation_via_Proprioceptive_Distribution_Matching/Simulator_Adaptation_via_Proprioceptive_Distribution_Matching.html)
