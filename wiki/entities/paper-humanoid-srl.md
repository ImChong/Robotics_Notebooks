---
type: entity
project_id: humanoid-srl
tags: [paper, humanoid, supernumerary-robotic-limbs, loco-manipulation, reinforcement-learning, trajectory-optimization, diffusion-policy, georgia-tech]
status: complete
updated: 2026-12-10
arxiv: "2610.25628"
venue: "2026 · arXiv"
summary: "Humanoid SRL 研究在人形机器人上集成超冗余机械臂，以模型式轨迹优化生成动态可行运动、训练目标条件强化学习控制器，并将仿真策略零样本迁移至硬件；同时展示基于硬件示范训练的扩散策略用于视觉引导自主执行。"
original: ../../sources/papers/humanoid_srl_arxiv_2610_25628.md
sources:
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md
  - ../../sources/papers/humanoid_srl_arxiv_2610_25628.md
  - ../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/reinforcement-learning.md
  - ../methods/diffusion-motion-generation.md
  - ../overview/embodied-station-2026-11-01-56-papers-technology-map.md
---

# Humanoid SRL

**Humanoid SRL: Augmenting Humanoids with Supernumerary Limbs for Coordinated Loco-Manipulation**（arXiv:2610.25628，Georgia Institute of Technology）研究在人形机器人上增加超冗余机械臂，扩展双臂形态的移动操作能力。

## 一句话定义

通过 **模型式轨迹优化生成动态可行运动 → 目标条件强化学习控制 → 仿真到硬件零样本迁移**，让新增机械臂与人形机器人的全身运动和平衡协调；部分任务另使用从硬件示范训练的扩散策略进行视觉引导自主执行。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SRL | Supernumerary Robotic Limb | 集成在人形平台上的超冗余机械臂 |
| TO | Trajectory Optimization | 生成动态可行运动轨迹 |
| RL | Reinforcement Learning | 学习目标条件的协调控制策略 |

## 为什么重要

- **研究与工程定位：** Humanoid SRL 研究在人形机器人上集成超冗余机械臂，以模型式轨迹优化生成动态可行运动、训练目标条件强化学习控制器，并将仿真策略零样本迁移至硬件；同时展示基于硬件示范训练的扩散策略用于视觉引导自主执行。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 流程总览

```mermaid
flowchart TD
  A["任务规格：末端参考、接触计划、稀疏子目标"] --> B["全身轨迹优化 TO：DDP（Crocoddyl + Pinocchio），含动力学、接触、冲击、关节/力矩限位、摩擦锥约束"]
  B --> C["离线参考库：基座与关节状态、关节力矩、末端运动"]
  C --> D["Learn-to-Teach：特权教师（PPO）与可部署学生同一阶段联合训练，MuJoCo 仿真"]
  D --> D1["按概率 α_mix 混合教师/学生动作采样，共享经验；学生模仿教师（L_IL）"]
  D1 --> E["学生策略：仅用本体感知 + 动作历史 + 任务参考，输出关节位置目标，经 PD 转力矩"]
  E --> F["仿真到硬件零样本部署：Digit + 4 自由度 SRL（颈部或背部安装）"]
  G["硬件上用 RL 学生控制器执行预定义参考，同步记录 RGB-D（躯干与 SRL 相机）、关节状态、参考动作"] --> H["训练扩散策略（DDPM）"]
  F --> G
  H --> I["部署：接收 RGB-D 与本体感知，预测短时程末端参考块 + 夹爪指令 + 控制器选择"]
  I --> J["执行前缀后重规划（滚动时域），插值后交给所选 RL 学生控制器"]
  J --> E
```

图依据：论文 Materials and Methods（TO、Learn-to-Teach、视觉引导自主）/ Fig.7。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 方法概览

| 组件 | 作用 |
|---|---|
| 超冗余机械臂（SRL） | 扩展人形机器人可实现的全身交互、操控和支撑能力 |
| 模型式轨迹优化（TO） | 生成可供控制器学习的动态可行运动 |
| 目标条件强化学习（RL） | 学习新增肢体与原有身体协调的控制策略 |
| 仿真到硬件迁移 | 论文报告控制器从仿真零样本迁移至硬件 |
| 示范学习扩散策略 | 从硬件示范训练，在选定任务上执行视觉引导自主操作 |

## 评测与验证

- 在两种配置下进行定量分析与硬件实验，评估形态增强如何改变可行交互空间。
- 展示新增机械臂与全身运动协同的接触丰富三臂移动操作技能。
- 在选定任务上展示基于硬件示范训练的扩散策略进行视觉引导自主执行。

## 对比与定位

与仅使用人形机器人原生双臂的形态相比，本文通过额外机械臂扩展可行交互空间；重点在新增肢体与行走、平衡、接触操作之间的全身协调。arXiv 摘要未给出可直接引用的定量指标，因此本页不补录未核实的数字。

## 复现信息

- **论文：** [arXiv:2610.25628](https://arxiv.org/abs/2610.25628)，v1 于 2026-10-19 提交。
- **代码 / 数据：** arXiv 摘要未列出官方仓库或数据集链接；本文暂不标注其开源状态为已发布。
- **实验细节边界：** 本页仅记录 arXiv 摘要确认的信息。具体硬件配置、任务指标与控制器细节应以论文全文为准。

## 结论

Humanoid SRL 将机器人形态扩展与全身控制一起研究：新增机械臂提供额外交互能力，模型式轨迹优化和目标条件 RL 负责生成及执行协调运动，并报告仿真零样本迁移到硬件。论文摘要也报告了基于硬件示范训练的视觉引导扩散策略。具体任务指标和硬件细节待全文核对。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [Loco-Manipulation（移动操作）](../tasks/loco-manipulation.md)
- [Reinforcement Learning（强化学习）](../methods/reinforcement-learning.md)
- [Diffusion Motion Generation](../methods/diffusion-motion-generation.md)

## 参考来源

- [Humanoid SRL 来源摘录](../../sources/papers/humanoid_srl_arxiv_2610_25628.md)
- arXiv：<https://arxiv.org/abs/2610.25628>
- [arXiv PDF](https://arxiv.org/pdf/2610.25628)：已通读全文主文与方法：Digit + SRL 硬件、TO、L2T 强化学习、扩散策略视觉引导（Materials and Methods）
- [wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md)
- [wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)

## 继续阅读

- [loco-manipulation](../tasks/loco-manipulation.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [diffusion-motion-generation](../methods/diffusion-motion-generation.md)
