---
type: query
tags: [humanoid, loco-manipulation, benchmark, evaluation, whole-body-control, sim2real, sim2sim]
status: complete
updated: 2026-11-30
summary: "从全身控制、分层接口、视觉移动操作、综合任务泛化和长程接触五个视角对比十个人形移动操作基准，给出 G1 策略 Sim2Sim 复现门槛、统一评测协议和选型决策树。"
original:
  - ../../sources/papers/locomanilab_arxiv_2610_30876.md
  - ../../sources/papers/simple_arxiv_2606_08278.md
  - ../../sources/papers/fetchman_arxiv_2608_17027.md
  - ../../sources/repos/humanoid-bench.md
sources:
  - ../../sources/papers/locomanilab_arxiv_2610_30876.md
  - ../../sources/sites/locomanilab-project.md
  - ../../sources/papers/simple_arxiv_2606_08278.md
  - ../../sources/repos/simple_usc_psi.md
  - ../../sources/papers/zero_hlm_arxiv_2610_35075.md
  - ../../sources/sites/zero-hlm.md
  - ../../sources/papers/humanoidmimicgen_arxiv_2605_27724.md
  - ../../sources/repos/humanoid-bench.md
  - ../../sources/papers/loco_manip_161_survey_077_skillblender.md
  - ../../sources/papers/humanoidarena_reading_arxiv_2606_17833_ha1.md
  - ../../sources/repos/humanoidarena.md
  - ../../sources/papers/bigym2_arxiv_2610_07594.md
  - ../../sources/repos/bigym2.md
  - ../../sources/papers/fetchman_arxiv_2608_17027.md
  - ../../sources/repos/fetchman.md
  - ../../sources/papers/fiatlux_arxiv_2609_38216.md
  - ../../sources/repos/fiatlux.md
related:
  - ../tasks/loco-manipulation.md
  - ../entities/paper-locomanilab.md
  - ../entities/paper-loco-manip-161-075-simple.md
  - ../entities/paper-zero-hlm.md
  - ../entities/paper-humanoidmimicgen.md
  - ../entities/humanoid-bench.md
  - ../entities/paper-loco-manip-161-077-skillblender.md
  - ../entities/paper-humanoidarena.md
  - ../entities/paper-bigym2-humanoid-household-benchmark.md
  - ../entities/paper-fetchman.md
  - ../entities/paper-fiatlux.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../overview/hub-embodied-eval-benchmark.md
---

# Query：人形机器人 Loco-Manipulation Benchmark 全景与选型指南 | Humanoid Loco-Manipulation Benchmark Selection

> **Query 产物**：本页由以下问题触发：「人形机器人有哪些 Loco-Manipulation Benchmark？如何按评测目标和开源可复现性选择，尤其是为在线 Sim2Sim 平台引入一个全身移动操作策略？」
> 综合来源：[移动操作任务](../tasks/loco-manipulation.md)、[LocoManiLab](../entities/paper-locomanilab.md)、[SIMPLE](../entities/paper-loco-manip-161-075-simple.md)、[SkillBlender](../entities/paper-loco-manip-161-077-skillblender.md)、[HumanoidBench](../entities/humanoid-bench.md)、[HumanoidArena](../entities/paper-humanoidarena.md)、[FetchMan](../entities/paper-fetchman.md) 等十个既有实体。此处是知识库横向综合，不是重新通读全部论文或实跑榜单；original 指向已有通读归档，其他资料的核对边界沿用对应实体页。资料截点：2026-11-30。

## 一句话定义

移动操作基准不能只评行走或固定站姿抓取：应明确腿足平衡、物体交互、全身协调和任务完成的共同约束，并区分底层控制能力、高层策略能力、数据泛化与端到端任务成功。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WBC | Whole-Body Control | 全身控制，协调腿、躯干、上肢 |
| RL | Reinforcement Learning | 强化学习 |
| IL | Imitation Learning | 模仿学习 |
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| WAM | World-Action Model | 世界动作模型 |
| GMT | General Motion Tracker | 通用运动跟踪器 |
| SR | Success Rate | 任务成功率 |
| OOD | Out-of-Distribution | 分布外任务或场景 |
| DR | Domain Randomization | 域随机化 |
| PD | Proportional-Derivative | 关节低层比例微分控制 |

## 核心结论：先选评测层，再选基准

- 全身 RL 和跨机体技能复用：SkillBench；通用高维 RL 对照：HumanoidBench。
- 分层策略和运动跟踪器的接口：HumanoidArena；视觉行走抓取的可归因评估：FetchMan-Bench。
- 统一策略、控制器、任务与场景比较：LocoManiLab；视觉策略和仿真到真机排序：SIMPLE。
- 示范数据生成：HumanoidMimicGen；不用真机示范的 sim-to-real：Zero-HLM-Bench。
- 家庭操作与多类策略的统一接口：BiGym 2.0；长程攀爬和易碎物接触：Fiatlux。

这不是学界统一分类，也不是性能排名。一个基准可以跨多个层级；选择取决于实际待验证的控制接口和任务。

## 十个代表性 Benchmark 横向对比

| 基准与详情 | 规模与任务 | 平台及被测对象 | 开放与复现边界 |
|---|---|---|---|
| [SkillBench / SkillBlender（2025）](../entities/paper-loco-manip-161-077-skillblender.md) | 3 机体、4 基础技能、8 移动操作任务 | H1、G1、H1-2；分层 RL 技能混合，状态或视觉观测 | [官方代码](https://github.com/Humanoid-SkillBlender/SkillBlender) 与 checkpoint 已发布；官方明确 Sim2Sim/Sim2Real 入口针对基础技能，不能推定组合任务可直接部署 |
| [HumanoidBench（2024）](../entities/humanoid-bench.md) | 12 运动 + 15 全身操作任务（论文口径） | MuJoCo；默认 H1 + 双 Shadow Hand，另有 G1、Digit；PPO/SAC/Dreamer/TD-MPC2 等 | 代码、训练曲线、底层 reach 权重；不等于每项任务均有成功策略，主要基线为状态驱动 |
| [HumanoidArena（2026）](../entities/paper-humanoidarena.md) | 7 项腿足关键 HOI/HSI，视觉/语义/执行扰动 | Isaac Lab G1；40D 中间全身动作、TWIST2 与 SONIC | 代码、数据、模型已公开；多相机数据待发布；更换 GMT 必须重测 |
| [FetchMan-Bench（2026）](../entities/paper-fetchman.md) | 近距操作与远距行走抓取；发布版 bowls 100、all 450 固定初态 | G1、SONIC；视觉策略 BC 与 Flow-GRPO | 仿真代码、数据、四组权重；代码及权重许可未核实，发布版和论文表 1 不同协议 |
| [LocoManiLab（2026）](../entities/paper-locomanilab.md) | 234 任务定义：102 原子 + 132 组合，13 场景实例 | MuJoCo G1；12 种策略、5 种 WBC，非完整 12×5 全组合实验 | 代码、数据、部分策略/控制器权重；三项匹配 sim/real 任务只支持有限排序结论 |
| [SIMPLE（2026）](../entities/paper-loco-manip-161-075-simple.md) | v2 多任务评测 16 项；官网与 v2 §3.2 另称 60；50 场景、1000+ 物体 | MuJoCo 物理 + Isaac Sim 渲染；VLA/WAM/IL，L0/L1/L2 扰动 | 代码、数据、部分 checkpoint；2026-11-11 发布的 17 任务数据与论文 benchmark 非同一集合 |
| [HumanoidMimicGen（2026）](../entities/paper-humanoidmimicgen.md) | G1 九任务；每任务一条 VR 示范合成千条成功轨迹 | RL 下肢 + 上肢关节控制，全身 IK 与规划，GR00T N1.6 | 官方项目提供代码链接；既有实体记录仓库访问未核实，不保证可运行权重 |
| [Zero-HLM-Bench（2026）](../entities/paper-zero-hlm.md) | 3 任务环境、9 技能阶段；香蕉取放、低位搬帽、搬篮与脚关柜门 | G1 + SONIC、GR00T N1.7；场景重建及无真机操作示范训练 | [官方项目页](https://young-bit.github.io/zero-hlm/) 与论文；代码与数据开放状态仍需核查 |
| [BiGym 2.0（2026）](../entities/paper-bigym2-humanoid-household-benchmark.md) | 20 家庭任务，每项 60 示范；论文主对比 9 项 | MuJoCo G1、冻结 GR00T-WBC；IL、VLA、RL、编码智能体 | 环境代码、示范、智能体回合公开；WBC 权重另有许可证，智能体代码与成功 checkpoint 不等价 |
| [Fiatlux（2026）](../entities/paper-fiatlux.md) | 12 子任务：搬梯、上下梯、换灯、处置 | Isaac Lab G1；接触切换、物品完整性、长程进度 | 代码与资产公开；8 个非攀爬子任务有成功示范，4 个攀爬子任务仍未解决；不是可直接演示的完整成功策略 |

### SkillBench 的八项任务

根据 [SkillBlender 官方项目页](https://psi-lab.ai/SkillBlender-web/) 与 [arXiv:2506.09366](https://arxiv.org/abs/2506.09366)，任务依次包括：

| 任务 | 适合观察的能力（本页归纳） |
|---|---|
| FarReach | 远距到达与全身姿态调整 |
| ButtonPress | 接近目标与末端定位 |
| CabinetClose | 持续接触与关门 |
| FootballShoot | 踢击与单腿平衡 |
| BoxPush | 接触力与移动协调 |
| PackageLift | 双臂举物及载荷下姿态 |
| BoxTransfer | 物体转移、移动和交接 |
| PackageCarry | 持物行走、载荷扰动与平衡 |

官方 [checkpoint 集合](https://huggingface.co/yxK/SkillBlender_ckpt_release) 和 README 提供复现线索。现有 SkillBlender 实体仍为浅层索引，本页不继承其未经原文证实的扩散/流匹配描述；方法以原论文的 goal-conditioned primitive skills 与 hierarchical RL blending 为准。此处未运行 checkpoint 或核对其逐任务张量接口。

## 选型决策树

```mermaid
flowchart TD
  Q["明确被测能力"] --> A{"主要验证哪一层"}
  A -->|全身控制与技能| B["SkillBench 或 HumanoidBench"]
  A -->|分层接口与扰动| C["HumanoidArena"]
  A -->|视觉行走抓取| D["FetchMan-Bench"]
  A -->|任务和策略泛化| E["LocoManiLab 或 SIMPLE 或 BiGym 2.0"]
  A -->|数据生成与迁移| F["HumanoidMimicGen 或 Zero-HLM-Bench"]
  A -->|长程接触与完整性| G["Fiatlux"]
  B --> H["核对代码、权重、模型、许可"]
  C --> H
  D --> H
  E --> H
  F --> H
  G --> H
  H --> I{"目标仿真器能否复现接口和场景"}
  I -->|能| J["同任务同种子比较并记录失败"]
  I -->|不能| K["补适配或仅作为研究参考"]
  J --> L["需要真机结论时再做匹配任务校准"]
```

## 如何为在线 Sim2Sim 选第一个演示

以 [Robot Learning Sim2Sim Online #188](https://github.com/ImChong/Robot_Learning_Sim2Sim_Online/issues/188) 为工程背景，优先评估 **SkillBench G1 的 PackageCarry**，其次是 BoxPush；优先理由是全身协调直观，状态驱动路线可先避开视觉渲染和大模型推理依赖。这是工程候选，不是已通过验证的移植方案。

| 层级 | 候选 | 准入要求 |
|---|---|---|
| 第一阶段 | SkillBench G1 PackageCarry / BoxPush | 取得匹配的高层技能混合和低层策略权重、许可证、目标命令与完整状态接口；先在官方环境运行 |
| 第二阶段 | HumanoidBench push / package 或 HumanoidArena DoubleDesk | 确认成功策略实际存在，匹配手部/控制器/资产；不得用底层 reach 权重冒充完整任务权重 |
| 第三阶段 | FetchMan-Bench、BiGym 2.0、SIMPLE、LocoManiLab | 配齐视觉输入、模型运行时、WBC 和任务资产；优先支持原环境复现再做浏览器移植 |

### Sim2Sim 适配清单（本页建议，不是官方运行时序）

```mermaid
flowchart LR
  A["官方参考 rollout"] --> B["冻结模型与任务配置"]
  B --> C["迁移机器人和物体资产"]
  C --> D["对齐观测、动作、控制周期"]
  D --> E["移植策略推理与低层 PD"]
  E --> F["同初态闭环运行"]
  F --> G["对比轨迹、接触、成功率和失败"]
  G --> H{"达到预注册验收条件"}
  H -->|否| D
  H -->|是| I["上线内置演示"]
```

- 固定版本、机器人 DoF、关节顺序、默认姿态、坐标系、四元数约定、限位、碰撞体、惯量与物体属性。
- 对齐观测归一化、历史长度、命令空间、动作缩放、控制频率与 physics substeps；分层策略记录高低层频率和中间表示。
- 若原策略使用特权物体状态或接触信号，明确标记为仿真输入；没有等价输入时不宣称原策略可无损迁移。
- 记录推理后端、依赖、权重许可及转换误差；不能把 PyTorch 权重存在等同于 ONNX 或浏览器 WASM 可执行。
- 同一任务在原仿真与目标仿真中用相同初始状态、命令、超时及成功谓词；先检查单步输出，再检查完整闭环。
- 首次上线仅需一个可重复的完整移动操作任务，不要求移植全部 benchmark，也不宣称通过官方完整榜单。

## 建议统一评测指标

以下是跨基准的工程评估设计，不应替换各论文官方协议。

| 维度 | 指标 | 解释 |
|---|---|---|
| 任务结果 | SR = 成功回合数 / 全部回合数；阶段成功率 | 固定初态分布、seed 数、超时，成功须达到物体目标 |
| 移动与协调 | 接近成功率、操作成功率、全程成功率 | 同时测近距纯操作与远距任务，定位移动/操作切换瓶颈 |
| 稳定性 | 跌倒率、非法接触率、足滑、躯干倾角 | 成功回合中的跌倒也应单列，避免任务结果掩盖运动质量 |
| 物体与安全 | 掉落率、物体终态误差、接触力或破损 | 如无可信接触传感或模型，不报告虚假的精确力值 |
| 效率 | 完成时间、单位任务能量、推理延迟 | 固定动作频率及硬件；机械功与电池能量分开定义 |
| 泛化 | 未见任务/场景/载荷，扰动档位 | 训练与测试切分公开，按难度分层汇总 |
| 可复现性 | 任务版本、模型版本、种子、样本数、置信区间 | 小样本报告分子分母；同一设置重复，公开失败类别 |

## 常见误区与证据边界

1. 不同 benchmark 的 SR 不可直接排行；任务、机体、观测、动作空间、成功谓词、训练数据和测试初态不同。
2. 任务定义数量不等于全量评测数量；SIMPLE 的 16/60/17 三种口径、LocoManiLab 的 234 个定义与控制器子集必须分开。
3. 公开环境、成功示范、控制器权重、完整任务策略权重、可重分发许可是五个不同条件。
4. Sim2Sim 验证只说明目标仿真可复现，不能直接推导真机可靠性；Fiatlux 的部分进度不能算完整成功。
5. 高层策略成功率受 WBC/GMT 制约；HumanoidArena 的跨 GMT 对照与 LocoManiLab 的控制器诊断值得复用。
6. 本页并非穷尽全部基准，也未运行代码、复核所有许可证或生成实测横向成绩。

## 关联页面

- [HUMANO](../entities/paper-humano-benchmark.md)：适合用固定的 SONIC 执行接口比较仿真 ID 与七类 OOD。论文榜单使用每套件独立检查点，不能与单一联合策略的结果直接对比。

- [Loco-Manipulation 任务](../tasks/loco-manipulation.md)
- [具身大模型评测基准选型闭环](./embodied-eval-benchmark-selection-loop.md)
- [具身评测基准入口](../overview/hub-embodied-eval-benchmark.md)
- [Loco-Manipulation 纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [LocoManiLab 论文归档](../../sources/papers/locomanilab_arxiv_2610_30876.md) · [项目页](https://locomanilab.github.io/)
- [SIMPLE 论文归档](../../sources/papers/simple_arxiv_2606_08278.md) · [官方仓库归档](../../sources/repos/simple_usc_psi.md)
- [SkillBlender 索引归档](../../sources/papers/loco_manip_161_survey_077_skillblender.md) · [官方论文](https://arxiv.org/abs/2506.09366) · [官方代码](https://github.com/Humanoid-SkillBlender/SkillBlender)
- [HumanoidBench 官方仓库归档](../../sources/repos/humanoid-bench.md)
- [HumanoidArena 论文通读归档](../../sources/papers/humanoidarena_reading_arxiv_2606_17833_ha1.md) · [仓库归档](../../sources/repos/humanoidarena.md)
- [FetchMan 论文归档](../../sources/papers/fetchman_arxiv_2608_17027.md) · [仓库归档](../../sources/repos/fetchman.md)
- [Zero-HLM 论文归档](../../sources/papers/zero_hlm_arxiv_2610_35075.md) · [官方全文](https://arxiv.org/html/2610.35075v1)
- [HumanoidMimicGen 论文归档](../../sources/papers/humanoidmimicgen_arxiv_2605_27724.md)
- [BiGym 2.0 论文归档](../../sources/papers/bigym2_arxiv_2610_07594.md) · [仓库归档](../../sources/repos/bigym2.md)
- [Fiatlux 论文归档](../../sources/papers/fiatlux_arxiv_2609_38216.md) · [仓库归档](../../sources/repos/fiatlux.md)
