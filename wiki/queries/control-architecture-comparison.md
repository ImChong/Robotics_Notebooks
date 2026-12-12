---
type: query
tags: [wbc, rl, mpc, locomotion, humanoid, control]
status: complete
summary: "> **Query 产物**：本页由以下问题触发：「人形机器人的主流控制架构有哪些，各有什么优劣和适用场景？」"
updated: 2026-12-12
sources:
  - ../../sources/papers/inbound-next200-070-control-architecture-comparison.md
  - ../../sources/papers/whole_body_control.md
related:
  - ../methods/robot-control-architecture.md
  - ../methods/robot-simulation-integration.md
original: ../../sources/papers/inbound-next200-070-control-architecture-comparison.md
---

> **Query 产物**：本页由以下问题触发：「人形机器人的主流控制架构有哪些，各有什么优劣和适用场景？」
> 综合来源：[WBC vs RL](../comparisons/wbc-vs-rl.md)、[MPC 与 WBC 集成](../concepts/mpc-wbc-integration.md)、[Reinforcement Learning](../methods/reinforcement-learning.md)、[Imitation Learning](../methods/imitation-learning.md)、[TSID](../concepts/tsid.md)

# 人形机器人控制架构综合对比

> **范围说明（复核于2026-10-23）**：本页按控制结构分类，不代表市场份额或行业排名。具体产品的控制器通常不会完整公开，示例不应视为厂商实现细节。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |
| TSID | Task-Space Inverse Dynamics | 任务空间逆动力学求解关节力矩的 WBC 实现 |
| ZMP | Zero Moment Point | 足式平衡判据，地面反力合力矩为零的点 |
| ANYmal | ANYbotics Quadruped | ANYbotics 的四足机器人研究平台 |
| SysID | System Identification | 系统辨识，估计物理/动力学参数 |
| legged_gym | Legged Gym | 足式机器人 RL 训练的常用开源框架 |
| Reward | Reward Function | 塑造强化学习策略行为的标量反馈 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| HLC | High-Level Control | 给出末端或技能目标的上层控制模块 |
| LLC | Low-Level Control | 跟踪全身参考或关节/力矩目标的底层控制 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |
| MoCap | Motion Capture | 动作捕捉，参考动作与演示数据的主要来源 |
| GAN | Generative Adversarial Network | 生成对抗网络，AMP 对抗训练的范式来源 |
| ACT | Action Chunking Transformer | 预测动作块的序列模型架构，常与 ALOHA 配套 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| RT-2 | Robotics Transformer 2 | 将 web 规模 VLM 能力迁移到机器人控制的代表工作 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| IL | Imitation Learning | 从专家演示学习策略，奖励难定义时的主路线 |
| HQP | Hierarchical Quadratic Programming | 按优先级分层堆叠任务与约束的二次规划 |

## 架构全景图

```
人形机器人控制架构
├── A. 经典控制路线
│   ├── A1. ZMP/LIPM + WBC（经典人形）
│   └── A2. MPC + WBC（模型驱动分层路线）
├── B. 端到端 RL 路线
│   ├── B1. 纯 RL 端到端（输出关节位置）
│   └── B2. RL + 域随机化 + Sim2Real
├── C. 融合架构（当前学术前沿）
│   ├── C1. RL HLC + WBC LLC
│   ├── C2. AMP/ASE：RL + 运动风格学习
│   └── C3. 层次 IL：模仿学习分层
└── D. 统一架构（研究与工程快速演进）
    └── D1. 视觉-语言-动作（VLA）端到端
```

---

## A1. ZMP/LIPM + WBC（经典人形架构）

**代表**：ASIMO（Honda）、HRP 系列（AIST）、WABIAN（Waseda）

### 工作流程
```
步态规划（ZMP 条件）
  └→ 质心轨迹 + 落脚点序列
       └→ 逆运动学 / 逆动力学
            └→ 关节力矩
```

### 优劣
| | 说明 |
|-|------|
| ✅ 稳定性理论保证 | 只在指定动力学与接触假设内检验支撑条件，不能等同不会摔倒 |
| ✅ 可解释、可调试 | 每个模块独立设计 |
| ❌ 运动缓慢保守 | ZMP 约束过于保守 |
| ❌ 无法应对非预期扰动 | 开环规划，动态响应差 |
| ❌ 需要精确接触模型 | 不平地形性能急剧下降 |

**适用**：研究用途、平地结构化环境、对稳定性有严格要求的场合。

> 若需要介于 LIP/ZMP 与全刚体 WBC 之间的简化弹簧腿 / 任务空间虚拟力层（用于跑跳直觉或快速原型，约束仍需外层 WBC/QP 兜底），见 [SLIP + VMC](../methods/slip-vmc.md)。

---

## A2. MPC（Centroidal） + WBC（模型驱动分层路线）

**示例**：ETH ANYmal 研究、MIT Cheetah 3 等公开研究案例。产品控制栈的具体实现应以厂商公开资料为准。

### 工作流程
```
Centroidal MPC（1~50Hz）
  └→ 未来质心轨迹 + 接触力规划
       └→ WBC / TSID（200~1000Hz）
            └→ 关节加速度 / 力矩
```

### 优劣
| | 说明 |
|-|------|
| ✅ 动态稳定，可应对扰动 | MPC 在线优化，WBC 动力学一致 |
| ✅ 理论完善，产业成熟 | 大量工程验证（Boston Dynamics） |
| ✅ 安全约束可显式加入 | 关节限位、摩擦锥等硬约束 |
| ❌ 依赖精确模型 | SysID 工作量大 |
| ❌ 工程复杂度高 | 多层模块调参困难 |
| ❌ 接触切换仍需状态机 | 非接触瞬间容易失稳 |

**适用**：工业级人形机器人、需要精确任务执行、有充足调参工程资源。

> 完整栈拆解（CD+NMPC+WBC 分层、跟踪频率、调参入口）见 [Centroidal NMPC + WBC 栈](../methods/centroidal-nmpc-wbc-stack.md)。

---

## B1/B2. 端到端 RL

**代表**：ETH Learning to Walk in Minutes、Unitree legged_gym、OpenAI Dactyl

### 工作流程
```
PPO/SAC 在仿真中大规模训练（域随机化）
  └→ 神经网络策略 π(a|s)
       └→ 直接输出关节位置目标
            └→ PD 控制器执行
```

### 优劣
| | 说明 |
|-|------|
| ✅ 实现简单 | 无需手工设计控制层次 |
| ✅ 接触切换自然 | 端到端学习处理所有情况 |
| ✅ 强泛化性 | 域随机化后可跨地形迁移 |
| ❌ 可解释性差 | 失败原因难定位 |
| ❌ Reward 设计难 | 需要大量 reward engineering |
| ❌ Sim2Real gap | 真实机器人部署仍需大量工作 |
| ❌ 行为可能不自然 | 策略优化 reward，不保证运动美观 |

**适用**：研究快速原型、复杂地形 locomotion、不需要精确轨迹跟踪。

---

## C1. RL HLC + WBC LLC（融合主流）

**示例**：ANYmal、Cassie 等平台上的研究工作；融合方式取决于任务和接口设计。

### 工作流程
```
RL High-Level Controller（50~100Hz）
  └→ 质心速度指令 / 落脚点
       └→ WBC Low-Level Controller（200~1000Hz）
            └→ 关节力矩
```

### 优劣
| | 说明 |
|-|------|
| ✅ 两层解耦，各自优化 | RL 处理策略，WBC 在已建模约束内求解，仍需测可行性和执行误差 |
| ✅ 安全约束保留 | WBC 层可加入硬约束 |
| ✅ 训练更高效 | RL 只需学高层策略，动作空间降维 |
| ❌ 两层接口设计复杂 | 高层输出格式和低层输入需仔细对齐 |
| ❌ 仍依赖 WBC 模型 | 模型不准则低层执行失效 |

**适用**：需要安全约束 + 高泛化性的工业部署场景。

---

## C2. AMP/ASE：RL + 运动风格学习

**代表**：AMP（Peng et al. 2021）、ASE（Peng et al. 2022）、PHC（ICCV 2023）

### 工作流程
```
MoCap 数据 → 训练判别器 D（区分真实/生成动作）
  └→ 判别器 reward + 任务 reward → PPO 训练 Actor
       └→ 自然步态 + 任务完成
```

**ASE 扩展**：
```
预训练阶段：LLC 学习多样化运动技能嵌入 z
推理阶段：HLC 在潜空间 Z 上选择技能，LLC 执行
```

### 优劣
| | 说明 |
|-|------|
| ✅ 自然运动风格 | MoCap 数据驱动，无需手工设计动作 |
| ✅ 技能复用 | ASE 的技能嵌入可跨任务 |
| ❌ 需要 MoCap 数据 | 数据采集和重定向成本较高 |
| ❌ 判别器不稳定 | 类似 GAN 的训练挑战 |

**适用**：需要自然人类化步态、服务机器人、影视/游戏机器人。

---

## C3. 层次模仿学习

**代表**：ACT（Action Chunking Transformers）、Diffusion Policy 层次版

### 工作流程
```
高层策略：语言/视觉 → 任务分解（子目标序列）
  └→ 低层策略：子目标 → 关节动作序列（BC/扩散）
```

### 优劣
| | 说明 |
|-|------|
| ✅ 适合操作任务 | 人类演示直接转化为策略 |
| ✅ 数据效率高 | 不需要大量 RL 训练 |
| ❌ 受演示质量限制 | 超不过专家上界 |
| ❌ 分布外泛化差 | 新场景需要新演示 |

**适用**：精细操作（装配、服务）、有大量人类演示数据。

---

## D1. VLA（视觉-语言-动作统一模型）

**代表**：RT-2（Google）、OpenVLA、π0（Physical Intelligence）

### 工作流程
```
语言指令 + 视觉输入 → 大型多模态模型 → 关节动作
```

### 优劣
| | 说明 |
|-|------|
| ✅ 零样本泛化 | 语言驱动，可以执行新指令 |
| ✅ 多任务统一 | 一个模型处理所有任务 |
| ❌ 计算开销极大 | 推理需要高端 GPU |
| ❌ 控制频率低 | 大模型难以 >10Hz |
| ❌ 系统要求高 | 感知、规划与低层控制需要协同验证 |

**适用**：通用机器人、研究前沿、不需要高频精确控制。

---

## 选型决策树

```
你的场景是什么？
│
├── 需要自然运动 + 精确安全约束
│   └→ AMP/ASE + WBC（C2 + A2 融合）
│
├── 复杂地形 locomotion（快速部署）
│   └→ 端到端 RL + 域随机化（B2）
│
├── 精细操作（灵巧手/装配）
│   └→ 层次 IL（C3）
│
├── 工业级产品（可靠性优先）
│   └→ MPC + WBC（A2）
│
├── 研究快速原型
│   └→ legged_gym + PPO（B1）
│
└── 通用机器人（未来方向）
    └→ VLA（D1）
```

---

## 流程与架构图

```mermaid
flowchart TD
    Start["确定人形机器人控制场景"] --> C{"核心需求与优先级?"}
    C -->|平地结构化稳定要求高| A1["A1: ZMP/LIPM 步态规划 -> IK/ID -> 关节力矩"]
    C -->|工业级可靠性与硬约束| A2["A2: Centroidal MPC 1-50Hz -> WBC/TSID 200-1000Hz -> 关节力矩"]
    C -->|自然运动 + 安全约束| C2A2["C2+A2: AMP/ASE 风格先验 + WBC/MPC"]
    C -->|复杂地形快速部署| B2["B2: 端到端 RL + 域随机化 -> PD 关节位置"]
    C -->|研究快速原型| B1["B1: legged_gym + PPO 端到端训练"]
    C -->|精细操作与装配| C3["C3: 层次模仿学习 -> 高层子目标 + 低层 BC/扩散"]
    C -->|通用语言驱动多任务| D1["D1: VLA 多模态大模型端到端输出"]
```

## 一手资料复核

Wensing §VI 的全身控制约束适用层和 Kim 等在四足上将足式 MPC 规划和全身脉冲控制串联，支持“架构是层级分工”的读法；在约束子空间解任务不等于真实稳定或安全的无条件保证。

查询不是横评，源文并不为所有类别做同机型实证；四足 WBIC 也不等于人形商业产品实现。

## 关联页面

- [WBC vs RL](../comparisons/wbc-vs-rl.md) — 两条路线详细对比和融合架构
- [MPC 与 WBC 集成](../concepts/mpc-wbc-integration.md) — A2 架构详解
- [Centroidal NMPC + WBC 栈](../methods/centroidal-nmpc-wbc-stack.md) — A2 架构的完整方法栈落地
- [TSID](../concepts/tsid.md) — WBC 低层执行器
- [SLIP + VMC](../methods/slip-vmc.md) — 介于 LIP/ZMP 与全刚体 WBC 之间的中间简化控制层
- [Reinforcement Learning](../methods/reinforcement-learning.md) — RL 方法全景
- [Imitation Learning](../methods/imitation-learning.md) — IL 方法全景
- [Diffusion Policy](../methods/diffusion-policy.md) — 层次 IL 的现代实现
- [RL vs IL](../comparisons/rl-vs-il.md) — B vs C 路线对比
- [机器人控制系统架构](../methods/robot-control-architecture.md) — 传感/状态估计/高层规划/低层实时环与 HAL 分层契约
- [机器人仿真环境集成](../methods/robot-simulation-integration.md) — 控制接口与仿真器闭环 SIL 验证流程

## 参考来源


- [固定一手资料与原文核对](../../sources/papers/inbound-next200-070-control-architecture-comparison.md)
- Peng et al., *AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control* (2021)
- Peng et al., *ASE: Large-Scale Reusable Adversarial Skill Embeddings for Physically Simulated Characters* (2022)
- Sentis & Khatib, *Synthesis of Whole-Body Behaviors through Contact and Collision Avoidance* — WBC 理论基础
- Brohan et al., *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control* (2023) — VLA 架构
- [sources/papers/whole_body_control.md](../../sources/papers/whole_body_control.md) — TSID/HQP/Crocoddyl ingest 摘要
