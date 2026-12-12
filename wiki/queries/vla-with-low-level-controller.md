---

type: query
tags: [vla, wbc, mpc, impedance-control, architecture, fusion, latency, manipulation, humanoid, horizon-robotics]
status: complete
updated: 2026-12-12
original:
  - ../../sources/notes/node-health-inbound-2026-12-12-r29.md
summary: "VLA 如何与低级关节控制器（MPC/WBC）融合：梳理 3 种主流架构、direct-joint（DPC）反例，并补入场景感知、动力学闭环与可 steer 交互意图接口。"
sources:
  - ../../sources/papers/rl_foundation_models.md
  - ../../sources/blogs/symbiosis_dpc_direct_perception_control.md
  - ../../sources/blogs/haoyangweng_steerable_interaction_competence_2026-10.md
  - ../../sources/sites/anthropic-claude-plays-robotics.md
related:
  - ../methods/vla.md
  - ../concepts/llm-robotics-control-interfaces.md
  - ../entities/anthropic-embody.md
  - ../concepts/whole-body-control.md
  - ../methods/model-predictive-control.md
  - ../queries/vla-deployment-guide.md
  - ../entities/paper-dpc.md
  - ../entities/nvidia-sonic.md
---

# Query：VLA 与低级关节控制器（MPC/WBC）融合架构

> **Query 产物**：本页由以下问题触发：「VLA 如何与低级关节控制器（MPC/WBC）融合？有哪些架构？」
> 综合来源：[VLA](../methods/vla.md)、[Whole-Body Control](../concepts/whole-body-control.md)、[MPC](../methods/model-predictive-control.md)、[VLA 真机部署指南](../queries/vla-deployment-guide.md)

## TL;DR 核心结论

| 架构 | VLA 输出 | 低层控制器 | 延迟容忍 | 安全性 | 控制带宽 | 复杂度 |
|------|---------|---------|---------|-------|---------|-------|
| **VLA + PD** | 关节位置目标 | PD 位置控制器 | 低（< 20 ms） | 低 | 高频可行 | 低 |
| **VLA + 阻抗控制** | 末端 EE 位姿 / 刚度目标 | 阻抗/导纳控制 | 中（20~80 ms） | 中 | 中频（50~200 Hz） | 中 |
| **VLA + WBC 异步** | EE 目标姿态 / 任务命令 | WBC + 逆动力学 | 高（50~200 ms） | 高 | WBC 内部高频（1 kHz） | 高 |
| **Direct-joint（无冻结 System 0）** | 关节 + 手部 PD 目标 | 仅 PD（无学习式 tracker） | 低 | 低（靠数据重学平衡） | 高频 PD | 高（数据 + 闭环蒸馏） |

**选型建议**：
- 纯操作任务（桌面）：VLA + 阻抗控制，平衡安全与实现复杂度
- 人形全身操作 / 移动操作：默认 VLA + WBC 异步，WBC 处理平衡约束
- 简单快速原型验证：VLA + PD，上手最快
- 若痛点是冻结 GMT/SONIC 的动作像盖不住 loco-manipulation：读 [DPC](../entities/paper-dpc.md) 的 direct-joint 反对命题（2026-08 仍未开源，不能当复现基线）
- 通用 **聊天模型** 直接出力矩在 [Embody](../entities/anthropic-embody.md) 上几乎失败；那是另一条「无预训练 System 0」的评测，不要与 VLA+WBC 部署栈混读。接口抽象见 [LLM 控制接口](../concepts/llm-robotics-control-interfaces.md)。

---

## 详细内容

### 1. 为什么 VLA 不能直接驱动执行器

VLA 的核心挑战在于时域错配：

| 维度 | VLA 特征 | 执行器需求 | 矛盾 |
|------|---------|---------|-----|
| 推理频率 | 5~20 Hz（GPU 推理延迟 50ms+） | 关节控制 500~1000 Hz | 差 100 倍 |
| 输出稳定性 | 受网络随机性影响，帧间可能抖动 | 需要平滑连续的力矩命令 | 直接驱动会引起抖振 |
| 安全保证 | 无显式约束，黑盒端到端 | 需要关节限位、力矩饱和、碰撞保护 | VLA 可能输出超限命令 |
| 接触感知 | 依赖视觉，盲区内失效 | 接触瞬间需要力控响应（< 5 ms） | VLA 响应太慢 |

常见做法是让 VLA 输出较慢的参考或动作块，并保留快伺服层。表内频率与延迟是示例设计点，不是通用约束或安全验收阈值。

---

### 2. 架构一：VLA + PD 位置控制

#### 2.1 架构图

```
VLA（5~20 Hz）
    ↓ 目标关节角度 q_des（或 delta q_des）
PD 位置控制器（500~1000 Hz）
    τ = Kp × (q_des - q) + Kd × (q̇_des - q̇)
    ↓ 关节力矩
执行器
```

#### 2.2 VLA 输出格式

- 绝对关节角度：$q_{\text{des}} \in \mathbb{R}^n$（需要与仿真训练一致的关节顺序）
- 增量关节角度：$\Delta q \in \mathbb{R}^n$（相对当前状态的偏移，更安全）
- Action chunk：一次输出未来 $K$ 步的关节角序列 $[q_t, q_{t+1}, ..., q_{t+K-1}]$

#### 2.3 优缺点

**优点**：
- 实现最简单，PD 控制器是所有关节驱动的最小配置
- 推理延迟低时（< 20 ms）性能表现良好
- 适合训练数据本身就是关节轨迹的情况（ACT、BC 等）

**缺点**：
- 无接触力控制能力，接触任务容易过力损坏硬件
- VLA 输出抖动会直接传导到关节，无柔顺缓冲
- 不处理平衡约束，人形机器人上使用需额外稳定模块

---

### 3. 架构二：VLA + 阻抗/导纳控制

#### 3.1 架构图

```
VLA（5~20 Hz）
    ↓ 末端目标位姿 x_des（EE pose）或 刚度目标 K_des
阻抗控制器（200~500 Hz）
    F = K × (x_des - x_ee) + D × (ẋ_des - ẋ_ee)
    τ = J^T × F
    ↓ 关节力矩（含接触柔顺性）
执行器
```

#### 3.2 VLA 输出格式

- **EE 绝对位姿**：$x_{\text{des}} = [\text{position} \in \mathbb{R}^3, \text{orientation} \in SO(3)]$
- **EE 增量位姿**：$\Delta x_{\text{des}}$（相对于当前末端的偏移，更适合 delta action 输出）
- **可变刚度目标**：$K_{\text{des}}$（VLA 同时输出目标位姿和期望刚度，实现自适应柔顺性）

#### 3.3 阻抗参数设计建议

| 任务类型 | 刚度 $K$ | 阻尼 $D$ | 说明 |
|---------|---------|---------|-----|
| 自由空间移动 | 高（500~1000 N/m） | 适中 | 快速响应，精确跟踪 |
| 接触建立阶段 | 低（50~200 N/m） | 较高 | 柔顺着陆，避免过力 |
| 装配 / 插孔 | 极低（20~80 N/m） | 高 | 最大柔顺性，容许位置误差 |
| 持续施力阶段 | 中（100~300 N/m） | 适中 | 平衡力控与位置保持 |

#### 3.4 优缺点

**优点**：
- 接触任务安全性高，柔顺性天然吸收 VLA 输出抖动
- EE 位姿是 VLA 最自然的输出格式（人手演示直接对应末端轨迹）
- 对 VLA 推理延迟（50 ms 以内）有一定容忍度

**缺点**：
- 逆运动学（IK）或逆动力学（ID）计算增加系统复杂度
- 刚度参数需要针对任务手动调整
- 仍不处理全身平衡，人形机器人需配合质心控制器

---

### 4. 架构三：VLA + WBC 异步

#### 4.1 架构图

```
VLA（5~20 Hz）
    ↓ 任务命令（EE 目标 / 技能 token / 运动指令）
任务调度层 / Action Buffer（中间层）
    - 对 VLA 输出做插值 / 平滑 / 安全过滤
    ↓ 连续任务空间参考轨迹
WBC + MPC（200~1000 Hz）
    - CLF-CBF-QP 稳定性和安全性保证
    - TSID / HQP 全身力矩分配
    - 平衡 + 操作联合优化
    ↓ 关节力矩
执行器
```

#### 4.2 VLA 输出格式

- **高层技能 token**：VLA 输出离散技能代码（"grasp"/"place"/"push"），WBC 负责执行对应技能原语
- **EE 目标序列**：$[x_{\text{des},0}, x_{\text{des},1}, ..., x_{\text{des},K}]$（action chunk），WBC 做插值执行
- **质心 + EE 联合目标**：同时指定 CoM 高度、身体姿态和末端位姿（人形全身操作场景）

#### 4.3 Action Buffer 缓冲策略

VLA 推理延迟 50~200 ms，WBC 每 1 ms 需要参考命令，必须有缓冲机制：

```python
# 伪代码：Action Chunk Buffer
class ActionBuffer:
    def __init__(self, horizon=16, dt=0.001):
        self.chunk = None        # VLA 输出的 action chunk
        self.ptr   = 0           # 当前执行到 chunk 的哪一步
        self.dt    = dt          # WBC 控制频率步长

    def update(self, new_chunk):  # 被 VLA 异步更新（低频）
        self.chunk = new_chunk
        self.ptr   = 0

    def get_current_ref(self):    # 被 WBC 同步调用（高频）
        if self.chunk is None or self.ptr >= len(self.chunk):
            return self.fallback_ref()   # 超时则返回保持/回退目标
        ref = self.chunk[self.ptr]
        self.ptr += 1
        return ref

    def fallback_ref(self):       # VLA 迟到时的安全降级
        return hold_current_pose()
```

#### 4.4 优缺点

**优点**：
- 最高的安全性：WBC 在底层强制执行关节限位、接触力约束、平衡
- 对 VLA 推理延迟容忍度最高（action chunk 可缓冲 0.5~2 s 的延迟）
- 支持全身协调（人形步行操作、移动抓取等复杂任务）

**缺点**：
- 系统最复杂，需要 WBC 实现、任务空间映射、接触调度等大量工程工作
- WBC 本身需要精确动力学模型，sim2real gap 挑战更大

#### 4.5 对照：Direct-joint（无冻结学习式 System 0）

[DPC](../entities/paper-dpc.md)（Symbiosis Robotics, 2026-08）不反对「VLA 后面仍接 PD」——它反对的是 **VLA/WAM 输出运动 token \(Z_t\)，再交给冻结全身 tracker（如 [SONIC](../entities/nvidia-sonic.md)）**。在它的读法里，架构三的安全来自可复用 System 0，但三条代价同时成立：任务控制信息在运动学接口被压缩、分训合推导致未来视觉梯度到不了解码器、最终动作被冻结解码器像 \(M_h\) 卡住。

Direct-joint 仍输出关节 PD 目标（与架构一同一电机接口），但 **没有学习式 tracker**：感知与控制在关节空间联合训练，再用 DriftDistill 补闭环漂移。这不是「VLA 直接驱动力矩」，也还没有公开代码或成功率表；选型时只把它当作架构三的反对命题，而不是已验证的第四套可部署栈。
- VLA 输出格式和 WBC 接口之间需要精心设计任务约定

#### 4.6 从运动跟踪到可 steer 的物理交互

[Haoyang Weng 的研究札记](../../sources/blogs/haoyangweng_steerable_interaction_competence_2026-10.md)提出另一条互补判断：S0 不应只接收本体运动参考，而应同时具备 **场景感知、物体动力学闭环经验，以及表达交互意图的接口**。这不是要求高层模型直接承担高频控制，而是让 S1 能通过 S0 暴露的接口明确指定「物体/身体怎么动、在哪里接触、如何施力或柔顺」；低层控制器再结合传感反馈执行并调整。

该文区分了两个常被混淆的能力：**空间 grounding** 让上层策略理解物体与空间关系；**动力学 grounding** 则来自 S0 在仿真或真机中执行动作、观察接触/物体/身体后果并据此调整的闭环经验。因此，单纯提升上层推理频率或运动参考精度，并不会自动使自由空间 motion tracker 具备负载变化、接触切换和扰动响应能力。

对 VLA–WBC 架构的启示是，除了频率与安全约束，还应明确核查：

1. S0 是否获得真实部署可用的场景输入（如 RGB、深度或点云），而非只看本体状态？
2. 训练是否覆盖物体动力学与接触变化，使 S0 学会基于动作后果闭环调整？
3. S1→S0 接口是否能表达物体运动与接触意图，而非只传一条身体轨迹？同一手臂轨迹可能代表轻触或用力按压，所需接触力不同。

文中报告的概念验证使用 HDMI 代码库与 WEAVE 人–物交互数据，在仿真中与箱子、桌椅等物体交互；没有量化对照或通用真机指标。应把它读作 **S0 设计目标与接口论证**，而不是已证明的通用控制方案。它与 [SONIC](../entities/nvidia-sonic.md) 的自由空间全身跟踪定位、[DPC](../entities/paper-dpc.md) 对冻结运动接口的批评互补：前者强调增加场景/物理交互能力和更丰富的 intent，后者强调去掉冻结运动解码瓶颈；两者不能简单视为同一个方法。

---

### 5. VLA 输出格式详细对比

| 输出格式 | 典型模型 | 适合低层控制器 | 优势 | 劣势 |
|---------|---------|-------------|------|------|
| 关节角目标 $q_{\text{des}}$ | ACT、BC | PD 控制 | 简单直接，训练数据直接对应 | 无接触柔顺，抖动直接传导 |
| EE 绝对位姿 | RT-2、π₀ | 阻抗控制、IK | 直观，适合演示数据 | 需要 IK，接近奇异点时不稳定 |
| EE 增量位姿 $\Delta x$ | Octo、ACT-delta | 阻抗控制 | 更平滑，隐式安全（小步长） | 累积误差，长时序漂移 |
| 技能 token | 分层 VLA | WBC 技能原语 | 高层抽象，延迟容忍最高 | 技能库设计复杂，覆盖不全 |
| BT 生命周期 + checkpoint | Cyclo `SendCommand` | LOAD/RESUME/STOP + 宏动作 BT | 长程可组合、相位可同步 | XML/状态机维护；语义仍靠 VLA |
| action chunk 序列 | π₀、Diffusion | 任意低层控制器 + buffer | 延迟容忍，动作平滑 | Chunk 边界处可能有跳变 |

---

### 6. 实践挑战与解决方案

#### 6.1 Sim2Real 问题

VLA 通常在仿真或人工演示数据上训练，与 WBC/MPC 联合使用时 sim2real gap 更复杂：

- **VLA 层**：视觉 domain gap（相机参数、光照、背景）
- **WBC 层**：动力学 domain gap（摩擦、刚度、延迟）

解决方向：
- VLA 使用真实演示数据 fine-tune（优先解决视觉 gap）
- WBC 使用 Domain Randomization 覆盖物理 gap（见 [domain-randomization-guide.md](./domain-randomization-guide.md)）

#### 6.2 安全保证

VLA 是黑盒模型，直接驱动执行器存在输出异常的风险：

| 安全机制 | 实现位置 | 说明 |
|---------|---------|-----|
| 关节速度限幅 | 低层控制器 | 过滤 VLA 输出的跳变 |
| 工作空间边界 | 任务调度层 | 拒绝超出工作空间的 EE 目标 |
| 力矩饱和 | WBC / 驱动器 | 硬件保护 |
| CBF 安全过滤 | WBC 层 | 可证明的安全集维持（见 [clf-cbf-in-wbc.md](./clf-cbf-in-wbc.md)） |
| Fallback 策略 | Action Buffer | VLA 失效 / 超时时切换到保守控制 |

#### 6.3 延迟管理

整体系统延迟来源：

```
视觉采集（5~33 ms）
    + 图像预处理（1~5 ms）
    + VLA 推理（30~200 ms）
    + 动作解码（1~2 ms）
    + Action Buffer 延迟（0~chunk_length × dt）
    + WBC 求解（0.5~2 ms）
    + 电机通信（1~5 ms）
─────────────────────────────
总延迟：50~250 ms（取决于 VLA 规模和 GPU 配置）
```

关键措施：GPU 推理异步化（不阻塞控制线程）+ Action Chunk 覆盖推理延迟。

---

## 流程与架构图

```mermaid
flowchart TD
    VLA["VLA 中高层策略 (5-20 Hz, 含延迟与抖动)"] --> Arch{"低层控制架构选型"}
    Arch -->|"快速原型 / 关节轨迹数据 (ACT/BC)"| A1["架构一: 输出 q_des / delta q -> PD 位置控制 (500-1000 Hz)"]
    Arch -->|"桌面操作 / 需接触柔顺性"| A2["架构二: 输出 EE 位姿与刚度 -> 阻抗/导纳控制 (200-500 Hz)"]
    Arch -->|"人形全身 / 移动操作 (高安全与平衡约束)"| A3["架构三: 输出 EE 目标/技能 token -> Action Buffer 缓冲与 Fallback"]
    A3 --> WBC["WBC + MPC (200-1000 Hz): TSID/HQP + CBF 安全过滤"]
    A1 --> Act["关节力矩输出到执行器"]
    A2 --> Act
    WBC --> Act
    Note["对照命题 (DPC Direct-joint): 不经冻结 System 0, 关节空间联合训练 + DriftDistill"] -.-> A1
```

---

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| PD | Proportional–Derivative | 关节位置/阻抗底层控制，策略输出常为其 setpoint |
| DR | Domain Randomization | 训练时随机化仿真参数以提升跨域鲁棒迁移 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| ACT | Action Chunking Transformer | 预测动作块的序列模型架构，常与 ALOHA 配套 |
| BC | Behavior Cloning | 将状态映射到动作的监督式模仿，易受分布偏移影响 |
| IK | Inverse Kinematics | 满足末端/姿态约束求解关节角的运动学逆解 |
| CoM | Center of Mass | 质心，平衡与 locomotion 规划的核心状态量 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| RT-2 | Robotics Transformer 2 | 将 web 规模 VLM 能力迁移到机器人控制的代表工作 |
| CBF | Control Barrier Function | 用前向不变集保证安全约束的控制屏障函数 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| TSID | Task-Space Inverse Dynamics | 任务空间逆动力学求解关节力矩的 WBC 实现 |
| HQP | Hierarchical Quadratic Programming | 按优先级分层堆叠任务与约束的二次规划 |

## 可验收的接口边界

替代固定频率门槛的方法是记录观测、模型产出、目标下发和驱动应用的时间戳，按中位数及尾延迟核对，再做陈旧目标和丢帧回退测试。DPC 的 direct-joint 仍输出 PD 目标；它不是让模型直接生成电机电流，也不能与 Anthropic 的裸力矩试验等同。

## 参考来源

- [本轮原文核对](../../sources/notes/node-health-inbound-2026-12-12-r29.md)

- Brohan et al., *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control* (2023) — VLA 架构与输出格式
- Black et al., *π₀: A Vision-Language-Action Flow Model for General Robot Control* (2024) — Action chunk + 低层控制器结合
- [sources/papers/rl_foundation_models.md](../../sources/papers/rl_foundation_models.md) — RT-1/RT-2/π₀/Octo 综述
- [sources/blogs/symbiosis_dpc_direct_perception_control.md](../../sources/blogs/symbiosis_dpc_direct_perception_control.md) — DPC：去掉冻结运动接口的 direct-joint 对照
- [sources/blogs/haoyangweng_steerable_interaction_competence_2026-10.md](../../sources/blogs/haoyangweng_steerable_interaction_competence_2026-10.md) — 可 steer 的 S0 物理交互能力、场景表征与意图接口
- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT, 2023) — Action chunking 缓冲机制
- [sources/repos/cyclo_intelligence.md](../../sources/repos/cyclo_intelligence.md) — BT `SendCommand` 与推理相位同步

## 关联页面

- [VLA（方法概念）](../methods/vla.md) — VLA 架构总览与核心优缺点
- [Whole-Body Control](../concepts/whole-body-control.md) — WBC 框架、TSID/HQP 实现细节
- [Model Predictive Control](../methods/model-predictive-control.md) — MPC 与 VLA 的组合模式
- [Query：VLA 真机部署指南](../queries/vla-deployment-guide.md) — 部署 checklist 与延迟管理实践
- [DPC](../entities/paper-dpc.md) — 无冻结 System 0 的 direct-joint 反对命题（未开源）
- [SONIC](../entities/nvidia-sonic.md) — 被 DPC 当作冻结全身 tracker 的具体接口
- [行为树 × VLA 编排](../concepts/behavior-tree-vla-orchestration.md) — 任务层 LOAD/RESUME/STOP 与宏动作组合
- [Cyclo Intelligence（实体）](../entities/cyclo-intelligence.md) — ROBOTIS 开源 BT+VLA 栈
