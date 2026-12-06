---

title: 人形机器人硬件选型指南
type: query
status: complete
created: 2026-04-14
updated: 2026-12-06
original:
  - ../../sources/raw/wechat_humanoid_hardware_101_2026-06-01.md
  - ../../sources/sites/unitree_g1_product_page_reading_g1spec.md
  - ../../sources/sites/agility-robotics.md
summary: 对比当前主流人形机器人平台（G1 / H1 / Unitree B2 / Figure / Atlas），从研究场景和工程目标给出选型建议。
related:
  - ../overview/humanoid-hardware-101-technology-map.md
  - ../entities/paper-humanoid-leg-generative-design-dynamics.md
sources:
  - ../../sources/papers/humanoid_hardware.md
  - ../../sources/blogs/wechat_human_five_humanoid_hardware_101.md
  - ../../sources/papers/humanoid_leg_generative_design_hust_j_260645.md
tags: [unitree]
---

> **Query 产物**：本页由以下问题触发：「做人形机器人运动控制研究，该选哪个硬件平台？」
> 综合来源：[Locomotion](../tasks/locomotion.md)、[Sim2Real](../concepts/sim2real.md)、[Loco-Manipulation](../tasks/loco-manipulation.md)

# 人形机器人硬件选型指南

## 核心选型维度

在比较具体平台之前，先确定你的主要约束：

| 约束 | 推荐方向 |
|------|---------|
| 学术研究预算（< 200K CNY）| Unitree H1 / G1 |
| 商业应用，需要技术支持 | Agility Cassie / Figure |
| 复杂操作（双手+locomotion）| Unitree G1 / Fourier GR1 |
| 极限性能测试 | Boston Dynamics Atlas（不对外销售） |
| 仿真先行，暂不购买硬件 | MuJoCo 官方模型 + Isaac Lab |

---

## 主流平台对比

| 平台 | 开发商 | DoF | 身高 | 重量 | 价格范围 | 开源程度 |
|------|--------|-----|------|------|---------|---------|
| **Unitree G1** | Unitree | 43 | 1.27m | 35kg | ~90K CNY | 较高（SDK+URDF） |
| **Unitree H1** | Unitree | 19 | 1.8m | 47kg | ~90K CNY | 较高（SDK+URDF）|
| **Fourier GR1** | Fourier Intelligence | 44 | 1.65m | 55kg | ~150K CNY | 中等 |
| **UBTECH Walker X** | 优必选 | 41 | 1.7m | 76kg | 未公开 | 低 |
| **Figure 02** | Figure AI | ~50 | 1.7m | 60kg | 未公开 | 低 |
| **Atlas (BD)** | Boston Dynamics | 28 | 1.5m | 89kg | 不对外销 | 无 |

---

## 各平台详细分析

### Unitree G1
**适合：** 学术研究、全身操作、loco-manipulation

**优势：**
- 43 自由度（含手指），可做精细操作
- 价格相对低，学术界可承受
- 良好的开源生态（legged_gym + IsaacLab G1 模型）
- Unitree SDK2 支持 Python/C++ 控制

**劣势：**
- 较矮（1.27m），部分场景（开门、货架操作）受限
- 关节力矩相对较小（非 SEA 驱动）

**典型用途：** loco-manipulation 研究、RL 全身控制、中文学术圈主流

---

### Unitree H1
**适合：** locomotion 研究、高速移动、赛跑任务

**优势：**
- 更高（1.8m）更重，locomotion 更稳定
- 关节力矩大，适合动态运动
- 同样良好的 SDK 支持

**劣势：**
- DoF 较少（无手，操作能力有限）
- 速度场景无双臂

**典型用途：** 双足 locomotion RL、地形穿越、户外测试

---

### Fourier GR1
**适合：** 工业/服务场景验证、操作研究

**优势：**
- 成熟的工业化设计，可靠性高
- 全身 44 DoF，含灵巧手选项
- 国内工业界有实际落地

**劣势：**
- 价格较高
- 开源生态不如 Unitree 丰富

---

### Figure 02 / Agility Digit
**适合：** 仓储 / 物流场景，海外合作

**特点：**
- 面向商业落地，不是学术平台
- Agility Digit 有较成熟的 locomotion 控制系统（来自 Cassie 积累）
- Figure 侧路线已转向 **自研 Helix VLA** 为主（与 OpenAI 模型分工关系请以官网为准），详见 [Figure AI](../entities/figure-ai.md)

---

## 仿真平台选型（无硬件时）

在购买硬件之前，强烈建议先在仿真中验证：

| 仿真器 | 搭配硬件型号 | 适用场景 |
|-------|------------|---------|
| MuJoCo | G1/H1 官方 MJCF | 算法开发、学术 RL |
| Isaac Lab | G1/H1/H1_2 资产 | 大规模并行训练 |
| Genesis | 新兴，G1 支持中 | 快速原型 |
| Drake | 定制 URDF | 轨迹优化 / MPC 研究 |

---

## 决策树

```
目标是 locomotion（行走/跑步/地形）？
├── 是
│   ├── 需要操作能力 → G1
│   └── 只需移动 → H1（力矩更大）
└── 否（主要做操作 / loco-manip）
    ├── 预算 < 150K CNY → G1
    ├── 预算 OK，需工业可靠性 → Fourier GR1
    └── 仿真先行 → IsaacLab G1 模型
```

```mermaid
flowchart TD
    Start{"是否先做仿真验证, 暂不采购硬件?"} -->|是| Sim["仿真先行: MuJoCo (G1/H1) / Isaac Lab / Genesis / Drake"]
    Start -->|否| Goal{"核心研究目标是否为纯 locomotion?"}
    Goal -->|是| Manip{"是否需要双手操作能力?"}
    Manip -->|需要操作| G1["Unitree G1 (43 DoF, 约 90K CNY)"]
    Manip -->|只需移动与大力矩| H1["Unitree H1 (19 DoF, 1.8m)"]
    Goal -->|否: 操作或 loco-manip| Bud{"预算与工程定位?"}
    Bud -->|学术预算低于 150K CNY| G1
    Bud -->|预算充足需工业可靠性| GR1["Fourier GR1 (44 DoF, 约 150K CNY)"]
    Bud -->|仓储物流商业合作| Com["Agility Digit / Figure 02"]
```

---

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| DoF | Degrees of Freedom | 自由度，人形通常 20–50+ 关节 |
| SDK | Software Development Kit | 软件开发工具包 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| AI | Artificial Intelligence | 人工智能 |
| legged_gym | Legged Gym | 足式机器人 RL 训练的常用开源框架 |
| SEA | Series Elastic Actuator | 串联弹性执行器，提供柔顺与力控 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| MJCF | MuJoCo XML Format | MuJoCo 的模型与场景描述格式 |
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |
| BOM | Bill of Materials | 物料清单，硬件零部件列表 |
| Isaac Gym | NVIDIA Isaac Gym | GPU 并行刚体仿真训练环境 |

## 参考来源

- [Humanoid Hardware 101（原始长文落盘）](../../sources/raw/wechat_humanoid_hardware_101_2026-06-01.md) / [wechat_human_five_humanoid_hardware_101.md](../../sources/blogs/wechat_human_five_humanoid_hardware_101.md) — 部件级 BOM 与执行器权衡
- [Unitree G1 官方产品页规格通读](../../sources/sites/unitree_g1_product_page_reading_g1spec.md) — 23–43 DoF、90/120 N·m 膝扭矩与 13 串电池实测规格
- [Agility Robotics 官网与 Research + Analysis 全文核查](../../sources/sites/agility-robotics.md) — Digit 4/5 工业 RaaS 与安全/Sim2Real 工程架构
- Fourier GR1 技术白皮书
- Rudin et al., *Learning to Walk in Minutes* (2022) — 大规模仿真训练基准
- [Figure AI](../entities/figure-ai.md) — Figure 与 Helix 路线归纳（2026-05 更新）

---

## 关联页面

- [轮式与双足人形机器人部署选型](../comparisons/wheeled-vs-biped-humanoid-deployment.md)：在比较具体平台前，先用现场通行、满载作业包络和故障恢复条件筛构型。

- [Humanoid Hardware 101 技术地图](../overview/humanoid-hardware-101-technology-map.md) — 部件级 BOM、执行器与供应链（与本文整机选型互补）
- [Locomotion](../tasks/locomotion.md) — 平台选择直接影响 locomotion 任务的难度和方案
- [Loco-Manipulation](../tasks/loco-manipulation.md) — 操作任务需要关节数量和灵巧手支持
- [Sim2Real](../concepts/sim2real.md) — 硬件特性影响 sim2real 策略（SEA vs 刚性关节）
- [Isaac Gym / Isaac Lab](../entities/isaac-gym-isaac-lab.md) — 大规模并行训练平台，支持多种机器人型号
- [legged_gym](../entities/legged-gym.md) — legged_gym 有主流平台的训练模板
- [动力学仿真驱动的人形下肢衍生式设计](../entities/paper-humanoid-leg-generative-design-dynamics.md) — 自研电液混合腿的布置/减重案例（非货架整机选型）
