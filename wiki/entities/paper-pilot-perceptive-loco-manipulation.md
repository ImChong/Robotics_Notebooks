---
type: entity
tags: [paper, humanoid, loco-manipulation, whole-body, reinforcement-learning, elevation-map, mixture-of-experts, perception, unitree-g1, isaac-lab, teleoperation]
status: complete
updated: 2027-01-02
arxiv: "2601.17440"
summary: "PILOT（arXiv:2601.17440，上海交大）用单阶段 PPO 统一 LiDAR 高程图感知行走与大工作空间全身操作：跨模态编码器 + 4 专家 MoE + 上肢残差；G1 真机非结构化楼梯/高台 loco-manipulation 遥操作与分层 RL。"
original: ../../sources/papers/pilot_arxiv_2601_17440.md
sources:
  - ../../sources/papers/pilot_arxiv_2601_17440.md
related:
  - ../queries/robot-perception-stack-selection-loop.md
  - ../tasks/loco-manipulation.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../tasks/teleoperation.md
  - ../concepts/whole-body-control.md
  - ../concepts/terrain-adaptation.md
  - ./unitree-g1.md
  - ./isaac-gym-isaac-lab.md
  - ./paper-explicit-stair-geometry-humanoid-locomotion.md
  - ./paper-viral-humanoid-visual-sim2real.md
  - ./paper-behavior-foundation-model-humanoid.md
authors:
  - "Xinru Cui"
  - "Linxi Feng"
  - "Yixuan Zhou"
  - "Haoqi Han"
  - "Zhe Liu"
  - "Hesheng Wang"
---

# PILOT：非结构化场景感知统一 loco-manipulation 低层控制器

**PILOT**（*A Perceptive Integrated Low-level Controller for Loco-manipulation over Unstructured Scenes*，上海交通大学等，arXiv:2601.17440）提出 **单阶段强化学习** 低层控制器：在 **同一策略** 内同时完成 **带地形前瞻的行走** 与 **29 DoF 全身操作跟踪**，面向楼梯、坡面、高台与崎岖地面上的 **边走边动手**；在 **Unitree G1** 上通过 **LiDAR 机器人系高程图**、**VR 遥操作** 与 **分层 RL 自主任务** 验证。

> 署名核对（2027-01-02）：[arXiv:2601.17440v1 作者元数据](https://arxiv.org/abs/2601.17440v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**把「11×11 高程图 + 本体历史预测」与「4 专家 MoE 全身策略」焊成一块可复用的 loco-manipulation LLC，让上层只发速度/姿态/上肢目标而不用替机器人猜台阶。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PILOT | Perceptive Integrated Low-level Controller | 本文方法：感知一体化低层全身控制器 |
| LLC | Low-Level Controller | 相对高层规划/VLA 的力矩或关节目标层 |
| MoE | Mixture-of-Experts | 门控网络加权组合多个专家子策略 |
| MDP | Markov Decision Process | 目标条件马尔可夫决策过程建模 |
| PPO | Proximal Policy Optimization | 策略优化算法 |
| MHA | Multi-Head Attention | 本体 Query、地形 Key/Value 的交叉注意力 |
| DoF | Degrees of Freedom | 自由度；G1 全身 29 维动作 |
| WBC | Whole-Body Control | 全身协调控制（本文用学习型统一策略实现） |

## 为什么重要

- **填补「全身 LLC 失明」空白：** 多数 loco-manipulation 低层策略 **无外感知**，楼梯/高台场景需操作者或高层 **代偿地形**；PILOT 把 **落脚与上肢稳定** 绑在同一感知闭环。
- **单阶段 vs 分层堆叠：** 相对 HOMIE 式「腿 RL + 臂 PD」或 AMO 式「下身 RL + 上身优化」，**统一 29DoF** 保留全身协同；相对 MoCap 模仿，用 **渐进随机命令** 减轻 **分布偏置**。
- **工程接口清晰：** 命令 $c_t$ 含 **基座速度/高度/躯干 RPY** 与 **上肢目标关节** $q^{\mathrm{upper}^*}$；上肢动作为 **残差修正**，便于 VR 遥操作与上层 RL **只调目标**。
- **可作 WholebodyVLA 等的上游：** [OpenDriveLab/WholebodyVLA](https://github.com/OpenDriveLab/WholebodyVLA) 将本文列为相关全身 loco-manipulation 工作，定位上接近 **稳健 LLC API** 而非端到端 VLA。

## 核心原理（方法）

| 模块 | 作用 |
|------|------|
| **状态** | 本体 $o_t^n$（$q,\dot q,\omega^{\mathrm{base}},g,c,a_{t-1}$）+ 历史 $H{=}5$；感知 $o_t^p\in\mathbb{R}^{121}$（11×11×0.1 m 高程） |
| **跨模态编码** | 本体分支预测 $\hat v_t,\hat z_{t+1}$（借鉴 PIM）；外感知 **全局 MLP + PointNet 局部 + 本体引导 MHA** → $z_t^p$ |
| **MoE actor** | 4 专家 + 门控；输入 $\{z_t^p,z_t^o,I_t\}$；$I_t$ 切换「协调行走」与「上肢跟踪」 |
| **动作** | $a_t\in\mathbb{R}^{29}$ → PD；$a^{\mathrm{upper}}$ 加在 $q^{\mathrm{upper}^*}$ 上 |
| **课程** | 先 locomotion → 高度 → 躯干姿态 → 上肢（指数半径采样）；地形含楼梯/坡/台/崎岖 |
| **部署感知** | 实机 **LiDAR 高程图**；仿真 Isaac Lab |

### 流程总览

```mermaid
flowchart TB
  subgraph sense [机载感知]
    lidar["LiDAR 点云"]
    emap["机器人系 11×11 高程图\n0.1 m 分辨率"]
    lidar --> emap
  end
  subgraph encode [跨模态上下文编码]
    prop["本体历史 H=5\n预测 v_hat, z_hat"]
    attn["全局语义 + PointNet 局部\n本体 Query → MHA"]
    emap --> attn
    prop --> attn
    z_p["感知潜变量 z_p"]
    z_o["本体潜变量 z_o"]
    attn --> z_p
    prop --> z_o
  end
  subgraph policy [MoE 统一 actor]
    gate["门控网络"]
    ex["4×专家子策略"]
    It["模式 I_t\n0=行走 / 1=上肢跟踪"]
    z_p --> gate
    z_o --> gate
    It --> gate
    gate --> ex
    res["上肢残差 + 下肢动作"]
    ex --> res
  end
  subgraph exec [执行]
    pd["PD → 关节力矩"]
    g1["Unitree G1 真机"]
    res --> pd --> g1
  end
  subgraph upper [上层用法]
    vr["VR 遥操作\n长程楼梯/高台任务"]
    hrl["分层 RL\n导航 + 取箱等"]
    vr --> c["命令 c_t"]
    hrl --> c
    c --> prop
    c --> policy
  end
  sense --> encode
  encode --> policy
```

## 工程实践与开源状态（项目页核查，2026-07-20）

| 资源 | 状态 |
|------|------|
| 相关索引仓 | [OpenDriveLab/WholebodyVLA](https://github.com/OpenDriveLab/WholebodyVLA)（相关论文索引，**明确无具体开源时间表**） |
| PILOT 官方训练/部署仓 | **未发现**独立可运行发布 |
| 源码运行时序图 | **不适用**（无官方可复现入口） |

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验要点（归纳）

| 设置 | 要点 |
|------|------|
| 平台 | Unitree G1，29 DoF；Isaac Lab 训练，RTX 4090 |
| 基线（简单地形） | 论文以 **盲版 PILOT（视觉输入被屏蔽）** 对 HOMIE、FALCON、AMO（均为盲基线）；Table IIa 中盲版 PILOT 总体跟踪误差最低（Ev 0.145、Eω 0.099、Eh 0.010、Earm 0.206 与最佳基线持平）；HOMIE 的 yaw 误差更低（0.020），论文称是僵硬 PD 的假象，HOMIE/FALCON 无躯干 pitch/roll |
| 全地形 | 无感知基线 **无法穿越**（未参评）；消融 Estumble：完整 0.006、去 MoE 0.017、去注意力（换 MLP）0.066、去视觉 0.087；去 MoE 主要损害速度与躯干姿态跟踪；MoE 门控热图显示 Expert 2 偏感知/上下台阶（约 0.16→0.23），Expert 1/4 偏蹲/弯腰（弯腰时 Expert 1 达 0.306） |
| 工作空间 | 基座高度 0.3–0.76 m；躯干 roll ±0.4、pitch −0.3–1.5、yaw ±1.5 rad |
| 部署 | 零样本迁移；策略 50 Hz、PD 500 Hz；Fast-LIO + GPU 高程建图，地形 10 Hz；楼梯搬运（约 1 kg 袋子，深蹲取放）5/5 成功；高台 0.3 m 高、0.5 m 宽搬纸巾盒（定性） |
| 实机 | 楼梯、高台等非结构化场景；**VR 遥操作** + **自主分层 RL** |
| 代码 | 入库时 **无官方公开仓库**（见 [参考来源](#参考来源)） |

## 结论

**PILOT 的主贡献是「感知 + 全身 loco-manipulation 低层统一策略」；楼梯只是非结构化场景之一，不是专精爬梯论文。**

1. **无感知基线过不了全地形** — 论文是以盲版 PILOT 在简单地形对比 HOMIE/FALCON/AMO（总体误差最低，但 HOMIE yaw 更低）；全地形下无感知基线无法穿越，故未参评。
2. **消融指向三项必备件** — 去视觉 / 去注意力 / 去 MoE 均升高 stumble 误差；跨模态编码与 MoE 不是装饰。
3. **命令接口是速度+高度+躯干+上肢关节** — MoE 用 \(I_t\) 在「协调行走」与「上肢跟踪」间切换；上肢以残差加在参考上。
4. **感知范围是局部 11×11×0.1 m 高程** — 优势在与操作联合端到端，不是大范围几何专精（对照 FastStair / Explicit Stair）。
5. **定位是 LLC，高层可另接** — 真机展示 VR 遥操作与分层 RL；统一策略难训，靠 MoE+课程+残差缓解。
6. **复现边界** — 入库时无官方训练/部署仓；源码运行时序图不适用。

## 与其他工作对比

| 维度 | PILOT | HOMIE / FALCON / AMO | ULC / MoCap 统一 | Explicit Stair Geometry |
|------|-------|----------------------|------------------|-------------------------|
| 感知 | **LiDAR 高程 + cross-attn** | 基线多 **无** | 多 **无** | 点云 BEV → 几何 token |
| 架构 | **单阶段 MoE 全身** | 解耦或混合 | 单策略无感知 | 下身 PPO 为主 |
| 命令 | 速度+高度+躯干+**上肢关节** | 各异 | 跟踪参考 | 速度为主 |
| 数据偏置 | **无 MoCap**，随机课程 | — | MoCap 偏置风险 | — |
| 平台 | **G1** | 论文对比设置 | — | **G1** |

## 常见误区或局限

- **误区：「PILOT = 又一个楼梯 locomotion 论文」。** 主任务是 **loco-manipulation LLC**（同时跟踪行走与上肢命令）；楼梯只是非结构化场景之一，与 [Explicit Stair Geometry](./paper-explicit-stair-geometry-humanoid-locomotion.md) 的 **几何 token 专精爬梯** 不同。
- **误区：「统一策略一定优于分层」。** 训练难度高；论文用 **MoE + 课程 + 残差上肢** 缓解；高层仍可用 **分层 RL**，PILOT 定位 **低层**。
- **误区：「11×11 图 = 任意感知」。** 与 [FastStair](./paper-faststair-humanoid-stair-ascent.md) 更大范围高程图或点云 BEV 相比，感知 **范围较局部**；优势在 **与全身操作联合端到端**。
- **局限：** 自主 Lift-Box 演示的高层策略为仿真 RL 零样本迁移，实机状态估计依赖 **骨盆与箱子上的 mocap 标记**（论文称后续要做视觉高层以摆脱遥操作/外部动捕）；楼梯实验仅 5 次试验，高台为定性展示；暂无公开代码；与 [VIRAL](./paper-viral-humanoid-visual-sim2real.md) 等 **视觉高层** 正交，需自行对接命令接口；跨平台需重训感知与动力学。

## 关联页面

- [Loco-Manipulation（移动操作任务）](../tasks/loco-manipulation.md) — 全身边走边操作总览
- [楼梯与障碍 Locomotion 中心节点](../tasks/stair-obstacle-perceptive-locomotion.md) — 带感知楼梯/崎岖索引
- [Whole-Body Control](../concepts/whole-body-control.md) — 学习型统一 LLC 与经典 WBC 对照
- [Terrain Adaptation](../concepts/terrain-adaptation.md) — 高程图与注意力编码路线
- [Teleoperation](../tasks/teleoperation.md) — VR 长程遥操作上下文
- [Unitree G1](./unitree-g1.md) — 实验平台
- [VIRAL](./paper-viral-humanoid-visual-sim2real.md) — 另一路「高层视觉 + 预训练 WBC」全栈

## 参考来源

- [PILOT 论文摘录（arXiv:2601.17440）](../../sources/papers/pilot_arxiv_2601_17440.md)

## 推荐继续阅读

- [机器人论文阅读笔记：PILOT](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/PILOT__A_Perceptive_Integrated_Low-level_Controller_for_Loco-manipulation/PILOT__A_Perceptive_Integrated_Low-level_Controller_for_Loco-manipulation.html)
- 论文 HTML：<https://arxiv.org/html/2601.17440>
- 论文 PDF：<https://arxiv.org/pdf/2601.17440>
- [OpenDriveLab/WholebodyVLA](https://github.com/OpenDriveLab/WholebodyVLA) — 统一 latent VLA 全身 loco-manipulation（README 引用 PILOT 为相关工作）
- [Explicit Stair Geometry](./paper-explicit-stair-geometry-humanoid-locomotion.md) — 同 G1 平台的显式楼梯几何条件化对照
