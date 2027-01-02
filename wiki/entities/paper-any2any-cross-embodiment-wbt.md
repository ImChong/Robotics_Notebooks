---
type: entity
tags: [paper, humanoid, whole-body-tracking, cross-embodiment, lora, peft, sonic, limx, unitree-g1, isaac-lab]
status: complete
updated: 2027-01-02
project: https://any2any.top/
code: https://github.com/Ming827/any2any_sonic2Oli
arxiv: "2605.23733"
related:
  - ./paper-agentmimic.md
  - ./paper-trace-humanoid-transfer.md
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-06-cross-embodiment-teleop.md
  - ./nvidia-sonic.md
  - ../queries/humanoid-motion-tracking-method-selection.md
  - ../concepts/whole-body-control.md
  - ./unitree-g1.md
  - ./paper-behavior-foundation-model-humanoid.md
  - ./paper-faststair-humanoid-stair-ascent.md
  - ../methods/motion-retargeting-gmr.md
  - ./paper-sonic-transfer.md
sources:
  - ../../sources/repos/any2any-sonic2oli.md
  - ../../sources/papers/any2any_arxiv_2605_23733.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/sonic_transfer_frozen_wbc_codec_lora.md
original: ../../sources/papers/any2any_arxiv_2605_23733.md
summary: "Any2Any（arXiv:2605.23733）把单源人形 WBT 专家经运动学对齐与动力学敏感模块上的 LoRA 后训练迁到新机体，约 1% 全量训练成本将 Gear-SONIC 等骨干迁到 LimX Oli/Luna 等平台，另在 Oli 真机演示。"
authors:
  - "Ming Yang"
  - "Tao Yu"
  - "Feng Li"
  - "Hua Chen"
---

# Any2Any：跨具身高效全身跟踪迁移 | Any2Any: Efficient Cross-Embodiment Transfer for Humanoid Whole-Body Tracking

> 署名核对（2027-01-02）：[arXiv:2605.23733v3 作者元数据](https://arxiv.org/abs/2605.23733v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**Any2Any**（arXiv:2605.23733，LimX Dynamics）研究 **已有 whole-body tracking（WBT）专家如何迁到新的人形**：不从头重训亿级 MoCap 策略，而是把差距拆成 **运动学接口对齐** 与 **动力学残差适配**。在 **Gear-SONIC / Oli-WBT** 等源骨干上，用约 **1%** 全量预训练的算力与数据，将跟踪能力迁到 **LimX Oli、LimX Luna、Unitree G1/H1** 等目标机，并在真机 Oli 上展示动作跟踪。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBT | Whole-Body Tracking | 全身参考运动跟踪控制 |
| LoRA | Low-Rank Adaptation | 低秩增量微调，低成本适配大模型 |
| MoCap | Motion Capture | 动作捕捉，参考动作与演示数据的主要来源 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| DoF | Degrees of Freedom | 自由度，人形通常 20–50+ 关节 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| PPO | Proximal Policy Optimization | 人形/足式 locomotion 中最常用的 on-policy 策略梯度算法 |
| DR | Domain Randomization | 训练时随机化仿真参数以提升跨域鲁棒迁移 |
| MLP | Multi-Layer Perceptron | 多层感知机，处理本体向量等低维输入 |
| GMR | General Motion Retargeting | 把人体/视频动作重定向为机器人可执行参考 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |

## 为什么重要

- 在 [运动小脑 64 篇技术地图](../overview/humanoid-motion-cerebellum-technology-map.md) 中归类为 **F 跨本体与遥操作**（42/64）：跨本体：把预训练 whole-body tracker 迁到新身体。
- **WBT scaling 的下一站：** [SONIC](./nvidia-sonic.md) 等路线证明「大规模 tracking 预训练」可行，但策略与 **源机 DoF、观测顺序、动力学** 强绑定；Any2Any 给出 **后训练迁移范式**，降低新机部署的重复烧卡。
- **运动学–动力学解耦可操作化：** 与经典「参考运动 + 分层 WBC」一致，现代 WBT 的 **Reference Encoder vs Action Decoder** 分工使 **局部 PEFT** 有结构依据——_encoder 偏可迁移，_decoder 更需动力学修正。
- **与多机 generalist 互补：** 联合多具身从头训通用控制器需要大数据；本文假设 **你已有单源成熟专家**，只需对齐 + 低秩动力学补丁。

## 流程总览

```mermaid
flowchart LR
  subgraph source [源具身 ℰ_S]
    wbt["预训练 WBT π_θ_S<br/>Oli-WBT / Gear-SONIC 等"]
  end
  subgraph align [运动学对齐 — 无梯度]
    lay["Level-1 观测项重排"]
    joint["Level-2 Φ_r / Φ_r⁺<br/>散射 S_r · 髋解耦 D_r · 闭链 J_r"]
    lay --> joint
  end
  subgraph adapt [动力学适配 — 仅训 LoRA]
    lora["选定层 W' = W + BA<br/>骨干其余冻结"]
  end
  subgraph target [目标具身 ℰ_T]
    exec["目标机关节指令 a_r = Φ_r⁺ ã"]
  end
  wbt --> lay
  joint --> lora
  lora --> exec
```

## 核心机制（归纳）

### 1）运动学对齐（Kinematic Alignment）

- **Level-1：** 将目标机观测向量（投影重力、关节位、上步动作等）重排为与 **源策略训练时一致的语义顺序**。
- **Level-2：** 在源机统一关节语义空间 $T$ 维上，用 $\Phi_r = J_r D_r^{-1} S_r$ 把目标 $N_r$ 维关节量嵌入；处理 **关节对应、髋 pitch 轴倾斜解耦、并联踝/腰闭链 Jacobian**；策略输出经 $\Phi_r^+$ 映回目标执行空间。
- **效果：** 冻结骨干始终在 **同一「语义关节」坐标** 下读写，结构性 gap 由对齐层吸收，**不消耗** 预训练行为先验容量。

### 2）动力学适配（Dynamic Adaptation）

- 对齐后残差主要是 $\Delta\eta = \eta_{\mathcal{T}} - \eta_{\mathcal{S}}$（惯量、摩擦、执行器、接触等），论文视为 **相对全参 $\theta_{\mathcal{S}}$ 低维**。
- 在 **动力学敏感模块**（实验上偏 Action Decoder 等）插入 [LoRA](../concepts/lora.md)：$W' = W + BA$，只训 $A,B$；rank $k$ 控制可吸收的动力学 gap 容量。
- **训练：** Isaac Lab + PPO；奖励、DR、参考采样等与 **对应源预训练设置一致**，仅增加对齐与 PEFT 组件——便于公平对比「从头训」基线。

### 3）实验与骨干

- **平台：** Oli（31-DoF）、Luna（27-DoF）、G1、H1；**6 组** source→target 迁移对。
- **源骨干：** 自研 **Oli-WBT**（Transformer / MLP，500+ h 运动数据）与 **Gear-SONIC**（G1 预训练大模型）；展示 **Sonic → Oli/Luna** 等跨厂商迁移。
- **骨干结构：** 统一 proprio + reference 观测；含 MLP、因果 Transformer Decoder、Sonic 的 Robot Motion Encoder + FSQ + dynamics decoder 等实例。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

- **对齐优先于微调**：先构造 Level-1 观测重排与 Level-2 $\Phi_r$ 关节语义映射（含髋轴解耦与闭链 Jacobian），再冻结骨干仅在动力学敏感层插入 LoRA。
- **训练管线**：在 Isaac Lab 中沿用源策略一致的 PPO、奖励与 DR 配置进行低成本后训练。

## 局限

- 仍依赖目标机少量跟踪数据与准确的人工关节映射，无法实现完全零样本跨具身迁移；且不替代上游 MoCap 几何重定向。

## 常见误区

1. **「对齐等于 retarget」：** $\Phi_r$ 解决的是 **控制接口与关节语义**，不替代 MoCap **轨迹几何** retarget（仍依赖既有参考管线，见 [GMR](../methods/motion-retargeting-gmr.md)）。
2. **「全参微调一定更好」：** 全参易 **覆盖** 源机平衡与协调先验；局部 LoRA 旨在学 **$\Delta\eta$ 残差** 而非重学 tracking 任务结构。
3. **「等于 SONIC 再训一版」：** SONIC 是 **单平台 scaling**；Any2Any 是 **跨平台 post-training**，数据与算力量级不同。
4. **「任意机器人零样本」：** 仍需目标机 **少量** 跟踪数据与正确 $\pi_r$ 式关节映射；闭链与髋轴特殊结构必须进 $J_r,D_r$。

## 实验与评测

- [v3 §4.1–4.2](https://arxiv.org/html/2605.23733v3) 在相同训练预算下比较六组迁移。SONIC → Oli 的留出 LAFAN **MuJoCo** 跟踪，完成率从 scratch 的 **83.1%** 到 **90.6%**，MPJPE 从 **69.7 mm** 到 **47.2 mm**。§4.2/Fig. 8 的实体 Oli 动作演示是独立证据，不是上述仿真完成率。约 1% 是作者相对大规模全量训练的数据与算力口径，不含取得源策略的成本，也不是与 TRACE 的同预算实测。

## 结论

**跨具身 WBT 的主杠杆是运动学接口对齐 + 动力学敏感层 LoRA，不是从头重烧亿级 MoCap；页内口径约 1% 全量预训练成本即可迁到新机。**

1. **先对齐、再微调** — Level-1 观测语义重排 + Level-2 \(\Phi_r\)（散射/髋解耦/闭链 Jacobian）让冻结骨干始终在同一「语义关节」坐标读写，结构性 gap 不消耗行为先验容量。
2. **LoRA 学 \(\Delta\eta\) 残差，勿默认全参更好** — 全参易覆盖源机平衡与协调先验；实验偏 Action Decoder 等动力学敏感模块插 \(W'=W+BA\)。
3. **迁移设定** — 6 组 source→target（Oli/Luna/G1/H1 等）；可从 Oli-WBT 或 Gear-SONIC 骨干迁到 LimX / Unitree，含跨厂商 Sonic→Oli/Luna。
4. **对齐 ≠ 轨迹 retarget** — \(\Phi_r\) 解决控制接口，MoCap 几何仍走既有 [GMR](../methods/motion-retargeting-gmr.md) 等管线；闭链与髋轴必须进 \(J_r,D_r\)。
5. **不是零样本任意机** — 仍需目标机少量跟踪数据与正确关节映射；定量消融与真机表见原文 PDF。

## 与其他工作对比

- 正文已给出与相邻路线 / baseline 的 **定性对照**；定量表格与 ablation 见原文（[参考来源](#参考来源)）。
- **近亲骨架、更严冻结：** [SONIC-Transfer](./paper-sonic-transfer.md)（draft 2026-08）同样迁公开 GEAR-SONIC，但把对齐做成 **闭式 affine 表**、LoRA 只进 **一个动力学解码器**，并在 AgiBot X2 Ultra 上报告 PHUMA OOD **反超**原生 tracker（69.0 vs 59.0）。它把本文「即使相似人形也不能直接部署」限定在 **非关节一一对应** 的区间；形态差大、闭链/髋轴仍走本文 \(\Phi_r\)。真机组数与跨厂商覆盖仍以本文为准。

## 参考来源

- [Any2Any（arXiv:2605.23733）](../../sources/papers/any2any_arxiv_2605_23733.md)
- Yang et al., *Any2Any: Efficient Cross-Embodiment Transfer for Humanoid WBT* (2026)
- [Gear-SONIC 项目页](https://nvlabs.github.io/GEAR-SONIC/) — 论文中 G1 源骨干公开材料

## 关联页面

- [SONIC](./nvidia-sonic.md)、[人形运动跟踪方法选型](../queries/humanoid-motion-tracking-method-selection.md)
- [SONIC-Transfer](./paper-sonic-transfer.md) — 近亲骨架上的闭式 codec + 单解码器 LoRA 变体
- [Whole-Body Control](../concepts/whole-body-control.md)、[Unitree G1](./unitree-g1.md)
- [BFM 人形基础模型](./paper-behavior-foundation-model-humanoid.md)、[FastStair](./paper-faststair-humanoid-stair-ascent.md)（LimX Oli 工程线）

## 推荐继续阅读

- [arXiv:2605.23733](https://arxiv.org/abs/2605.23733v3) — 六组迁移对与模块消融
- [SONIC 论文 / 官网](https://nvlabs.github.io/GEAR-SONIC/) — 源 WBT scaling 背景
- [LimX Dynamics](https://www.limxdynamics.com/) — Oli / Luna 平台语境

## 源码运行时序图

[作者项目页](https://any2any.top/) 链到 [Oli 训练代码固定快照](https://github.com/Ming827/any2any_sonic2Oli/tree/fd8624fe07e4cd85bb82f0a2186d81c230b3963c)。以下只跟踪其 G1 → Oli 路径；未执行仿真或训练，不把 Luna、H1 等组合视为随仓发布。

```mermaid
sequenceDiagram
    participant H as Hydra train_agent_trl.py
    participant I as Isaac Lab Oli 配置
    participant W as SONIC checkpoint 与适配器
    participant P as PPO trainer
    H->>I: 解析 sonic_oli_lora 并创建目标机环境
    H->>W: 映射预训练张量并包装 actor 和 critic
    W-->>H: 交付装配后的策略和值网络
    H->>P: 运行 trainer.train
    P->>I: 采样目标机 rollout
    I-->>P: 返回观测、奖励和终止状态
    P->>W: 更新配置允许训练的参数
```

复现需外置 SONIC 训练 checkpoint 和已重定向的动作数据，详见[官方源码归档](../../sources/repos/any2any-sonic2oli.md)。与 [AgentMimic](./paper-agentmimic.md) 的固定权重构建不同，这里需要目标机 PPO 后训练。
