---
type: entity
tags: [paper, humanoid, amp, motion-prior, adversarial-imitation, multi-agent, hoi, transformer, sea-ai-lab, nus]
status: complete
updated: 2027-01-02
arxiv: "2603.07988"
venue: "CVPR 2026"
code: https://github.com/sail-sg/TeamHOI
summary: "TeamHOI（arXiv:2603.07988，CVPR 2026）：单一去中心化 Transformer 策略 + 队友 token，masked AMP 用单人参考约束非交互肢体，2–8 人协作搬桌零重训泛化。"
related:
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../methods/amp-reward.md
  - ../tasks/loco-manipulation.md
  - ./paper-amp-survey-15-physhsi.md
  - ./paper-amp-survey-08-more.md
  - ./paper-amp-survey-13-humanoid-goalkeeper.md
sources:
  - ../../sources/papers/teamhoi_arxiv_2603_07988.md
  - ../../sources/papers/humanoid_amp_survey_17_teamhoi_learning_a_unified_policy_for_cooperativ.md
  - ../../sources/papers/humanoid_amp_survey_19_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md
original: ../../sources/papers/teamhoi_arxiv_2603_07988.md
authors:
  - "Stefan Lionar"
  - "Gim Hee Lee"
---

# TeamHOI：任意队形的协作人–物交互统一策略

**TeamHOI**（*Learning a Unified Policy for Cooperative Human-Object Interactions with Any Team Size*，arXiv:2603.07988，**CVPR 2026**）收录于 [AMP 运动先验专题](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w) **第 17/19** 篇。核心命题：协作搬桌缺 **多人体 MoCap**，但不能因此放弃 **自然步态**——用 **masked AMP** 让单人参考约束非交互肢体，用 **任务奖** 塑造手–桌接触，再用 **Transformer 队友 token** 让 **同一参数化策略** 适配 2–8 人。

> 署名核对（2027-01-02）：[arXiv:2603.07988v1 作者元数据](https://arxiv.org/abs/2603.07988v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**去中心化 Transformer 策略读本地观测与队友 token，训练时混合多队形环境并分队形归一化 advantage；交互相用遮蔽手/前臂的 $D_{\text{mask}}$，非交互相用 $D_{\text{full}}$，在可变桌面几何的协作搬桌上单一 checkpoint 泛化。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AMP | Adversarial Motion Prior | 本文扩展为 **full + masked 双判别器** |
| HOI | Human-Object Interaction | 多 humanoid 协作搬运大型物体 |
| PPO | Proximal Policy Optimization | 多智能体并行仿真优化 |
| CVPR | IEEE/CVF Conference on Computer Vision and Pattern Recognition | 2026 会议 venue |
| RL | Reinforcement Learning | 物理仿真中的协作策略学习 |
| NUS | National University of Singapore | 合作机构之一 |

## 为什么重要

- **可扩展协作：** 相对 CooHOI 每队形一策略 / 无显式队友状态，TeamHOI **单策略任意 N**（训练见 2–8 人，测试 OOD 队形）。
- **masked AMP 范式：** 协作 MoCap 稀缺时，**遮蔽交互部位** 再靠任务奖学搬抬——与 [Goalkeeper #13](./paper-amp-survey-13-humanoid-goalkeeper.md) 区域判别、[MoRE #08](./paper-amp-survey-08-more.md) gait 判别同属 **条件化/分部位先验**。
- **Formation 奖励可迁移：** 角向均匀 + 主轴覆盖对 **桌形与人数 agnostic**——工程上可复用的协作几何先验。
- **与 PhysHSI 分工：** [PhysHSI #15](./paper-amp-survey-15-physhsi.md) 真机单人 HSI；TeamHOI 主攻 **仿真多智能体协作扩展律**。

## 流程总览

```mermaid
flowchart TB
  subgraph policy [TeamHOI 策略]
    obs["本地 $o_t=(s_t,g_t)$ token"]
    team["队友 tokens $\{\mathcal{T}_t^i\}$"]
    trans["Self + Cross Attention"]
    act["关节目标 → PD"]
    obs --> trans
    team --> trans --> act
  end
  subgraph amp [Masked AMP]
    full["$D_{\text{full}}$ 全身风格"]
    mask["$D_{\text{mask}}$ 遮蔽手/前臂"]
    blend["$r^{style}=\sigma(\alpha_t)r^{mask}+(1-\sigma)r^{full}$"]
    full --> blend
    mask --> blend
  end
  subgraph task [协作搬桌]
    form["Formation $r_{\text{form}}$"]
    carry["抬起 / 运输 / 放下"]
    form --> carry
  end
  amp --> policy
  task --> policy
```

## 核心机制（归纳）

### 1）Transformer 去中心化策略

- 主智能体 token 序列 $\mathbf{X}_t=[e,\mathbf{T}^s_t,\mathbf{T}^g_t]$；$L$ 层 self-attention + 对队友的 cross-attention。
- 并行实例化 **不同人数** 环境；**按队形分别归一化 PPO advantage** 稳定混合训练。
- 输出：各 DoF 目标关节角 → PD 力矩。

### 2）Masked AMP

- $D_{\text{full}}$：标准全身转移 $(s,s')$ 判别。
- $D_{\text{mask}}$：**剔除** 与物体接触的身体部位特征后再判别。
- $\alpha_t$：连续交互指示（如人–桌距离）经 sigmoid 混合两路风格奖。
- 直觉：侧身行走参考可 **重定向为侧身抬桌**，手部由任务奖塑形。

### 3）协作搬桌与 formation

- **无 oracle 手位：** 桌缘 64 候选接触点，智能体自主围桌。
- $r_{\text{ang}}$：相邻队友角间隔趋近 $2\pi/m$。
- $r_{\text{cov}}$：支撑凸包相对桌 CoM **主轴覆盖**；$r_{\text{form}}=0.25 r_{\text{ang}}+0.75 r_{\text{cov}}$。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant U as teamhoi/run.py
    participant A as teamhoi/learning/amp_agent_multi.py
    participant M as teamhoi_transformer
    participant S as 物理仿真环境 (多智能体协同搬运)
    U->>A: 初始化多智能体 AMPAgent 与团队交互任务配置
    A->>M: 通过 teamhoi_transformer 编码多人形相对位姿与被交互物体状态
    M->>S: 输出协同肢体动作推进协同搬运/传递并收集团队任务奖与 AMP 风格奖
    S-->>A: 更新共享或去中心化策略网络参数
```
上述时序依据 `sail-sg/TeamHOI` 仓库 `teamhoi/run.py`、`teamhoi/learning/amp_agent_multi.py` 与 `teamhoi_transformer` 模块。

## 工程实践

- **复用 Masked AMP 与按队形归一化策略优势**：训练跨队形（2–8 人）多体协作搬运时，应将交互阶段遮蔽手部/前臂特征的判别器 $D_{\text{mask}}$ 与非交互全身判别器 $D_{\text{full}}$ 平滑混合，同时对不同人数环境的 PPO advantage 分队形独立归一化，确保小队与大队梯度互不淹没；官方实现见 `sail-sg/TeamHOI`。

## 结论

**TeamHOI 用「遮蔽先验 + 队友 token」绕开多人协作 MoCap 的缺口：不是去补数据，而是把单人参考只用在它仍然成立的那部分身体上。**

- 关键机制是 **masked AMP**：$D_{\text{full}}$ 管全身风格，$D_{\text{mask}}$ 剔除与物体接触的部位后再判别，交互指示 $\alpha_t$ 经 sigmoid 连续混合两路风格奖，手–桌接触交给任务奖塑形。
- 任意队形的可扩展性来自结构而非多套 checkpoint：本地观测 + 队友 cross-attention，训练时并行 2/4/8 人环境并**按队形分别归一化 PPO advantage**，单一策略覆盖 OOD 队形。
- 最可复用的工程件是 formation 奖励 $r_{\text{form}}=0.25 r_{\text{ang}}+0.75 r_{\text{cov}}$：对桌形与人数 agnostic，且接触点用桌缘 64 候选而非 oracle 手位。
- 边界：仍是**去中心化执行的仿真工作**，勿当作硬件多机部署已解决；真机侧的单人 HSI 由 [PhysHSI #15](./paper-amp-survey-15-physhsi.md) 承担。
- 与 CooHOI 对照：后者每队形一策略、无显式队友状态；TeamHOI 接受统一参数化带来的混合训练复杂度，换来的是**任意 N**。

## 局限与风险

1. **不是 centralized critic 指挥：** 每 agent **独立执行同一参数策略**，仅通过 **局部可观测量 + 队友 token** 协调。
2. **masked AMP ≠ 无 AMP：** 去掉先验肢体僵硬；全身 AMP  alone 又限制协作手部位多样性——必须 **分部位混合**。
3. **仿真为主：** 与 PhysHSI 真机 HSI 互补；勿当作已解决硬件多机部署。
4. **Garena/Sea AI Lab：** 机构 tag 用 `sea-ai-lab`（注册表含 garena alias）、`nus`。

## 实验与评测

- **队形：** 2 / 4 / 8 人训练；OOD 队形测试；方形/矩形/圆桌。
- **对照：** CooHOI-*2/4/8 三独立策略；TeamHOI 单策略跨配置更稳（项目页视频）。
- **消融：** Transformer vs MLP 固定维；无 masked AMP 时协作多样性下降。

## 与其他工作对比

| 对比维度 / 工作 | TeamHOI（本文） | CooHOI | [PhysHSI（AMP #15）](./paper-amp-survey-15-physhsi.md) | [MoRE（#08）](./paper-amp-survey-08-more.md) / [Goalkeeper（#13）](./paper-amp-survey-13-humanoid-goalkeeper.md) |
|---|---|---|---|---|
| 队形与可扩展性 | **单策略任意 $N$**（2–8 人训练，OOD 队形零重训泛化） | 每队形（2/4/8）独立策略，无显式队友状态 | 单人 HSI | 单人全身控制 |
| 协作通信机制 | 队友 token $\mathcal{T}_t^i$ + Cross-Attention + 分队形归一化 PPO advantage | 依赖共享物体动力学作隐式耦合 | 不适用 | 不适用 |
| AMP 先验构造 | **$D_{\text{full}}$ + 遮蔽手/前臂的 $D_{\text{mask}}$**，按交互指示 $\sigma(\alpha_t)$ 连续混合 | 单人全身 AMP | 单人–物体 MoCap 先验 | 按步态（MoRE）或身体区域（Goalkeeper）分判别器 |
| 任务与部署边界 | 仿真多智能体协作搬桌（方/矩/圆桌，64 边缘候选接触点） | 仿真协作搬运 | 含真机单人搬箱/坐躺站 | 仿真多样化步态 / 守门动作 |

> **核对边界**：据已读归档（[teamhoi_arxiv_2603_07988.md](../../sources/papers/teamhoi_arxiv_2603_07988.md)），本文定量与视频对照集中在 CooHOI-*2/4/8 独立策略及内部消融（Transformer vs MLP 固定维、去 masked AMP），尚未包含真机多机实测对比。

## 关联页面

- [多智能体强化学习（MARL） ／ Multi-Agent Reinforcement Learning](../methods/marl.md) — 去中心化策略利用队友 token 协作搬运，需核对人数、归一化与队形变化的评测条件。

- AMP 专题：[humanoid-amp-motion-prior-survey.md](../overview/humanoid-amp-motion-prior-survey.md)（#17/19）
- 单人 HSI：[PhysHSI #15](./paper-amp-survey-15-physhsi.md)
- 多判别器家族：[MoRE #08](./paper-amp-survey-08-more.md)、[Goalkeeper #13](./paper-amp-survey-13-humanoid-goalkeeper.md)
- 方法：[amp-reward.md](../methods/amp-reward.md)

## 参考来源

- [teamhoi_arxiv_2603_07988.md](../../sources/papers/teamhoi_arxiv_2603_07988.md)
- [humanoid_amp_survey_17_teamhoi_learning_a_unified_policy_for_cooperativ.md](../../sources/papers/humanoid_amp_survey_17_teamhoi_learning_a_unified_policy_for_cooperativ.md)
- [humanoid_amp_survey_19_catalog.md](../../sources/papers/humanoid_amp_survey_19_catalog.md)
- [wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md)

## 推荐继续阅读

- [TeamHOI 项目页](https://splionar.github.io/TeamHOI/)
- [GitHub: sail-sg/TeamHOI](https://github.com/sail-sg/TeamHOI)
- [arXiv:2603.07988](https://arxiv.org/abs/2603.07988)
