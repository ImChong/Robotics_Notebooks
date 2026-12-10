---
type: entity
tags: [paper, humanoid, amp, locomotion, fall-recovery, unitree-g1, isaac-lab, ppo, sim2real, lafan1, hku]
status: complete
updated: 2026-12-08
arxiv: "2605.18611"
original:
  - ../../sources/papers/unified_walk_run_recovery_sdamp_arxiv_2605_18611.md
related:
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ./paper-amp-survey-08-more.md
  - ./paper-adaptive-humanoid-control.md
  - ./paper-adp.md
  - ../methods/amp-reward.md
  - ../tasks/locomotion.md
  - ../tasks/balance-recovery.md
  - ./unitree-g1.md
  - ./amp-mjlab.md
  - ./lafan1-dataset.md
  - ./paper-heracles-humanoid-diffusion.md
  - ./paper-host-humanoid-standingup.md
  - ../queries/humanoid-motion-tracking-method-selection.md
sources:
  - ../../sources/papers/unified_walk_run_recovery_sdamp_arxiv_2605_18611.md
  - ../../sources/repos/amp_mjlab.md
  - ../../sources/papers/humanoid_amp_survey_10_unified_walking_running_and_recovery_for_humanoi.md
  - ../../sources/papers/humanoid_amp_survey_19_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md
  - ../../sources/papers/adp_arxiv_2607_03454.md
summary: "SD-AMP（arXiv:2605.18611）用投影重力门控在训练期切换 recovery 与速度条件 locomotion 两个 AMP 判别器，三条 LAFAN1 参考即让 Unitree G1 单策略统一走、跑与俯卧/仰卧起身，真机 50 Hz ONNX 无运行时模式切换。"
---

# SD-AMP：统一走、跑与起身的对抗运动先验

**State-Dependent Adversarial Motion Priors（SD-AMP）** 是香港大学（HKU）团队提出的统一人形控制框架（arXiv:2605.18611，2026）：在 **Unitree G1** 上用 **PPO + 状态相关 AMP** 训练**单一策略**，覆盖行走、跑步与 **俯卧/仰卧** 跌倒恢复，真机验证且**部署期无需显式模式命令**。核心是把经典 [AMP](../methods/amp-reward.md) 的全局参考分布换成**训练期投影重力门控**，使 recovery 与 locomotion 各走独立判别器。

## 一句话定义

**通过训练期投影重力门控（$|g_z + 1| > 0.6$）切换跌倒恢复判别器与速度条件运动判别器，仅用三条 LAFAN1 参考动作即可让 Unitree G1 单一 50 Hz ONNX 策略无缝覆盖走、跑与跌倒起身。**

## 核心信息

| 项 | 内容 |
|----|------|
| **作者** | Yidan Lu, Yichao Zhong, Liu Zhao, Wanyue Li, Peng Lu（通讯） |
| **机构** | The University of Hong Kong（香港大学） |
| **平台** | Unitree G1 真机 + Isaac Lab 仿真 |
| **方法** | PPO + **State-Dependent Adversarial Motion Priors**（双判别器 + 固定重力门控） |
| **任务** | 行走、奔跑、**俯卧/仰卧** 跌倒恢复（统一策略，无部署 FSM） |
| **开源** | **未开源**（无官方仓库）；工程对照 [AMP_mjlab](./amp-mjlab.md)（单判别器，非双判别器实现） |

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| ONNX | Open Neural Network Exchange | 跨框架神经网络模型交换格式 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| PD | Proportional–Derivative | 关节位置/阻抗底层控制，策略输出常为其 setpoint |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| PPO | Proximal Policy Optimization | 人形/足式 locomotion 中最常用的 on-policy 策略梯度算法 |
| MoCap | Motion Capture | 动作捕捉，参考动作与演示数据的主要来源 |

## 为什么重要

- **少参考、多行为：** 仅 **3 条 LAFAN1** retarget 片段（walk / run / fallAndGetUp）即可正则化完整行为集，说明 **recovery 与 locomotion 先验的结构分离** 有时比参考多样性更关键。
- **消灭部署 FSM：** 与模块化「走控 + 跑控 + 起身控 + 手调切换」相比，硬件 rollout 展示 **recovery → walk → run** 连续序列，同一冻结 ONNX（50 Hz）。
- **与工程线对照：** [AMP_mjlab](./amp-mjlab.md) 在 mjlab 上用统一判别器 + 分区参考；本文用**双判别器 + 固定重力阈值**，理论化「何时用哪种 prior」。
- **与 Heracles 互补：** [Heracles](./paper-heracles-humanoid-diffusion.md) 用扩散中间件改参考；本文在 **单策略 AMP+RL** 内解决问题——选型见 [人形运动跟踪方法选型](../queries/humanoid-motion-tracking-method-selection.md)。
- **与 ADP 正交：** [ADP](./paper-adp.md) 改的是先验 **特征空间**（动力学 vs 运动学）；SD-AMP 改的是 **regime 门控**（recovery vs locomotion）。抗扰 + 起身统一时可组合思考。

## Survey 坐标（策展索引）

### 在 AMP 运动先验专题 19 篇中

| 字段 | 内容 |
|------|------|
| 编号 | 10/19 |
| 分组 | 02 人形走跑 |
| 索引来源 | [具身智能研究室 · AMP 运动先验专题长文](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w) |

策展导读称此文 **「最贴近人形 AMP 未来」** 之一。同纵深对照：[MoRE #08](./paper-amp-survey-08-more.md) 按 **gait command** 路由多判别器 + 深度地形，SD-AMP 按 **倾角** 路由 recovery/loco、**无步态命令**；多技能姊妹篇见 [AHC #11](./paper-adaptive-humanoid-control.md)。

## 流程总览

```mermaid
flowchart TB
  subgraph train [训练期：共享 actor + 门控 AMP]
    obs["观测 o_t<br/>4×96 维历史 → 384 维"]
    gate{"门控 g(s_t)<br/>|g_z+1| > 0.6 ?"}
    recD["D_rec<br/>fall-recovery 参考"]
    locoD["D_loco(·|v̂_t)<br/>walk/run 混合参考"]
    ampR["R_AMP 分支奖励"]
    taskR["任务奖励 R_t<br/>速度 / 平滑 / 姿态 / 能耗"]
    ppo["PPO 更新 π_θ"]
    obs --> gate
    gate -->|倾角大 ~37°| recD --> ampR
    gate -->|直立| locoD --> ampR
    ampR --> ppo
    taskR --> ppo
  end
  subgraph deploy [部署期：无门控逻辑]
    onnx["冻结 ONNX π_θ<br/>50 Hz"]
    hw["Unitree G1 真机 PD"]
    onnx --> hw
  end
  ppo --> onnx
```

## 核心机制（归纳）

### 1）双判别器 + 速度条件 locomotion

- **Recovery 判别器** $D_\phi^{\mathrm{rec}}$：只吃跌倒–起身转移。
- **Locomotion 判别器** $D_\phi^{\mathrm{loco}}(s_t,s_{t+1}\mid \hat{v}_t)$：$\hat{v}_t=\min(v_x^{\mathrm{cmd}}/v_{\max},1)$，参考采样以 $(1-\hat{v}_t)$ / $\hat{v}_t$ 在 walk / run clip 间混合——**单网络覆盖全速域**，无需 walk/run 两套判别器。

### 2）固定重力门控（仅训练期）

$$
z_t = \begin{cases}
\mathrm{rec} & |g_z+1|>0.6 \\
\mathrm{loco} & \text{otherwise}
\end{cases}
$$

$g_z$ 为投影重力 $z$ 分量；阈值落在经验分布低占用区，作者强调**无需学习门控**。跌倒态转移在训练中持续路由到 $D^{\mathrm{rec}}$，故**无需单独 recovery 训练阶段**。

### 3）观测、训练与真机

- **动作：** 29 维关节目标位置 + PD；与 [AMP_mjlab](./amp-mjlab.md) 同类接口叙事。
- **仿真：** Isaac Lab + PPO，$\lambda_{\mathrm{amp}}=0.5$。
- **速度域：** 正常模式约 $[-0.5,1.0]$ m/s；快速模式（操作员启用）约 $[-1.5,3.0]$ m/s——后者为**安全相关显式操作**，非行为 mode ID。

## 常见误区

1. **门控在部署运行：** 式 (5) 仅用于**训练时选判别器**；推理时策略已内化，不读 $g_z$ 做切换。
2. **三条参考 = 能力上限：** 论文主张的是**先验分离**而非 MoCap 规模；换平台仍需 retarget 与任务奖励调参。
3. **SD-AMP = Selective AMP：** [Selective AMP](../../sources/papers/multi-gait-learning.md) 按**步态周期 vs 高动态**决定是否加 AMP；本文按**机体是否跌倒**切换**不同判别器**。

## 开源状态（步骤 2.5 核查，2026-09-20）

| 资源 | 状态 |
|------|------|
| arXiv | <https://arxiv.org/abs/2605.18611> |
| 官方代码 | **未发布** — arXiv HTML / abs **无** GitHub、Hugging Face 或项目页 Code 链 |
| **第三方 code** | [AMP_mjlab](./amp-mjlab.md)（[`ccrpRepo/AMP_mjlab`](https://github.com/ccrpRepo/AMP_mjlab)）— **已开源**；工程侧 **统一 walk/run/recovery 单策略**，**单 AMP 判别器 + WalkRun/Recovery 分区参考**；**未实现** 本文 **双判别器 + \(\|g_z+1\|>0.6\) 重力门控** |

## 工程实践

- **训练配置：** Isaac Lab 并行仿真 + PPO，单帧 96 维本体观测（4 帧历史堆叠为 384 维），输出 29 维关节目标角经底层 PD 执行；仅需 LAFAN1 的 `walk1_subject1`、`run1_subject2` 与 `fallAndGetUp2_subject2` 三条重定向片段。
- **部署边界：** 训练收敛后导出为 50 Hz ONNX 在 Unitree G1 板载 C++ FSM 运行；推理阶段无需运行判别器或显式切换行走/起身模式。
- **第三方工程参照：** [`ccrpRepo/AMP_mjlab`](https://github.com/ccrpRepo/AMP_mjlab)（[`6c7a2947`](https://github.com/ccrpRepo/AMP_mjlab/tree/6c7a2947fccc973e4af8e6d90e550400f1b6fcfc)）提供了 `mjlab` + `rsl_rl/algorithms/amp_ppo.py` 的单判别器统一走跑起身实现及 `ccrpRepo/wbc_fsm` 部署接口。

## 源码运行时序图

**待核对**。已通读 `arXiv:2605.18611v1` 全文，作者未发布官方训练与部署代码仓库；表格中的第三方 [`ccrpRepo/AMP_mjlab`](https://github.com/ccrpRepo/AMP_mjlab)（[`6c7a2947`](https://github.com/ccrpRepo/AMP_mjlab/tree/6c7a2947fccc973e4af8e6d90e550400f1b6fcfc)）实现的是 `AMPPPO` 单判别器 + 延迟重置策略（详见 [AMP_mjlab](./amp-mjlab.md)），未实现本文双判别器与投影重力门控，故本页不以第三方仓替代官方时序图。

## 局限与风险

- **无官方代码：** 无法独立复现原论文的双判别器超参与 Isaac Lab 域随机化细节；安全加速模式（`[-1.5, 3.0]` m/s）需操作员显式开启。
- **状态判据依赖倾角阈值：** $|g_z+1|>0.6$（约 37°）假设典型直立与跌倒姿态可分，遇斜坡或受外力卡住时仍需配合安全保护壳。

## 实验与评测

| 维度 | 要点（论文报告） |
|------|------------------|
| **仿真** | Isaac Lab + PPO；$\lambda_{\mathrm{amp}}=0.5$；4×96 维历史观测 → 384 维；29 维关节目标 + PD |
| **速度跟踪** | 正常模式约 **$[-0.5, 1.0]$ m/s**；快速模式（操作员显式启用）约 **$[-1.5, 3.0]$ m/s** |
| **恢复** | **俯卧（prone）与仰卧（supine）** 跌倒后起身，并与 walk→run **同一冻结策略** 连贯执行 |
| **部署** | 50 Hz **ONNX** C++ 推理；**无** sim2real 额外微调叙述（标准域随机化） |
| **参考数据** | LAFAN1 三条 retarget：`walk1_subject1`、`run1_subject2`、`fallAndGetUp2_subject2` |

定量 ablation 与完整曲线见 [arXiv HTML](https://arxiv.org/html/2605.18611v1) 与 PDF。

## 结论

**真正重要的是训练期按跌倒态切换两套 AMP 先验；部署期无门控、无需 mode 命令，三条 LAFAN1 参考换的是先验分离而非数据规模神话。**

1. **门控只在训练选判别器** — \(|g_z+1|>0.6\)（约倾角 **~37°**）路由到 \(D^{\mathrm{rec}}\)，否则走速度条件 \(D^{\mathrm{loco}}\)；推理 ONNX **不读** \(g_z\)，策略已内化。
2. **单 locomotion 判别器覆盖全速域** — \(\hat{v}_t\) 在 walk/run clip 间混合采样，不必为走/跑各训一套判别器。
3. **无需单独 recovery 训练阶段** — 跌倒转移持续进 \(D^{\mathrm{rec}}\)，与走跑共享同一 actor。
4. **速度域要当安全开关读** — 正常约 \([-0.5,1.0]\) m/s；快速约 \([-1.5,3.0]\) m/s 是操作员显式启用，不是行为 mode ID。
5. **三条参考 ≠ 能力上限** — 主张是先验分离；换平台仍需 retarget 与任务奖励调参。
6. **别与 Selective AMP 混名** — Selective 按步态周期/高动态决定是否加 AMP；SD-AMP 按是否跌倒切换**不同判别器**；`AMP_mjlab` 是单判别器工程对照，非官方实现。

## 与其他工作对比

- 正文已给出与相邻路线 / baseline 的 **定性对照**；定量表格与 ablation 见原文（[参考来源](#参考来源)）。
- **[HoST](./paper-host-humanoid-standingup.md)（arXiv:2502.08378）** 专注**无 MoCap 的纯起身**与**墙/台/坡等非地面初始姿态**；SD-AMP 则用 **AMP 先验**把 **locomotion + recovery** 压进**单策略**。二者可组合理解：HoST 提供「站起来」子技能，SD-AMP 提供「站起来后继续走跑」的统一 prior。

## 参考来源

- [Unified Walking, Running, and Recovery…（arXiv:2605.18611）](../../sources/papers/unified_walk_run_recovery_sdamp_arxiv_2605_18611.md)
- [AMP_mjlab 第三方工程对照](../../sources/repos/amp_mjlab.md)
- Peng et al., *AMP: Adversarial Motion Priors* (2021) — 方法基线
- Harvey et al., *LAFAN1* (2020) — 三条参考动作来源
- [SPRINT（arXiv:2605.28549）](../../sources/papers/sprint_arxiv_2605_28549.md) — 五条 LAFAN1 参考 + 频谱先验，G1 冲刺 6 m/s
- [humanoid_amp_survey_10_unified_walking_running_and_recovery_for_humanoi.md](../../sources/papers/humanoid_amp_survey_10_unified_walking_running_and_recovery_for_humanoi.md) — AMP 专题策展摘录
- [humanoid_amp_survey_19_catalog.md](../../sources/papers/humanoid_amp_survey_19_catalog.md) — AMP 专题总表
- [wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md) — 微信公众号编译导读

## 关联页面

- [AMP & HumanX](../methods/amp-reward.md)、[Locomotion](../tasks/locomotion.md)、[Balance Recovery](../tasks/balance-recovery.md)
- [Unitree G1](./unitree-g1.md)、[AMP_mjlab](./amp-mjlab.md)、[LAFAN1](./lafan1-dataset.md)
- [Heracles](./paper-heracles-humanoid-diffusion.md)、[ADP](./paper-adp.md)、[SPRINT](./paper-sprint-humanoid-athletic-sprints.md)、[人形运动跟踪方法选型](../queries/humanoid-motion-tracking-method-selection.md)
- [AMP 运动先验专题](../overview/humanoid-amp-motion-prior-survey.md)（本文 #10/19）、[MoRE #08](./paper-amp-survey-08-more.md)、[AHC #11](./paper-adaptive-humanoid-control.md)

## 推荐继续阅读

- [arXiv:2605.18611 HTML](https://arxiv.org/html/2605.18611v1) — 方法细节与硬件 Fig.2
- [AMP 项目页](https://xbpeng.com/projects/AMP/index.html) — 对抗运动先验背景
- [Isaac Lab 文档](https://isaac-sim.github.io/IsaacLab/) — 论文训练环境
