---

type: entity
tags: [paper, humanoid, amp, motion-prior, teleoperation, whole-body-control, motion-tracking, transformer, sim2real, pndbotics-adam-pro, shanghai-ai-lab, sjtu]
status: complete
updated: 2026-12-07
arxiv: "2602.15060"
venue: "arXiv"
code: https://github.com/zhutengjie/CLOT
summary: "CLOT：闭环全局位姿反馈的长时程全身遥操作——Observation Pre-shift 解耦观测/奖励、Transformer+PPO+AMP，在 Adam Pro 全尺寸人形上实现无漂移 mimicry。"
related:
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-06-cross-embodiment-teleop.md
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../tasks/teleoperation.md
  - ../tasks/loco-manipulation.md
  - ../concepts/motion-retargeting.md
  - ../methods/motion-retargeting-gmr.md
  - ./paper-twist2.md
  - ./paper-twist.md
original:
  - ../../sources/papers/clot_arxiv_2602_15060.md
sources:
  - ../../sources/papers/clot_arxiv_2602_15060.md
  - ../../sources/papers/humanoid_amp_survey_16_clot_closed_loop_global_motion_tracking_for_whol.md
  - ../../sources/papers/humanoid_amp_survey_19_catalog.md
  - ../../sources/sites/clot-project.md
  - ../../sources/repos/clot.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
---

# CLOT

**CLOT**（*Closed-Loop Global Motion Tracking for Whole-Body Humanoid Teleoperation*，arXiv:2602.15060）是上交与上海 AI Lab 提出的 **实时全身人形遥操作系统**：用 **高频全局定位反馈** 闭环同步操作员与机器人位姿，配合 **Observation Pre-shift**、**Transformer** 策略与 **AMP** 运动先验，在 **PNDbotics Adam Pro**（31 DoF）上实现 **长时程无漂移** 全身 mimicry 与 loco-manipulation。

> **官方入口：** 项目页 <https://zhutengjie.github.io/CLOT.github.io/>（论文写作 `CLOT.github.io`）；裸域 clot.github.io **非官方**。

## 一句话定义

CLOT 用高频全局定位反馈闭环同步操作员与机器人位姿，配合 Observation Pre-shift、Transformer 与 AMP，在 Adam Pro 上实现长时程无漂移全身人形遥操作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| IK | Inverse Kinematics | 满足末端/姿态约束求解关节角的运动学逆解 |
| PPO | Proximal Policy Optimization | 常用 on-policy 策略梯度 RL 算法 |
| WBT | Whole-Body Tracking | 全身参考运动跟踪控制接口 |
| CoM | Center of Mass | 质心；全尺寸人形漂移与安全风险的关键量 |

## 为什么重要

- 在 [运动小脑 64 篇技术地图](../overview/humanoid-motion-cerebellum-technology-map.md) 中归类为 **F 跨本体与遥操作**（46/64）：遥操作：闭环全局运动跟踪用于全身遥操作。
- **局部帧跟踪的结构性缺陷**：[TWIST2](./paper-twist2.md) 等便携方案擅长 **局部关节级 mimicry**，但忽视 **全局位姿反馈** 时，长时程必然 **漂移**——对全尺寸人形（高质心）尤危险。
- **闭环全局同步**：OptiTrack 同时捕获人与机 **全局位姿**，在线重定向后单一 **全局身体跟踪策略** 即可兜底上层 VLA/AGI 犯错时的 **身体分布边界**（AMP 专题导读语境）。
- **训练技巧可复用**：**Observation Pre-shift** 把「激进全局纠错」变成 **数据驱动的平滑插值学习**；与 **Transformer 长上下文**、**AMP 风格正则** 组合，在仿真与真机均验证。

## 流程总览

```mermaid
flowchart TB
  subgraph capture [Phase 1：数据与重定向]
    mocap["OptiTrack 120 Hz\n人 + 机全局位姿"]
    ik["Pinocchio 在线 IK\n全身重定向"]
    mocap --> ik
  end
  subgraph train [Phase 2：RL 训练 mjlab]
    pre["Observation Pre-shift\n观测前移 δ、奖励对齐 t"]
    trans["Transformer\nactor-critic"]
    amp["AMP 运动先验"]
    data["20 h 自采人体动作"]
    data --> pre --> trans
    amp --> trans
  end
  subgraph deploy [Phase 3：闭环真机]
    ref["实时重定向参考"]
    pol["策略 50 Hz\n23-D PD 目标"]
    pd["低层 PD 400 Hz"]
    vr["Quest 3 头显\n第一人称反馈"]
    ik --> ref --> pol --> pd
    pd --> adam["Adam Pro 31 DoF"]
    vr --- adam
  end
  train --> deploy
```

## 核心机制（归纳）

### 1）闭环全局遥操作

- **动捕**：OptiTrack **120 Hz** 全身 + Hi5 手套 **60 Hz** 手指。
- **重定向**：**Pinocchio** 解全身 IK（速度级优化 + 安全 clamp）。
- **执行**：策略 **50 Hz** 输出 23 关节 PD 目标；机载 PD **400 Hz**；头载相机 → **Quest 3** 沉浸反馈。

### 2）Observation Pre-shift

- 训练时以概率将 actor 观测中 **未来参考窗口随机前移** $\delta$，但 **跟踪奖励仍对应当前时刻** $t$。
- 迫使策略学习 **跨时间间隙的平滑插值**，避免全局误差大时 **力矩/速度尖峰** 式硬纠。
- **仅训练启用**，部署关闭。

### 3）Transformer + AMP

- **Actor 观测**：未来 10 步目标 + 本体 + 10 步历史（非对称 critic 设计）。
- **Transformer** 对各分量 token 化后 self-attention；大 pre-shift 下 **MLP 难收敛**。
- **复合奖励** $r=\lambda_{\text{style}} r_{\text{amp}}+\lambda_{\text{task}} r_{\text{task}}$：任务跟踪 + 对抗运动先验抑制不自然行为。
- 训练约 **1300 GPU 小时**；自采 **20 h** 人体数据（严格排除踮脚、过大 CoM 偏移等不稳定模式）。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as play.py
  participant B as 任务及配置
  participant C as 仿真环境
  participant D as 策略检查点
  A->>B: 解析任务及回放选项
  A->>C: 创建并加载仿真环境
  A->>D: 恢复训练后的策略
  C->>D: 提供当前观测
  D->>C: 提交控制动作并推进
```

以 CLOT 的 mjlab 回放入口为例，其他训练后端单独启动。

> 核对依据（2026-12-07）：[`zhutengjie/CLOT@efcea1cf`](https://github.com/zhutengjie/CLOT/tree/efcea1cf252d4164ece4d90b6d0e3211b5f1814f) 的 [`README.md`](https://github.com/zhutengjie/CLOT/blob/efcea1cf252d4164ece4d90b6d0e3211b5f1814f/README.md)、[`mjlab/scripts/play.py`](https://github.com/zhutengjie/CLOT/blob/efcea1cf252d4164ece4d90b6d0e3211b5f1814f/mjlab/scripts/play.py)。

## 工程实践

- 部署依赖光学动捕（OptiTrack）全局定位，需动捕室级环境；主真机为 PNDbotics Adam Pro（31 DoF）。
- 训练约 1300 GPU 小时，自采 20 h 人体数据并排除踮脚、过大 CoM 偏移等不稳定模式。
- Pre-shift 仅训练启用、部署关闭；官方入口以项目页为准，勿与 clot.github.io 混淆。

## 常见误区或局限

- **不是纯软件方案**：依赖 **光学动捕全局定位** 与动捕室级部署，便携性不及 PICO 类 [TWIST2](./paper-twist2.md)。
- **平台特定**：主真机为 **Adam Pro**；G1 仿真对比有报告，跨形态迁移需重训。
- **clot.github.io 易混淆**：官方页为 [zhutengjie.github.io/CLOT.github.io](https://zhutengjie.github.io/CLOT.github.io/)。

## 关联页面

- 局部帧便携对照：[paper-twist2.md](./paper-twist2.md)（论文仿真基线）
- 前序跟踪范式：[paper-twist.md](./paper-twist.md)
- AMP 专题：[humanoid-amp-motion-prior-survey.md](../overview/humanoid-amp-motion-prior-survey.md)（19 篇第 16/19）
- 任务：[teleoperation.md](../tasks/teleoperation.md)、[loco-manipulation.md](../tasks/loco-manipulation.md)

## 实验与评测

| 设置 | 要点 |
|------|------|
| G1 仿真 vs TWIST2 | 全局/局部体误差、根/关节误差 **降一个数量级以上**（如 $E_{mgbp}$ 5.094→0.056） |
| Adam Pro 消融 | 仅 Transformer 误差与力矩波动仍大；**pre-shift + AMP** 关键 |
| 大偏差恢复 | 有 pre-shift 时 AMJT / AMDV 波动与平滑度显著优于无 pre-shift |
| 真机长时程 | 多步 loco-manipulation 保持与人 **恒定世界系偏移**；单操作员连续任务 |

## 对比

| 对照对象 | 论文中的差异 | 适用边界 |
|---|---|---|
| TWIST2 等局部坐标跟踪 | CLOT 额外闭环观测人和机器人全局位姿，缓解长时程世界坐标漂移；论文报告 G1 仿真跟踪误差显著下降 | 需要 OptiTrack 全局定位，便携性不如局部跟踪方案 |
| 无 Observation Pre-shift 的全局跟踪 | Pre-shift 在训练时错开观测参考与奖励参考，降低大偏差纠错时的关节力矩、速度尖峰 | 该机制仅在训练期使用 |
| 仅 Transformer 的跟踪器 | CLOT 联合 AMP 运动先验约束动作自然性，论文消融显示组合方案更稳定 | 不能把改善归因于 Transformer 单一组件 |

以上是论文报告的同任务对照，不代表跨平台零样本泛化；详见 [原文归档](../../sources/papers/clot_arxiv_2602_15060.md) 和 [论文](https://arxiv.org/abs/2602.15060)。


## 结论

**闭环全局位姿反馈配合 Observation Pre-shift、Transformer 与 AMP，在 Adam Pro 上实现长时程无漂移全身遥操作。**

1. **局部帧跟踪长时程必漂** — 忽视全局位姿反馈时，全尺寸人形高质心场景尤其危险；OptiTrack 人机全局同步是结构性补丁。
2. **Observation Pre-shift 学平滑插值** — 训练时以概率前移观测窗口 δ、奖励仍对齐当前 t；仅训练启用、部署关闭，避免硬纠尖峰。
3. **Transformer + AMP 组合才稳住** — 大 pre-shift 下 MLP 难收敛；仅 Transformer 误差与力矩波动仍大，pre-shift + AMP 才关键。
4. **仿真相对 TWIST2 误差降一个数量级以上** — 如 $E_{mgbp}$ 5.094→0.056；真机多步 loco-manipulation 保持恒定世界系偏移。
5. **非便携纯软件方案** — 依赖光学动捕室级部署；主真机为 Adam Pro，跨形态迁移需重训。

## 参考来源

- [clot_arxiv_2602_15060.md](../../sources/papers/clot_arxiv_2602_15060.md) — arXiv 一手摘录
- [clot-project.md](../../sources/sites/clot-project.md) — 官方项目页
- [clot.md](../../sources/repos/clot.md) — GitHub 仓库
- [humanoid_amp_survey_16_clot_closed_loop_global_motion_tracking_for_whol.md](../../sources/papers/humanoid_amp_survey_16_clot_closed_loop_global_motion_tracking_for_whol.md)
- [wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md)
- 论文：<https://arxiv.org/abs/2602.15060>

## 推荐继续阅读

- [CLOT 项目页](https://zhutengjie.github.io/CLOT.github.io/)
- [CLOT GitHub](https://github.com/zhutengjie/CLOT)
- [TWIST2（局部帧便携遥操作对照）](./paper-twist2.md)
- [机器人论文阅读笔记：CLOT](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/CLOT__Closed-Loop_Global_Motion_Tracking_for_Whole-Body_Humanoid_Teleoperation/CLOT__Closed-Loop_Global_Motion_Tracking_for_Whole-Body_Humanoid_Teleoperation.html)
- [AMP 专题长文（微信公众号）](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w)
