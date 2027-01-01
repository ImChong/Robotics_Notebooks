---
type: method
tags: [humanoid, motion, control]
status: complete
updated: 2027-01-01
summary: "使人形机器人在动态和接触约束下追踪时间对齐的参考全身运动，而非只重放关节角。"
sources:
  - ../../sources/papers/beyondmimic_reading_arxiv_2508_08241.md
original:
  - ../../sources/papers/beyondmimic_reading_arxiv_2508_08241.md
related:
  - ../entities/paper-openmotion.md
  - ../entities/paper-flashmimic.md
  - ../entities/paper-qmimic.md
  - ../entities/paper-retone.md
  - ../concepts/whole-body-tracking-pipeline.md
  - motion-retargeting-gmr.md
  - beyondmimic.md
  - ../tasks/humanoid-locomotion.md
  - ../entities/paper-motif-optical-motion-capture.md
  - ../entities/paper-ura-humanoid.md
---

# Whole-Body Motion Tracking · 人形全身动作跟踪

## 一句话定义

使人形机器人在动态和接触约束下追踪时间对齐的参考全身运动，而非只重放关节角。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| WBC | Whole-Body Control | 协调全身任务和约束 |
| MDP | Markov Decision Process | 定义跟踪中的状态、动作和奖励 |
| PPO | Proximal Policy Optimization | BeyondMimic 使用的策略优化法 |
| PD | Proportional–Derivative Control | 跟踪关节位置设定点的低层环 |

## 为什么重要

人体动作映射后的姿态可能在机器人上碰撞、打滑或超载。分开评估参考是否可行、跟踪是否准确和扰动后能否恢复，才能定位失败来源。

## 主要技术路线（核心机制）

Motion retargeting 生成目标姿态与相位；反馈跟踪器读取参考和本体估计，再产生受限命令。BeyondMimic 通过锚点相对的肢体跟踪保留局部动作形状，允许一定的全局漂移；其第一阶段 PPO 策略输出关节位置设定点由 PD 执行。用于任务生成的潜扩散蒸馏是第二阶段，不能把它当成基本跟踪必要组件。

```mermaid
flowchart LR
    A["参考动作重定向与相位"] --> C["反馈跟踪器"]
    B["本体估计与关节反馈"] --> C
    C --> D["底层执行和限位"]
    D --> E["仿真或真实本体"]
    E --> B
```

**动作相位匹配的双手外载（[Motion2Force](../entities/paper-motion2force.md)）**：先根据参考动作、足底支撑和手臂力矩限制采样加载轨迹，再用这些外力训练跟踪策略。训练期的 critic 读取施加力，不等于部署时的 actor 要读取手部力传感器。

## 工程实践

1. 固定时间基、根节点坐标与接触标签；在参考上先扫关节限位、脚底穿透和自碰撞。
2. 按动作片段比较锚点系与世界系的误差、落脚滑动、失败率、恢复时间，另报执行器饱和与状态估计时延。
3. 从训练范围内参考开始，再单列未见动作、地形和扰动条件；如测试扩散组合，需要单独报告其额外观测与计算开销。

## 局限与风险

锚点相对指标可能掩盖全局航迹漂移；可跟踪若干动作不等于能零样本完成任意技能。BeyondMimic 的部分导航与避障会用动捕定位，不能解释为纯本体感知。

## 关联页面

- [OpenMotion](../entities/paper-openmotion.md)：物理语义合同、确定式回放及策略/动力学预测时域受控消融。

- [QMimic](../entities/paper-qmimic.md)：放大离策略 learner，直接物理仿真全库筛查难例；分别核对训练库零失败、独立模拟器整段及真机。

- [FlashMimic](../entities/paper-flashmimic.md) — FlashMimic：1749D本体+参考输入，50Hz策略与200Hz仿真，比较严格跟踪、根漂移及尾部生存。
- [Humaniom-WBC](../entities/humaniom-wbc.md)：50 Hz 稠密/稀疏跟踪接口、骨盆系四肢误差与 SuperMimic 世界模型镜像一致性；四模式统一参考标签。

- [MimicDuo](../entities/paper-mimicduo.md)：同一可微物理引擎长窗筛查、短窗解析反传，区分 scON 零失败与严格姿态准则。

- [POINSOT](../entities/paper-poinsot.md)：骨盆、双掌、双踝目标与冻结 tracker 连接仿真增广和 5 Hz VLA；50 Hz 位置误差反馈对楼梯闭环有可测贡献，未与动作表示完全解耦。

- [CBWBT](../entities/cbwbt-heuristic-whole-body-tracking.md)：编码智能体离线设计 C/Python 规则与模型控制器、EKF 200 Hz 观测和 iLQR 50 Hz 滚动目标，通用版本验证 14 种身体仿真；不等同严格未见本体真机迁移。

- [ReTone](../entities/paper-retone.md)：冻结跟踪器下方的动态关节阻抗适配。

- [Certified SysId](../entities/paper-certified-sysid-humanoid.md) — 相同动作策略训练的CAD/SysId×DR真机比较。

- [SteerWBC](../entities/paper-steerwbc.md)：低速操作稀疏关键点的精确跟踪；显式全局定位反馈、可变掩码和 50Hz 浏览器 ONNX 接口。

- [SuperMimic 后续八项研究](../overview/supermimic-differentiable-control-part-2.md)
- [路径条件 A3](../entities/paper-path-conditioned-humanoid-motion-priors.md) · [Human, Meta-Human, Humanoid](../entities/paper-human-meta-human-humanoid.md) · [Kin-Π](../entities/paper-kin-pi.md) · [DynaFlow+](../entities/paper-dynaflow-plus.md)

- [AnyShot](../entities/anyshot-humanoid-basketball.md)：人形投篮演示，任务命中率与全身动作跟踪指标需分开。
- [OnCue](../entities/paper-oncue.md)：冻结全身策略，校正外接手臂动作引起的编码器变化。

- [SHADOW](../entities/paper-shadow-humanoid-control.md)：平地参考跨地形跟踪，利用地形与接触梯度学习落脚和起身。
- [ShadowMimic](../entities/paper-shadowmimic.md)：四模态 $\mathrm{SE}(3)$ 世界模型与 R-SHAC 全身跟踪器，并复用同一冻结 44 维本体预测器做 50 Hz 时延补偿与离线执行器辨识重训。

- [DexAnchor：保持身体关系的灵巧人形重定向](../entities/paper-dexanchor.md)：从单目视频重建身手动作，把身体部位之间的接近和接触重定向，而不只追踪孤立关键点。
- [双足侧向稳定：用强化学习调节降阶模型](../entities/paper-bipedal-frontal-plane-stability-rl.md)：让策略根据状态调整摆动腿长度，而保留 Raibert 式侧向落脚控制。
- [Σ-0](../entities/paper-sigma-0.md)：用同一四参考全身跟踪接口执行跨来源示范，并在跟踪滞后时延长动作块。

- [CanonMimic](../entities/paper-canonmimic.md)：把不同人形机器人的观测、动作和机体描述映射到一致的物理约定，再训练形态条件跟踪器。
- [BriLL](../entities/paper-brill-lidar-locomotion.md)：把不可靠的地形绝对高度和局部可走几何分开建模，用机载 LiDAR 支撑感知行走。


- [Zero-Tracker](../entities/paper-zero-tracker.md)：用雅可比双空间接口把同一策略用于不同本体；区分 27 种未见仿真机型和 v2 单台 G1 实机。

- [UpMimic](../entities/paper-upmimic.md)：让同一策略跟踪来自捕捉、文本生成和视频重建的人体交互参考；G1 使用另训策略，仅在仿真中评估。

- [MotionRelay](../entities/paper-motionrelay.md)：以执行时钟接续异步生成的动作参考，保留已提交前缀。

- [Thor2：对齐运动—力先验的人形全身控制](../entities/paper-thor2.md)：在动作跟踪中区分无载精度、外载抗扰和持续接触补偿。

- [StyleWarp](../entities/paper-stylewarp.md)：由少量周期步态构造相位对齐、速度可控的运动参考。

- [HoloMotion-1.5](../entities/paper-holomotion-1-5.md)：共享通才与残差专家的训练预算、参考库覆盖及三个跟踪评测口径。

- [ALV](../entities/paper-alv.md)：用全身跟踪器检查动作词表的可执行性，再以语言与视觉训练流式重规划。

- [SParseToBody](../entities/paper-sparsetobody.md)：冻结稀疏全身跟踪器（骨盆、躯干朝向、双腕与双踝）配合上层智能体闭环计划改写与起点重放验收。

- [全身跟踪管线](../concepts/whole-body-tracking-pipeline.md)
- [GMR 重定向](motion-retargeting-gmr.md)
- [BeyondMimic](beyondmimic.md)
- [人形运动任务](../tasks/humanoid-locomotion.md)

## 参考来源

- [BeyondMimic 一手资料归档](../../sources/papers/beyondmimic_reading_arxiv_2508_08241.md)

## 推荐继续阅读

- [BeyondMimic 原文](https://arxiv.org/html/2508.08241v4)

## 障碍与工作区约束

- [Safety-Conditioned Motion Tracking](../entities/paper-safety-conditioned-motion-tracking.md)：从普通动作追踪器继续训练，显式输入障碍近接信息。

### 近期工作（2026-12-16）

- [从文本直接生成闭环人形动作](../entities/paper-direct-text-humanoid.md)
- [按任务目标调度人形动作跟踪器](../entities/paper-matcha-humanoid.md)
- [用约束强化学习训练人形安全跟踪](../entities/paper-supersafe-humanoid.md)


### 从动作数据到真机跟踪：五项工作的分工

| 工作 | 处理哪一层 | 验证时不要混淆 |
|---|---|---|
| [MOTIF](../entities/paper-motif-optical-motion-capture.md) | 采集身体和手指，给出文本与重定向参考 | 参考数据与身体跟踪完成率不等于手指或真机操作验证 |
| [MooM](../entities/paper-moom.md) | 把视频、动捕、文本和关键帧映射成跨机体参考 | 生成关节轨迹不等于闭环控制 |
| [URA](../entities/paper-ura-humanoid.md) | 用目标机日志校准世界模型，再更新跟踪器权重 | 真机适配与仿真跨机体结果需分列 |
| [MATCHA](../entities/paper-matcha-humanoid.md) | 冻结跟踪器，由上层选择或回退参考帧 | 调度提升不等于跟踪器参数改善 |
| [DIRECT](../entities/paper-direct-text-humanoid.md) | 把本体反馈纳入文本到动作的生成与执行 | 仿真参考跟踪率不等于真机文本任务成功率 |

## 跨技能的运动与意图接口

- [SuperSONIC](../entities/paper-supersonic.md)：共享 64 维运动码和 32 维意图码，让导航、地形通过和拾放共用同一控制器。见正文的动作与意图分工、早期控制器数据重编码，以及附录 F 中分层的执行时钟。
