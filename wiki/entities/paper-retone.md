---
type: entity
project_id: retone
arxiv: "2612.38709"
project: https://sorenshi.github.io/retone-project-page/
code: https://github.com/SorenShi/retone
weights: https://huggingface.co/SorenShi/ReTone
tags: [paper, humanoid, motion-tracking, impedance-control, sim2real, hkust-gz, nyu]
status: complete
updated: 2026-12-28
summary: "ReTone 在冻结人形动作跟踪器下方用 50 Hz 动态关节阻抗适配，分离期望阻抗与硬件补偿；BodyShift 五跟踪器平均成功率 79.6%，比调参固定增益少 45.3% 关节 jerk。"
related:
  - ../methods/mit-joint-impedance-mode-tuning.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/sim2real-transfer-workflow.md
  - ../concepts/impedance-control.md
  - ./paper-supermimic.md
  - ./nvidia-sonic.md
  - ./paper-resmimic.md
original:
  - ../../sources/papers/retone-arxiv-2612-38709.md
sources:
  - ../../sources/papers/retone-arxiv-2612-38709.md
---

# ReTone：Adapting Joint Impedance Beneath Frozen Humanoid Motion Trackers

[论文 v1](https://arxiv.org/abs/2612.38709v1) · [项目页](https://sorenshi.github.io/retone-project-page/) · [代码](https://github.com/SorenShi/retone) · [权重与部署资源](https://huggingface.co/SorenShi/ReTone) · [浏览器仿真](https://sorenshi.github.io/retone-project-page/play/)

## 一句话定义

在不修改人形机器人的高层跟踪策略和目标关节位置的情况下，根据本体观测与力矩反馈动态调整关节的刚度、阻尼和前馈力矩，以适应执行器、载荷和命令延迟变化。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| PD | Proportional-Derivative | 电机内环位置/速度反馈 |
| GRU | Gated Recurrent Unit | 每关节独立记忆 |
| DAgger | Dataset Aggregation | 特权教师指导在线分布的模仿训练 |
| PPO | Proximal Policy Optimization | tone 参数的优化 |
| RLS | Recursive Least Squares | 递归最小二乘对照 |
| DoF | Degrees of Freedom | G1 29，自适应 X2 身体 29（总 31） |

## 为什么重要

策略每 20 ms 输出固定位置目标，但驱动器更快地用新鲜的关节位置、速度闭环；若仅在策略更新时加位置或扭矩偏置，不能改变两个策略帧之间的反馈斜率。执行器变弱和载荷变化通常要求更硬的伺服，但延迟却会限制容许刚度。ReTone 不是新的全身动作生成器，而是解决接口层适应的独立模块。

## 核心信息

| 项目 | 核对值 |
|---|---|
| 机构与作者 | 香港科技大学（广州）、纽约大学；Junyu Shi、Yong Sun、Yuyang Xu、Zhiyuan Zhang、Qiang Nie |
| 论文 | arXiv:2612.38709v1，2026-12-23 |
| 策略、适配 | 50 Hz；仿真 MuJoCo 3.3.7 内环 200 Hz（SONIC/HoloMotion/SuperMimic*）或 1 kHz（ScaleBFM/HGPT） |
| 输入 | 每关节 41 维（6运动学、6指令/力矩、10残差、19静态），全局 15 维（IMU、重力、估计速度/足力等）；不是只用本体角度、不读取参考运动 |
| 网络 | 63,491 参数；64 单元共享 GRU 编码器每关节独立状态，四头注意力跨关节融合；三帧标称前向模型估计下一步关节位置/速度变化 |
| 输出 | 每关节 2 个增益修正、1 个前馈预激活；转换为 Kp/Kd 和有界前馈力矩，关节目标保持冻结 tracker 的输出 |
| 实机 | G1 29 DoF，Ethernet 50 Hz 命令 / 1 kHz 状态；X2 Ultra 31 DoF，50 Hz ROS2 HAL，仅 29 身体关节适配 |
| 开源 | MIT 部署和推理代码、六适配器 checkpoint、参考动作，第三方模型独立许可；完整训练及遥操作代码待发布 |

## 核心原理

### 1. 区分期望刚度和实际交付刚度

论文 Eq.1–4 建立双时钟模型：命令每周期保持，内环读取实时 q 与 qdot。命令刚度倍率 κ 经执行器强度 ρ、已安装增益系数 ks 缩放，实际刚度为 ρ·ks·κ·K0。阻尼比倍率 η 也受硬件影响。在线补偿不是扩大电机最大力矩，而是尽可能恢复期望的伺服响应。在无延迟、无饱和并满足可观测性条件下，刚度、阻尼、常量力矩偏差可分别补偿；固定位置/力矩残差只能改变仿射偏置而不能匹配反馈系数。

### 2. Tone 层选择期望阻抗，教师先考虑延迟再补偿

广义动量观察器估计标称模型和驱动力矩无法解释的力，用最近 8 s 的 20 百分位作背景，比较最强四关节归一化残差的相对抬升；tone gate 仅在异常努力增大时提高目标阻抗。简单跟踪误差门控容易因为补偿有效而自行关闭。理论标量模型给出容许刚度与总延迟平方倒数的关系，教师在模拟中利用特权硬件状态约束**交付**刚度，再逆推命令。此标量结果用于启发各 tracker 闭环标定，不能当多关节全局稳定性证明。

### 3. 恢复网络维持补偿

实际部署看不到特权硬件状态。输入包括历史命令、驱动遥测、动量观察器残差和标称前向模型预测误差；共享 GRU 持久化每关节状态，注意力跨关节交换证据。训练用 7,680 episodes DAgger（40×192），tone 和前向模型冻结；输出过滤/限幅以避免瞬时大幅变化。成功恢复后只观察运动的有限窗口会逐渐丢失故障证据，因此记忆与命令相关信号很重要。

```mermaid
flowchart TD
  R["参考动作"] --> T["冻结动作跟踪器 / 50 Hz"]
  S["本体与驱动力矩"] --> T
  S --> O["动量残差与标称前向模型"]
  O --> V["Tone 选择期望阻抗"]
  O --> N["逐关节 GRU + 注意力"]
  V --> N
  N --> C["有界增益与前馈"]
  T --> P["原始关节目标"]
  C --> D["驱动侧快速 PD"]
  P --> D
  D --> S
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant S as FrameAggregator and estimator
  participant T as Frozen tracker
  participant I as Impedance adapter
  participant R as Runner safety layer
  participant B as Robot backend
  S->>T: proprioception and reference
  T->>I: unchanged joint target
  S->>I: state, torque telemetry and history
  I->>R: kp, kd, tau_ff
  R->>B: sanitize command and write
  B-->>S: measured state stream
```

仓库 retone_deploy/deployment.py、runner.py 接入 tracker、estimator、impedance，经过 Safety.sanitize 后发送；impedance.py 将模型训练顺序对齐到机器人顺序，并在 X2 对未适配头部保持原始增益。官方 G1 代码重构版本仅通过模拟/假机器人演练，作者明确没有再次上真机；ScaleBFM 真机时序导致腰部振荡，官方时序修复只在仿真确认。论文原始 SuperMimic* 是作者自己训练的 tracker，而公开部署 checkpoint 是 CuboiLeo 独立复现版本，不能把二者当同一权重。

## 工程实践：评测

BodyShift：354 段来源动作，15,238 场景/跟踪器，每场景三种配对种子，12 s / 600 步；另外 645 无扰动窗口。训练与校准、测试动作分离。成功是完成且不触发 tracker 终止规则，不是人形通用技能成功率。

| 论文 Table I | 原增益 | 调优固定增益 | ReTone |
|---|---:|---:|---:|
| SONIC | 61.4% | 66.4% | 74.1% |
| ScaleBFM | 33.2% | 64.8% | 75.0% |
| HoloMotion | 70.6% | 78.0% | 85.6% |
| HGPT | 68.6% | 78.5% | 85.6% |
| SuperMimic* | 50.8% | 68.3% | 77.7% |
| 五模型平均 | 56.9% | 71.2% | 79.6% |
| 平均关节 jerk rad/s³ | 756 | 1237 | 676 |

实机代表性案例：G1 模拟右腿 40% 强度，原增益下 squat 2.68 s 倒地，ReTone 完成 12 s；右腿命令倍率 2.27，交付估计 0.908 倍标称。X2 使用 3.5 kg 负载与 20 ms 命令延迟完成舞蹈。论文报告单步 G1 5.8–7.5 ms（适配器约 3 ms）、X2 2.5–2.9 ms（适配器 1.1 ms）；不是端到端硬件反馈时间。

## 与其他工作对比

均值复算相对固定增益 jerk 下降 45.31%；jerk 是实测/仿真关节角第三差分，且在终止前统计，不能直接当作执行器安全限值。Table II 的 ResMimic 58.0%、TAM 69.7% 是作者在 50 Hz 的重实现，不等于原论文 TAM 的 1 kHz 版本。固定增益选择时用测试场景筛选，偏向该对照。

## 局限

- 一机器人一跟踪器训练一个适配器，不是任意策略零样本共享；论文没有公布大规模真机统计成功率。
- 实机健康执行器的“弱化”是命令及遥测缩放模拟，并非物理故障，不能扩大力矩上限或保证饱和稳定。
- 载荷持续超过约 6.4 s 时滚动 gate 可能回落；期望与交付不保证一致，延迟教师上限不是运行时硬安全约束。
- 需要有运行时增益命令及力矩遥测的驱动；不同版本、关节映射、τmax、底层时序必须分别验证。真机不应直接注入模拟故障。
- 本次只运行官方无模型 CPU core 测试 19/19（补全实验 JSON 后通过），未跑 GPU/完整 BodyShift/真机；浏览器 demo 是 WASM MuJoCo 物理仿真而非真机。

## 结论

ReTone 的核心不是快速重训动作策略，而是把冻结策略的输出接口与底层阻抗分离。相比仅加 position/torque residual，它可整定反馈斜率，减少不合适的固定增益与故障补偿消失问题。对真实平台仍要区分命令与交付、推理与通信时延、仿真与真实执行器故障，且保留独立安全层。

## 关联页面

- [MIT 关节阻抗](../methods/mit-joint-impedance-mode-tuning.md)
- [全身动作追踪](../methods/whole-body-motion-tracking.md)
- [Sim2Real](../methods/sim2real-transfer-workflow.md)
- [阻抗控制](../concepts/impedance-control.md)
- [SuperMimic](./paper-supermimic.md)
- [SONIC](./nvidia-sonic.md)
- [ResMimic](./paper-resmimic.md)

## 参考来源

- [论文及官方代码权重核查](../../sources/papers/retone-arxiv-2612-38709.md)

## 推荐继续阅读

- [MIT 关节阻抗模式参数整定](../methods/mit-joint-impedance-mode-tuning.md)：区分驱动反馈与上层动作策略。
- [Sim2Real 迁移流程](../methods/sim2real-transfer-workflow.md)：验证模型、时间和安全边界。
