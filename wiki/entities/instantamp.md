---
type: entity
project_id: instantamp
code: https://github.com/RoboticsResearchHubVN/InstantAMP
tags: [humanoid, locomotion, reinforcement-learning, world-model, mujoco, unitree-g1]
status: complete
updated: 2026-12-09
summary: "InstantAMP 用 JAX + MuJoCo Warp 的可微世界模型和两套对抗运动先验训练 G1 平地速度跟踪与跌倒起身，区分作者的单种子训练计时、编译成本和离线评测。"
original:
  - ../../sources/repos/instantamp.md
sources:
  - ../../sources/repos/instantamp.md
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/amp-reward.md
  - ../methods/model-based-rl.md
  - ./paper-supermimic.md
  - ./instanttrack.md
  - ./instantacp.md
---

# InstantAMP：可微世界模型加速人形行走与起身 | Fast Humanoid Locomotion and Get-Up with a Differentiable World Model

## 一句话定义

InstantAMP 是 Unitree G1 29 关节的仿真训练配方：用真实的**仿真器转移**拟合世界模型，在模型内把任务奖励和行走／起身两路 [AMP 风格奖励](../methods/amp-reward.md) 的梯度传回策略。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| AMP | Adversarial Motion Priors | 用专家和机器人动作窗口训练风格判别器 |
| BPTT | Backpropagation Through Time | 沿想象轨迹反传解析梯度 |
| PPO | Proximal Policy Optimization | 给策略梯度补入近期仿真采样 |
| EMA | Exponential Moving Average | 保存并评估平均策略权重 |
| ODE | Ordinary Differential Equation | 积分策略输出的动作增量 |

## 为什么重要

它把 [人形运动控制](../tasks/humanoid-locomotion.md) 的速度指令、风格和跌倒恢复放到同一个任务中，与只跟踪指定示范的 [InstantTrack](./instanttrack.md) 不同。用它可以研究 [基于模型的强化学习](../methods/model-based-rl.md) 如何利用可微风格奖励，而不是把训练速度快直接等同于控制鲁棒。

## 核心原理

- 仿真 200 Hz、策略 50 Hz；四帧本体感知、命令和上一动作形成 384 维输入。默认落地初态占重置的 20%，最多给 5 秒起身。
- 两个 WGAN-GP 判别器分别用 10 帧行走／跑步、起身窗口训练；站立指令不加行走风格奖励，起身先验只在该回合尚未起身时生效。
- 三层宽 512 的世界模型用 8 步开环损失拟合，策略在 48 步想象轨迹上用 BPTT 和 critic 尾值更新。默认约 10% 采集环境供 PPO，并对其梯度做范数缩放；这不是 100% 模型内训练，也不是对 MuJoCo Warp 本身求导。
- 默认 ODE 动作头输出有限幅的相对增量；重新部署时必须保留相同关节顺序、历史和归一化。

```mermaid
flowchart LR
  D["行走与起身示范"] --> A["两路 AMP 判别器"]
  P["速度控制策略"] --> S["并行 MuJoCo Warp 仿真"]
  S --> B["仿真转移与近期动作窗口"]
  B --> W["拟合 8 步世界模型"]
  B --> A
  W --> I["48 步想象 + critic 尾值"]
  A --> I
  I --> G["BPTT 与 PPO 梯度组合"]
  B --> G
  G --> P
```

## 工程实践

先核对 G1 MJCF、50 Hz 序列及 xyzw 约定，再分开记录编译、训练和评估。外部动作配方为 30 段行走/跑步约 156 秒和 6 段 LAFAN1 起身约 935 秒，动作数据不随仓库提供。依赖声明列出 Python 3.11、JAX 0.7.2、MuJoCo Warp 3.17.0 与 Warp 1.19.0；应据驱动与 CUDA 版本选择环境。训练输出日志和 EMA/live 权重，评估脚本写 `eval.jsonl`，可按直立移动和倒地重启分别汇总。

## 源码运行时序图

对齐 [`RoboticsResearchHubVN/InstantAMP`](https://github.com/RoboticsResearchHubVN/InstantAMP)（`9fc80310`）：

```mermaid
sequenceDiagram
  participant T as instantamp.train
  participant S as sim.py
  participant B as buffer.py
  participant A as AMP 与世界模型
  participant E as instantamp.evaluate
  loop 训练迭代
    T->>S: 采样关节动作并步进
    S-->>T: 返回状态转移与终止信息
    T->>B: 写入近期转移
    B-->>T: 提供模型和判别器训练窗口
    T->>A: 拟合并生成可微想象轨迹
    A-->>T: 返回 BPTT 梯度与价值训练样本
    T->>T: 组合可选 PPO 梯度并更新 EMA
  end
  T-->>E: 保存可评估的 checkpoint
  E->>S: 独立运行评估 rollout
```

官方固定版本的评估默认用 EMA 检查点、1,024 环境和每检查点 20 秒，速度误差只累计直立样本；完成回合的跌倒与起身按直立和倒地初态分开统计。它不是在线真机评测。

### 作者报告的结果

RTX 5090、4096 环境、单种子，训练前另有 146 秒编译：30 分钟时完成回合平均 935/1000 步、跌倒终止占 10%、归一化线速度奖励 0.73、倒地起始恢复 27/33；60 分钟对应 993 步、1%、0.80、20/20。0.73 是奖励项而非速度误差。README 的另一套 8192 环境评测图报告 30/60 分钟速度误差约 0.45/0.35 m/s，不能拿来解释上面同次试验。

## 局限

本次仅阅读源码与作者报告，未重跑训练。没有看到该提交内附训练权重，也没有看到本配方的真机结果。对设备复现要另外固定命令分布、地板重置比例、种子、编译和评估计时；上下限、接触和自碰撞不能靠仿真结果替代实测。

## 关联页面

- [SuperMimic AMP](supermimic-amp-jonnyding.md) 与 [TrackerLab SuperMimic](trackerlab-supermimic.md)：不同项目，训练后端、参考监督与评测协议不可互换。


- [SuperMimic](./paper-supermimic.md)：世界模型与解析策略梯度的上游方法。
- [AMP 奖励](../methods/amp-reward.md)：区分判别回报与逐帧动作追踪。
- [instantACP](./instantacp.md)：同组织的感知接触规划，任务与指标不同。

## 参考来源

- [官方源码、README 和许可归档](../../sources/repos/instantamp.md)

## 推荐继续阅读

从 [行为基础模型路线 Stage 1](../../roadmap/depth-bfm.md) 看数据管线，再比较 [基于模型的强化学习](../methods/model-based-rl.md) 与常规仿真 PPO 的采样和梯度成本。
