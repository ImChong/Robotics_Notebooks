---
type: entity
tags: [paper, humanoid, loco-manipulation, proprioception, interactive-perception, reinforcement-learning, sim2real, tu-darmstadt, dfki, tongji]
status: complete
updated: 2026-12-22
project_id: blind-skateboarder
arxiv: "2612.11084"
project: https://aditya.bhatts.org/TheBlindSkateboarder/
original:
  - ../../sources/papers/blind_skateboarder_arxiv_2612_11084.md
  - ../../sources/sites/blind-skateboarder-project.md
sources:
  - ../../sources/papers/blind_skateboarder_arxiv_2612_11084.md
  - ../../sources/sites/blind-skateboarder-project.md
related:
  - ./paper-blind-dexterity.md
  - ./unitree-g1.md
  - ../tasks/loco-manipulation.md
  - ../methods/deepmimic.md
  - ../methods/beyondmimic.md
  - ../methods/ppo.md
  - ../queries/robot-perception-stack-selection-loop.md
summary: "The Blind Skateboarder（arXiv:2612.11084）：八个独立本体策略以足位漏斗课程完成滑板技巧；公开浏览器部署包可核对 850 维 Mount 输入和 29 维动作。"
---

# The Blind Skateboarder：仅凭本体感知的人形滑板技巧

## 一句话定义

**让独立的动作模仿策略学会在活动滑板上主动找足位，再执行技巧，而不是仅从精确参考姿势起步。** 这是 [Blind Dexterity](./paper-blind-dexterity.md) 的独立后续论文，非前作新版。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IMU | Inertial Measurement Unit | 本体惯性反馈 |
| PPO | Proximal Policy Optimization | 非对称策略优化 |
| PD | Proportional-Derivative | 位置目标到控制力矩 |
| ONNX | Open Neural Network Exchange | 浏览器部署模型格式 |
| WASM | WebAssembly | 浏览器仿真和推理运行环境 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 德国人工智能研究中心（DFKI）、达姆施塔特工业大学（TU Darmstadt）、同济大学（Tongji University） |
| 作者 | Aditya Bhatt、Ansh Prakash、João Carvalho、Puze Liu、Jan Peters |
| 原文 | [arXiv:2612.11084v1](https://arxiv.org/abs/2612.11084)，2026-12-07，CoRL 2026 workshop 接收 |
| 平台 | Unitree G1；官网提供浏览器模拟 |
| 控制 | 5 步本体历史、流式参考动作，50 Hz 关节期望位置 |
| 技能 | Mount、Push、Dismount、Manual、Ollie、Shuvit、Kickflip、Walk the Dog；八个独立策略 |

## 为什么重要

接触会使实际关节运动偏离参考；历史中同时保留测量和动作，就可能从动态反应推断移动物体的可用支撑位置。关键不在于直接重建滑板位姿，而在于通过交互获得能执行下一动作的足位。训练中的特权反馈不能当作部署传感器。

## 流程总览

```mermaid
flowchart LR
    Ref["手工参考：机器人和滑板动作"] --> Curriculum["初末 idle + 随机 reset 课程"]
    Curriculum --> Sim["Isaac Lab 仿真"]
    Sim -->|"特权板状态，仅训练"| Critic["Critic 与奖励"]
    Sim -->|"本体历史"| Actor["每一种技巧独立 Actor"]
    Critic -->|"PPO 优化"| Actor
    Ref -->|"参考命令"| Actor
    Actor -->|"50 Hz 关节目标"| PD["PD 与物理交互"]
    PD --> Sim
    Sim -->|"同样的本体历史"| Probe["独立位姿诊断"]
    Actor --> Deploy["MuJoCo 与真机部署"]
```

## 核心原理

- 预备阶段保持平衡，从宽 reset 分布主动收敛到该技巧的窄足位；触发才启动参考相位，结束后再次稳定。没有证据表明八种动作共享同一权重。
- 策略观测不含实时滑板真值、视觉、F/T、触觉或电流测量；训练奖励与 critic 则可使用真实板状态。独立 probe 的板位姿预测用于分析，不作为论文 actor 输入。
- 官网新增闭环串接展示：落脚点不足以立即执行下一技巧时，下一策略先寻找自身前置足位。额外 fall predictor 可触发 Bail；不是把板位姿拼回动作输入。
- 论文 v1 为 Isaac Lab PPO 与 MuJoCo 迁移；新版官网还明确标准化仿真实验采用学习动力学模型路线（SuperMimic/BlinkMimic），不将两批实验的训练配置混写。

## 工程实践：接口与索引

公式和索引依据 2026-12-22 实际取得的官方 **浏览器 Mount** manifest 及 player.js；不能直接视为真机 SDK 或其他技能的统一接口。

| 输入索引（0-based） | 字段 | 单步维数 × 5 |
|---|---|---|
| 0–289 | command：参考关节位置、速度 | 58 × 5 |
| 290–369 | motion_descriptor：动作描述编码 | 16 × 5 |
| 370–399 | motion_anchor_ori_b：参考朝向在机体系的 6D 编码 | 6 × 5 |
| 400–414 | base_ang_vel：角速度 | 3 × 5 |
| 415–559 | joint_pos：相对默认关节位置 | 29 × 5 |
| 560–704 | joint_vel：关节速度 | 29 × 5 |
| 705–849 | actions：上一次动作 | 29 × 5 |

每一字段内部历史从旧到新；一共 850 维，模型输出 29 维 actions；按 manifest 的 action offset / scale 与 policy-to-MuJoCo 映射转为目标位置。Mount 使用 direct 模式，物理 dt=4 ms（250 Hz）、decimation=5（50 Hz 策略），只是浏览器模拟 PD/物理步，不是电机固件频率。

输出下标分组：0–5 左腿、6–11 右腿（hip pitch/roll/yaw、knee、ankle pitch/roll）；12–14 腰 yaw/roll/pitch；15–21 左臂、22–28 右臂（shoulder pitch/roll/yaw、elbow、wrist roll/pitch/yaw）。这些是策略顺序而非总线电机 ID。

## 源码运行时序图

已核对项目页打包发布的 player.js、Mount ZIP manifest。以下为浏览器部署实现的静态代码关系，非训练或真机程序。

```mermaid
sequenceDiagram
    autonumber
    participant U as Play/技能触发
    participant W as explore.js / player.js
    participant M as MuJoCo
    participant P as policy.onnx
    participant S as sidecar.onnx
    U->>W: 创建 iframe，加载物理和策略包
    W->>W: Lg.create / addPolicyBundle
    loop step(dt)
        W->>M: captureProprioceptiveSensorFrame
        alt 达到策略周期
            W->>W: buildObservation
            par Actor 推理
                W->>P: session.run(obs)
                P-->>W: actions
            and Sidecar 诊断
                W->>S: sidecarSession.run(obs)
                S-->>W: board pose / failure_logit
            end
            W->>W: updateCommandedTargetsFromActions
        end
        W->>M: applyTorques / mj_step
        M-->>W: 新物理状态
        opt 自动 Bail 且触发失败阈值
            W->>W: activateRecovery
        end
    end
```

[官方运行入口](https://aditya.bhatts.org/TheBlindSkateboarder/static/play/index.html) 可直接在浏览器选择技能；公开的部署包包含 ONNX 权重和场景，完整训练、真机代码与权重独立再分发条件未核实。未运行本地仿真或真机。

## 实验与评测

论文 §III 的定量评估在 MuJoCo，每项 100 次，非真机成功率。

| 技能 | 成功数 / 100 |
|---|---:|
| Mount | 75 |
| Manual | 89 |
| Ollie | 91 |
| Pop shove-it | 73 |

- 73 次成功 pop shove-it 的诊断位置误差约 11 cm 降到 <2 cm；空中失去接触后升高。此为成功子集。
- 论文图 3：加长 1 m 的板，pop shove-it 在 6 s idle 约 3.3 s 找尾；新版官网另展示 0.79→4.29 m 的 Walk the Dog 仿真，尾部寻找 0.26→10.56 s（分别给予 4/14 s 准备）；不可混作同一个试验。
- 真机八技能定性展示；manual 184 s 单次含一次短暂前轮触地；Kickflip 接板后失衡，不能写成稳定继续滑行。公开街头演示不是受控 100 次成功率。

## 与前作对比

[Blind Dexterity](./paper-blind-dexterity.md) 在四类任务中验证纯本体感知，滑板任务考察登板。The Blind Skateboarder 为八种滑板技巧分别训练策略，并用随机起点课程训练每种技巧在触发前寻找自身足位。两篇论文的成功率应按各自的任务和试验协议解读。

## 结论

**最值得移植的是足位收敛的训练机制，而非只模仿一条成功动作。**

1. 对接触操作保留前次动作和短历史，区分主动探测与被动观察。
2. 训练初始分布应覆盖上一技能的实际落点，触发条件与最终恢复也需评测。
3. 用特权位姿评分辅助训练/分析，不在盲 actor 部署输入中偷渡物体真值。
4. 仿真评价足位收敛、技巧完成和落地稳定性应分开，极端长度试验不等价于真实跨物体泛化。
5. 真机转向、稳定 kickflip、完整序列可靠性仍缺定量验证；不要直接在无保护公共环境复现高动态技能。

## 局限与风险

- 关节残差信息受执行器柔顺度、摩擦和接触模型影响；更换硬件或板材需重新验证。
- 论文没有真机随机试验的分母；网页模拟器不是完整训练复现，公开部署包也不代表权重可自由再分发。

## 关联页面

- [Blind Dexterity](./paper-blind-dexterity.md) — 隐式全身接触感知前作
- [Unitree G1](./unitree-g1.md) — 实验机器人
- [Loco-Manipulation](../tasks/loco-manipulation.md) — 动态全身物体交互
- [DeepMimic](../methods/deepmimic.md) — 参考动作模仿
- [BeyondMimic](../methods/beyondmimic.md) — 动作跟踪基础
- [PPO](../methods/ppo.md) — 强化学习方法
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 以纯本体输入作为对照，了解需要外部视觉时的传感输入与控制接口。
- [Loco-Manipulation 纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [论文原文归档](../../sources/papers/blind_skateboarder_arxiv_2612_11084.md)
- [官网、机构发布与浏览器部署核验](../../sources/sites/blind-skateboarder-project.md)

## 推荐继续阅读

- [完整论文](https://arxiv.org/html/2612.11084v1)
- [项目主页与交互演示](https://aditya.bhatts.org/TheBlindSkateboarder/)
- [DFKI 官方报道](https://www-live.dfki.de/en/web/news/the-blind-skateboarder)
