---
type: entity
project_id: beyond-hitting-2612-03794
arxiv: "2612.03794"
tags: [paper, humanoid, badminton, reinforcement-learning, motion-prior, whole-body-control, phybot]
institutions: [phybot]
status: complete
updated: 2026-12-24
summary: "Beyond Hitting 用三类对抗运动先验学习互补挥拍，用任务条件化选择器与落区指令协同决定怎么打、打到哪里。"
related:
  - ./paper-freestrike.md
  - ../methods/amp-reward.md
  - ../tasks/loco-manipulation.md
  - ./paper-notebook-humanoid-whole-body-badminton-via-multi-stage-re.md
original: ../../sources/papers/beyond-hitting-arxiv-2612-03794.md
sources:
  - ../../sources/papers/beyond-hitting-arxiv-2612-03794.md
---

# Beyond Hitting：从多样化人形羽毛球技能到定向回球

**英文原题：** Beyond Hitting: Learning Diverse Humanoid Badminton Skills with Targeted Return Control

**作者与机构：** Chenhao Liu、Ningyuan Tian（共同一作）、Leyun Jiang、Kairan Yao、Jincheng Fu、Yu Zhang、Xiaoyu Ren；动易科技（Phybot Technology Co., Ltd，广州）。

**一手资料：** [论文全文 v1](https://arxiv.org/html/2612.03794v1) · [PDF](https://arxiv.org/pdf/2612.03794v1) · [作者项目与演示](https://beyond-hitting.github.io/)。

## 一句话定义

同一来球往往不止一种打法。Beyond Hitting 用运动先验学会三种挥拍，再让模型根据落区、来球与机器人位置选一招，同时让全身策略调整步法与拍面，把球送往指定区域。

## 英文缩写速查

| 缩写 | 英文 | 含义 |
|---|---|---|
| AMP | Adversarial Motion Priors | 通过判别器学习各类挥拍的运动风格奖励 |
| PPO | Proximal Policy Optimization | 优化全身关节位置策略 |
| EKF | Extended Kalman Filter | 由观测估计球状态并生成截击预测 |
| VSR / RSR | Valid Strike Rate / Return Success Rate | 有效击球比例 / 同时有效击球且落入指定区的比例 |
| HpR | Hits per Rally | 每回合的平均有效击球数 |

## 为什么重要

打得到球不等于控制得住落点。表 II 的无回球目标对照里，仿真有效击球率更高，目标回球率却骤降。训练、选招和验收都必须把「接触到」与「落到目标区域」分开。

## 核心机制

```mermaid
flowchart TD
    A["2 分 44 秒重定向动作参考"] --> B["三个独立 AMP：头顶、低手正手、低手反手"]
    B --> C["训练统一全身 PPO；训练支持域可重叠"]
    D["退火课程：移动、击球、定向回球"] --> C
    C --> E["三种技能在同一来球与落区下分别 rollout"]
    E --> F["学习 21 维任务上下文到三个技能效用"]
    G["动捕与 EKF：高低截击候选"] --> H["每次来球选一次技能并锁定"]
    F --> H
    I["五选一落区指令"] --> H
    I --> J["全身策略输出 24 关节期望位置"]
    H --> J
    J --> K["500 Hz 关节 PD 执行"]
```

1. **学会三种挥拍。** 头顶、低手正手和低手反手各有独立的 AMP 判别器。训练时允许有重叠的截击支持域；这些区域用来采样，不是实机按坐标硬切招式的规则。部署时 actor 接收本体状态、截击预测、技能编号和落区指令，判别器不参与运行。
2. **把落区写进训练目标。** 从移动到位、按时击球，再过渡到五个矩形落区的一热指令。有效击球后以简化碰撞和球体气动模型估计落点；区内同奖，区外按距矩形的距离衰减。奖励不是最小化到区域中心的误差，实机也不读取未来落点。
3. **按任务选打法。** 约 30 万次仿真技能试击拟合三路效用，监督目标是击球奖励乘回球奖励。高截击候选对应头顶打法，两种低手打法共享低候选。选择器结合落区和机器人状态逐球取最高效用，挥拍过程中保持技能编号，不把每一帧当作一次独立的选招。

## 评测与对比

| 口径 | 作者报告 | 读数注意 |
|---|---|---|
| Isaac Gym 定向回球（表 II） | VSR 88.9%，RSR 81.5%，有效击球的平均落点到目标中心距离 0.450 m | 来球从训练时生成的轨迹抽样；不代表未见真实发球 |
| 仿真消融（表 II） | 去掉学习型选择器：RSR 74.0%，HpR 19.0；完整系统：RSR 81.5%，HpR 52.7 | HpR 来自双方使用同策略且均瞄准中区的独立对打试验 |
| 真机定向回球（表 II–III） | VSR 81.0%，RSR 25.5%，平均落点误差 1.218 m | 每个目标区约 40 个来球；纵向距离可调，横向控制更弱 |
| 真机人机对打（§V-C） | 与三位搭档分别出现超过 40 拍的回合；表 II 平均 11.772 拍 | 固定对方中区，便于人回球；不是五区定向回球成功率，也不是比赛胜率 |

## 结论

**面向人形羽毛球的定向回球必须把「能击中球（VSR）」和「落入目标区（RSR）」分开优化与验收。**

1. **逐球锁定技能选择，避免帧级抖动** — 将高层技能效用选择器与底层 500 Hz 关节位置策略分离，按来球截击候选和落区指令一球一选。
2. **分开评估有效击球与落区控制** — 仿真消融中无选择器基线已有 74.0% RSR，学习型选择器主要提升连续回合与选招稳定性（HpR 由 19.0 升至 52.7）。
3. **不以仿真回球率替代真机定向精度** — 真机 VSR 保持 81.0%，但 RSR 降至 25.5%、落点误差达 1.218 m，需单独校准 EKF 预测与拍球碰撞动力学。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践与局限

- 真机为 1.35 m、24 自由度人形，使用标准全尺寸球拍；在 8 m × 5 m 的试验场内由八台动捕相机跟踪机器人与球。论文的约 4.4 m × 4.4 m 指截击工作空间，不是标准单打全场覆盖。
- 复现时优先分别验收截击预测误差、有效击球、目标落区和连续回合；特别记录早期 EKF 预测误差与统一碰撞参数导致的落区偏差。实机定向控制结果不能用仿真的 81.5% 代替。
- 官方项目页标记代码待发布，未确认权重与数据开放。本页 Mermaid 是依据原文的机制图，不是源码运行时序；未复跑。论文也未展示脱离动捕或含扣杀的竞技能力。

## 关联页面

- [FreeStrike](./paper-freestrike.md)：以容许多解和前置条件门控协调平衡、触球与出球效果；不同的仿真和真机评测协议不能直接比较。

- [AMP 风格奖励](../methods/amp-reward.md)：本文按技能拆分判别器，不使用一条逐帧参考强制追踪。
- [移动操作任务](../tasks/loco-manipulation.md)：这里的动态接触需要同时协调下肢赶位、躯干平衡和持拍末端。
- [Phybot 前作：退火课程羽毛球](./paper-notebook-humanoid-whole-body-badminton-via-multi-stage-re.md)：旧论文采用单一全身控制策略；本文是另一个论文身份，新增多技能与落区联合控制。

## 参考来源

- [一手资料归档与实验核对索引](../../sources/papers/beyond-hitting-arxiv-2612-03794.md)。
- [动易科技官网](https://www.phybot.tech/)（团队名称核对）。

## 推荐继续阅读

先看[图 2](https://arxiv.org/html/2612.03794v1#S3.F2) 和 [§IV](https://arxiv.org/html/2612.03794v1#S4) 区分训练与部署，再核[实验与限制](https://arxiv.org/html/2612.03794v1#S5)。
