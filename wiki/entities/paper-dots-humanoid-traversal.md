---
type: entity
project_id: dots-humanoid-traversal
tags: [paper, humanoid, perceptive-locomotion, parkour, reinforcement-learning, diffusion, motion-prior, unitree-g1, kaist, lg-electronics]
institutions: [kaist, lg-electronics]
authors: [Haecheol Park, Hyunho Noh, Jaehong Kim, Kamin Lee, Hyoeun Kim, Beomjoon Kim]
status: complete
updated: 2027-01-02
arxiv: "2612.49972"
project: https://dots-humanoid.pages.dev/
summary: "DOTS 从五段 23.3 秒孤立动作的成功追踪轨迹获得示范和冻结风格奖励，以 FastSAC 和奖励选择回放学习单一越障策略；十障碍随机仿真课程完成率 91.57%，未验证真机。"
sources:
  - ../../sources/papers/dots_arxiv_2612_49972.md
original:
  - ../../sources/papers/dots_arxiv_2612_49972.md
related:
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../methods/smp.md
  - ./paper-hrl-stack-22-perceptive-humanoid-parkour.md
---

# DOTS：从孤立越障示范学习连续人形运动

## 一句话定义

用极少量孤立越障动作引导非策略强化学习，不要求运行时跟踪固定参考轨迹，而是学习同一策略处理障碍几何改变和连续动作交接。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DOTS | Demonstration-Guided Humanoid Obstacle Course Traversal from Single-Obstacle Motions | 示范引导的单策略全身越障 |
| RSDR | Reward-Selective Demonstration Replay | 按奖励可用性选择示范回放 |
| SMP | Score-Matching Motion Priors | 冻结扩散模型提供风格奖励 |
| SAC | Soft Actor-Critic | 最大熵 off-policy RL |
| DTW | Dynamic Time Warping | 运动序列时间对齐距离 |

## 为什么重要

孤立动作可成功并不保证动作交接。越过栏杆时需提前为低矮顶棚下蹲，先完成单项动作再切换策略容易让下一策略落入训练状态分布外。DOTS 用环境交互主动学习转换，示范不必覆盖所有几何和顺序。

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Haecheol Park、Hyunho Noh（共同一作）、Jaehong Kim、Kamin Lee、Hyoeun Kim、Beomjoon Kim（通讯作者） |
| 机构 | 韩国科学技术院（KAIST）、乐金电子（LG Electronics） |
| 论文 | arXiv:2612.49972v1（2026-12-31） |
| 平台 | Unitree G1 仿真 |
| 数据 | 步行、跨栏、低顶棚、上箱、下箱五段动作共 23.3 s；每段一条成功追踪 rollout 及镜像 |
| 可用性 | 论文、官方项目展示；未见 DOTS 算法源码或权重 |

## 方法与核心原理

1. 用单段重定向动作训练追踪策略，在对应障碍中每段记录一条成功状态—动作轨迹，镜像增广用于回放和 SMP 风格评分，不生成额外参考轨迹。
2. 冻结扩散模型从同批轨迹的短窗口学习噪声预测；风格奖励随多噪声层重构误差指数下降；不规定特定时刻姿态。regularization 惩罚关节越限、过度运动和非预期接触。
3. RSDR 将奖励拆成目标项与运动项。目标 critic Qg 独占在线样本并接收目标距离、剩余时间，估计有限时域回报；运动 critic Qm 含在线及示范，时间上限可 bootstrap。两头共享主干，折扣可不同。actor 对在线用 Qg+Qm，对示范只用 Qm。避免把随机猜测的目标/剩余时间误作真实示范标签。
4. FastSAC 课程从单障碍固定形状推进至几何随机，再至三、四障碍；actor 410 维含本体 97、接触 31、手足位置 12、身体地形高度 31、地板与顶棚高程 234、边缘接近 1、目标方向朝向误差 3、低速时间 1；Qg 412 维、Qm 410 维。actor 输出关节位置偏移，PD 执行。

## 流程总览

```mermaid
flowchart TB
  clips["五段孤立动作"] --> track["追踪成功状态动作轨迹及镜像"]
  track --> prior["冻结 SMP 扩散风格奖励"]
  track --> replay["示范回放"]
  env["随机课程环境"] --> online["在线回放及目标上下文"]
  prior --> replay
  prior --> online
  replay --> qm["运动价值 Qm"]
  online --> qm
  online --> qg["目标价值 Qg"]
  qm --> actor["FastSAC 单一策略"]
  qg --> actor
  actor --> pd["关节位置目标与 PD"]
  pd --> env
```

依据论文 Fig. 2、§III、式 (1)–(6)。该图为论文流程非程序调用图。作者未公开 DOTS 实现，无法核验源码时序。

## 评测

三种子均值 ± 标准差；十障碍测试 100 课程，每课程每种子 64 次，共 19200 试验/方法。终点区域内且无物理失败判为完成；平均越障数仅计自起点连续通过的障碍。

| 方法 |十障碍完成率 | 连续穿越数 |
|---|---:|---:|
| DOTS | 91.57±1.53% | 9.56±0.06 |
| GfR | 0.03±0.02% | 1.28±0.15 |
| PHP | 0.00% | 0.82±0.06 |
| MGMT | 0.00% | 0.47±0.08 |

- 单障碍高、长、偏航各 5 档，共每类 125 几何；栏、顶棚、箱分别 99.49%、99.89%、97.51%。
- 固定参考几何、9 种有序障碍对及 6 档间距（0.50–1.00 m）；DOTS 完成 99.23±0.24%，PHP 49.15±3.94%、GfR 24.71±11.97%、MGMT 5.25±1.04%。PHP 为适配拼接参考使用不同箱尺寸。
- 60k updates 后，无示范回放三类成功率均零；无风格奖励箱任务仍 97.40%，但成功轨迹 DTW 0.2634 rad，相对完整方法 0.1133 rad；无 RSDR 跨栏 67.19±55.49%，目标回报估计过高与训练不稳相关，不是独立因果证明。

## 与其他工作对比

[PHP](./paper-hrl-stack-22-perceptive-humanoid-parkour.md) 采用 motion matching 生成参考再蒸馏，MGMT 生成地形条件参考，GfR 用有限状态机切换独立策略；同五段源动作下 DOTS 不合成参考、共享策略通过环境交互学习适配和转换。原方法更完整数据条件下的结果不等于此少样本重实现。与 [SMP](../methods/smp.md) 的关系是冻结风格奖励，但额外引入成功追踪动作的 off-policy 回放以及奖励分头。

## 工程实践

复现实验时固定障碍生成种子和评测终点，分别保存在线/示范采样掩码、两头 TD 目标与目标回报偏差曲线。检查 Qg 从未收到无距离、无剩余时长的示范；保持 actor 上的 head 选择一致。报告训练长度、终点成功和连续穿越数，不仅看单障碍成功率或动作相似性。

## 局限与结论

全部作者报告为仿真，无真实传感与接触迁移证据；未知障碍类型和训练范围外几何尚未验证。23.3 s 仅人类动作时长，非训练时间或总交互数据。无公开 DOTS 训练脚本及模型；不能据此假定可部署。工程价值在于少样本示范的任务标签不完整时分解奖励，避免虚构目标激励，并评估相邻障碍之间的接触交接。

## 关联页面

- [楼梯与障碍感知移动](../tasks/stair-obstacle-perceptive-locomotion.md)
- [SMP 运动先验](../methods/smp.md)
- [PHP 运动匹配跑酷](./paper-hrl-stack-22-perceptive-humanoid-parkour.md)

## 推荐继续阅读

- [原论文 §III-C](https://arxiv.org/pdf/2612.49972v1)：选择性回放和 critic/actor 训练目标。
- [官方项目页消融](https://dots-humanoid.pages.dev/#ablations)：示范、风格奖励和 RSDR 的验证条件。

## 参考来源

- [arXiv 原文](https://arxiv.org/abs/2612.49972v1)
- [官方项目页](https://dots-humanoid.pages.dev/)
- [原文核对归档](../../sources/papers/dots_arxiv_2612_49972.md)
