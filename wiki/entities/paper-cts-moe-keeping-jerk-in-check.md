---
type: entity
project_id: cts-moe-keeping-jerk-in-check
tags: [paper, quadruped, locomotion, perception, mixture-of-experts, reinforcement-learning, teacher-student, sim2real, uiuc]
status: complete
updated: 2026-12-27
arxiv: "2606.19633"
doi: "10.48550/arXiv.2606.19633"
project: https://cts-moe.github.io/
venue: "CoRL 2026 Workshops"
original:
  - ../../sources/papers/cts_moe_arxiv_2606_19633.md
sources:
  - ../../sources/papers/cts_moe_arxiv_2606_19633.md
  - ../../sources/sites/cts-moe.md
related:
  - ../methods/pie-perceptive-locomotion.md
  - ../methods/ppo.md
  - ../methods/teacher-student-dagger-training.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ./paper-cts-concurrent-teacher-student-locomotion.md
  - ./paper-robot-parkour-learning.md
summary: "CTS-MoE 并发师生训练联合优化感知路由的六专家动作均值与多任务价值头；连通路线仿真成功14/15，平均目标关节动作 jerk 较硬切换约低32%，Go1 长路线10/10；官方代码待发布。"
---

# CTS-MoE：感知门控多专家的平滑地形过渡

## 一句话定义

将所有地形技能共同训练成一个由深度感知软路由的稠密专家策略，并用任务独立价值函数保留各技能的特性，使四足机器人在地形交界处不必硬切换独立控制器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CTS | Concurrent Teacher–Student | 并发师生训练 |
| MoE | Mixture of Experts | 多专家动作均值加权 |
| PPO | Proximal Policy Optimization | on-policy 强化学习 |
| PopArt | Preserving Outputs Precisely while Adaptively Rescaling Targets | 独立回报归一化及保持未归一化预测 |
| MSE | Mean Squared Error | 学生 latent 对齐 |
| GRU | Gated Recurrent Unit | 深度与本体历史融合 |
| PD | Proportional-Derivative | 底层关节控制 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 论文 | Keeping Jerk in Check: Jointly Trained Perception-Gated Experts for Smooth Terrain Transitions |
| 作者 | Francisco Affonso、Matheus P. Angarola、Ana Luiza Mineiro、Aditya Potnis、Marcelo Becker、Girish Chowdhary |
| 机构 | 伊利诺伊大学厄巴纳-香槟分校（UIUC）、圣保罗大学（University of São Paulo） |
| 版本 | arXiv:2606.19633v2（2026-11-05），18 页；正文与附录 A–F |
| 发表 | 官方页注明 CoRL 2026 两个 workshop 接收；不等同于主会 |
| 训练 | Isaac Lab / 修改版 RSL-RL；4× A40，15,000 iterations，约 72 h |
| 真机 | Unitree Go1，12 DoF，D435i，Jetson Xavier NX |
| 开放状态 | 2026-12-27 官方页 Code (soon)，暂无可运行实现或公开权重 |

## 为什么重要

平地速度跟踪与跨缝时主动加速、暂停的目标可能冲突。单独训练每个技能再切换容易在边界造成动作跳变；将固定教师蒸馏成单一策略又依赖边界数据覆盖。CTS-MoE 同时优化技能和连续组合，而非仅在运行期混合已有控制器。

## 核心原理

- **任务奖励及价值分离：** 六类地形（平地、上下楼梯、跨缝、上下障碍）共享正则项，但前者采用速度跟踪，后者采用 waypoint 目标。每个任务使用独立 critic/value head、PopArt 统计和 advantage normalization。地形 ID 仅训练时用于奖励、价值头与教师编码。
- **稠密动作组合：** router 接 32D latent，输出 6 个 softmax 权重；所有专家接 latent 与当前本体，各自输出 12D 均值。最终均值是这些动作均值的凸加权，方差为可学习的状态无关参数，因此仍是一个高斯，PPO likelihood ratio 可精确计算，而非对六个高斯密度求加权或 top-1 切换。路由熵、负载均衡和 logit 范数正则减少过早塌缩。
- **并发优化：** 85% 教师环境、15% 学生环境并行 rollout，二者都更新共享 actor/router；teacher encoder 参与 RL，student encoder 不接 RL 梯度，只在学生轨迹上以教师 latent（stop-gradient）作 MSE 监督。实际部署没有地形 ID、额外的 selector 或第二阶段固定策略蒸馏。

### 流程总览

```mermaid
flowchart TB
  p["教师特权高程、动力学、任务 ID"] --> te["Teacher encoder: 32D"]
  s["学生本体历史、当前深度与本体"] --> se["MLP + CNN + GRU: 32D"]
  te --> rt["共享感知 latent 路由器"]
  se --> rt
  rt --> mix["六专家动作均值加权"]
  pr["当前本体 45D"] --> mix
  mix --> act["12D 关节目标"]
  act --> env["并行仿真交互"]
  env --> val["任务奖励与各自 critic / PopArt"]
  val --> opt["PPO 更新共享 actor 与教师"]
  opt --> rt
  te -. "stop-gradient latent MSE" .-> se
  se --> deploy["部署仅学生 + 共享 actor"]
  deploy --> pd["滤波后的关节目标 → PD"]
```

图据论文图 2、式 3–5、附录 A–D 归纳；仿真训练和真机部署为不同路径。

## 工程实践：输入输出及频率

| 单帧本体字段（表 3；非源码索引） | 维数 |
|---|---:|
| 线速度命令、角速度命令 | 2+1 |
| IMU 基座角速度、投影重力 | 3+3 |
| 关节位置、关节速度 | 12+12 |
| 上一步动作 | 12 |
| 合计 | 45 |

学生额外输入 48×64 深度图，本体历史长度未在论文明确。CNN 产出 128D，和当前本体输入 GRU（256D）；另由历史 MLP 产出 32D，将两者合并、线性投影和 LayerNorm 得到 32D latent。专家输入 77D（32+45），输出 12D 关节位置目标。教师额外使用 187 点地形高度图、基座线速度、接触力、力矩/加速度及随机化动力学参数；这些不作为学生实时部署输入。

| 部署环节 | 论文附录 D |
|---|---|
| D435i 深度 | 10 Hz，48×64，有效 0.2–2.0 m，约向下 30° |
| Xavier NX 学生策略（含 CNN/GRU） | 50 Hz（20 ms） |
| 目标滤波 | 二阶低通，截止 12 Hz |
| 低层 PD | 250 Hz（4 ms）；Kp=28，Kd=0.65 |

因此名义上每 5 个 PD 周期对应一次策略目标更新；深度也每 5 个策略周期更新一次。论文未报告真实通信延迟分布、观测时间戳或插值实现，不能由这些标称频率推出端到端实时性。域随机化及显式延迟 PD 模型在初始收敛后续训，具体参数引用前作，非完整可运行配置。

## 源码运行时序图

**不适用：** 项目页公开架构与实验视频，Code (soon)，尚无该论文官方实现、权重。上图是论文机制图，不是源码调用链。2024 CTS 的第三方 Legbot Lab 分支在学生编码器采用 MoE，与这篇在共享 actor 动作空间组合的工作不同。

## 评测

作者在统一奖励、地形、训练协议下重训架构基线；训练曲线为三个 seed，以下评估选每种方法最终课程等级最佳的 seed。每种地形 45 次（三个前向指令各 15 次）；连通路线使用 pure-pursuit、0.5 m/s，必须完成全部段。

| 连通路线仿真（15 次） | CTS-MoE | 真值地形硬切换 | DAgger 蒸馏 |
|---|---:|---:|---:|
| 成功率 | 14/15（93.3%） | 11/15（73.3%） | 8/15（53.3%） |
| 平均动作 jerk | 0.78 | 1.15 | 1.18 |
| 地形边界 ±2s 平均 jerk | 0.73 | 1.21 | 1.11 |
| 边界峰值 jerk | 0.89 | 2.14 | 1.49 |

jerk 单位均为 10³ rad/s³。对关节位置动作做三阶后向差分得到指标；不是实测关节 jerk、基座加速度或峰值力矩。平均较切换/蒸馏分别低约 32%/34%，边界峰值分别低约 58%/40%。

其他关键结果：
- 相对共享奖励，多任务奖励使课程推进平均 +22.6 个百分点；固定多奖励、改多 critic 加独立归一化后任务回报最大标准差 1.80→0.67，有效专家数 1.31→5.01；该消融并不能拆开 critic 和归一化的各自贡献。缺少 per-task PopArt 的试验约 750 iterations 后不稳定。
- 真机独立场景各 10 次：上下坡 10/10、下障碍 10/10、下楼梯 8/10、上障碍 7/10；粗糙地形加 12–18 cm 障碍长路线 10/10。真机没有边界真值位置，作者按各策略最大的五个动作 jerk 峰对齐，蒸馏峰 3.34、本文 1.90（10³ rad/s³），不能直接和仿真边界对齐比较。

## 结论

在这组 Go1 多地形试验中，联合训练的感知软路由与多任务价值隔离提升连通路线完成率，并降低目标动作突变。

- 先把地形相关奖励的差异隔离，避免不同任务的回报尺度争夺梯度。
- 优先对比软路由、真值硬切换、蒸馏与同观测单 actor；只有感知条件满足时，专家容量在本文中才带来收益。
- 测连续跨地形而非只测孤立台阶；按统一时间步记录动作三阶差分、边界峰及成功率，不能仅用均值。
- 上真机应同时记录实际关节运动、状态/命令时间戳、力矩与稳定性；动作平滑并不保证低冲击或安全。
- 该论文没有发布可执行训练/部署包，工程复现尚需实现并独立验证。

## 路由与模型结构对比

- 未见离散地形 73.3%，最佳可部署基线（Blind-Single）53.3%，硬切换 20.0%，蒸馏 11.1%；未见粗糙地形全部方法 100% 成功，速度误差仍不同。
- 六训练地形：Blind-MoE 77.8% 低于 Blind-Single 83.0%；Perceptive-MoE 96.3% 高于 Perceptive-Single 88.5%。均匀固定专家权重成功率降至 2.2%；这说明此实验中学习到的感知路由比单纯增加模型容量重要。

## 局限与风险

深度仅为前视且近距离无效，室外照明误差可导致不合适的专家组合及短暂突变；上障碍对执行器模型更敏感。专家数不是任务数的硬对应：4 专家保留 6 专家成功率的 89.4%（需重新调路由系数），2 专家测试设置最高仅为 6 专家成功率的 22.4%。额外超参及训练成本不可忽略。所有实验为作者报告，单一四足平台、有限试验次数与最佳 seed 口径不能直接外推至 G1、人形、任意地形或量产可靠性。

## 关联页面

- [PIE 感知鲁棒行走](../methods/pie-perceptive-locomotion.md)
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 结合深度失效场景和策略输入要求，评估前视深度能否支撑地形路由。
- [PPO](../methods/ppo.md)
- [Teacher-Student 与 DAgger](../methods/teacher-student-dagger-training.md)
- [楼梯障碍感知行走](../tasks/stair-obstacle-perceptive-locomotion.md)
- [原 CTS 并发师生训练](./paper-cts-concurrent-teacher-student-locomotion.md)
- [Robot Parkour Learning](./paper-robot-parkour-learning.md)
- [感知越障纵深路线](../../roadmap/depth-perceptive-locomotion.md)

## 推荐继续阅读

- [论文 v2 全文及附录](https://arxiv.org/pdf/2606.19633v2)
- [官方项目页](https://cts-moe.github.io/)

## 参考来源

- [论文原文归档](../../sources/papers/cts_moe_arxiv_2606_19633.md)
- [官方项目页归档](../../sources/sites/cts-moe.md)
