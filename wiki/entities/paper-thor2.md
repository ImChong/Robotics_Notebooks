---
type: entity
tags: [paper, humanoid, whole-body-control, force-aware, motion-tracking, unitree-g1]
status: complete
project_id: thor2
arxiv: "2612.05666"
project: "https://baai-aether.github.io/Thor2/"
updated: 2026-12-06
summary: "Thor2 用同步人体姿态与双手三维力、动力学可行缩放及有界特征残差训练 G1 带载跟踪；真机策略从观测历史估计潜变量，不读取手部力传感器。"
original:
  - ../../sources/papers/thor2_arxiv_2612_05666.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/reinforcement-learning.md
---

# Thor2：对齐运动—力先验的人形全身控制（Thor2: Force-Aware Humanoid Whole-Body Control from Aligned Motion–Force Priors）

Gangyang Li、Weitao Zhang、Hongwu Wang、Hongzhe Shi、Chenhao Yu、Zhongyuan Wang、Shaqi Luo，北京智源人工智能研究院（BAAI），[arXiv:2612.05666v1](https://arxiv.org/abs/2612.05666v1)。

## 一句话定义

Thor2 让 Unitree G1 从同一时刻记录的全身动作和双手三维力中学到带载补偿，同时尽可能保住无外载时的动作跟踪能力。

## 英文缩写速查

| 缩写 | 全称 | 在此处的意义 |
|---|---|---|
| GMR | General Motion Retargeting | 将人体示范重定向到 G1 |
| PPO | Proximal Policy Optimization | 无载基础策略及带载适配的训练算法 |
| FATS | Force-Aware Tracking Score | 0–100 的带载跟踪综合分数 |
| SR / TSR | Survival Rate / Tracking Success Rate | 前者只要求通过回合；后者还限制跟踪越界持续时间 |

## 为什么重要

相同的手部位移可能是空手挥动，也可能是拉住重物。若只让策略遇到随机扰动，它能练抗扰，却缺少接触阶段与推拉方向的对应信息。Thor2 用对齐示范教力与姿态如何随任务变化，再用公开动作扩大动作覆盖。与 [Thor](https://arxiv.org/abs/2510.26280) 的力自适应躯干倾斜奖励不同，这里强调从匹配的运动—力对学习全身补偿；与 [ThorArena](https://arxiv.org/abs/2607.06052) 也不同，后者是评测基准，Thor2 是控制策略。

## 核心原理与方法

1. **采集与处理。** 可穿戴 VR 记录人体姿态，双手各装三轴力传感器，用同一时钟对齐信号。传感器读数校零、做重力补偿和滤波，并转到手部局部坐标。GMR 重定向到 29 自由度 G1 后，每帧用同一缩放系数处理双手力，保持方向和左右受力比例。线性规划约束关节扭矩和足地接触，再限制帧间缩放变化；持续不可行的片段剔除。联合变速与左右镜像同时作用于动作和力。
2. **两类数据。** 自采 5,000+ 片段、20+ 小时，与 SEED、AMASS、OMOMO、LaFAN1 的 13,000+ 片段、45+ 小时混合。自采回放缩放后的同步双手力；公开动作加模拟手部随机力。默认按片段以各 50% 概率采样，不是两类数据各自时长占一半。
3. **四阶段训练。** 无载 PPO 教师先学动作跟踪；加载双源外力并加入有界特征残差，骨干并非冻结；随后冻结学生 actor，在学生自身 rollout 的状态分布下，让估计器从本体、参考及历史动作拟合教师特权潜变量；最后冻结估计器，用 PPO 微调学生 actor。
4. **输出与传感边界。** 50 Hz 策略给出叠加到标称站姿的 29 维关节位置偏置，作为关节 PD 目标。部署不读取手部力传感器，也不输出精确的显式力估计；历史编码估计的是供策略使用的潜变量。

```mermaid
flowchart LR
    A["VR 姿态与双手三维力"] --> B["时间对齐、GMR 重定向与可行缩放"]
    C["公开动作与随机手部扰动"] --> D["双源受力训练"]
    B --> D
    E["无载 PPO 基础教师"] --> D
    D --> F["适配教师：有界特征残差"]
    F --> G["学生回放：历史观测拟合特权潜变量"]
    G --> H["冻结估计器后微调学生"]
    H --> I["50 Hz 输出关节 PD 目标"]
```

## 工程实践

验收要拆开无载参考复现、按相位注入记录力、随机扰动和真实动态接触。单报未跌倒的 SR 容易掩盖手部漂移：论文的 TSR 还要求持续的越界少于 0.20 秒，并用双手位置误差的第 95 百分位保留瞬态信息。调试时宜确认重定向后双手局部力方向、同步延迟、力缩放后的可行性以及保护停机口径；不要把小车质量当成手实际承受的拉力。

## 评测与对比

| 设定 | 作者报告 | 指标边界 |
|---|---|---|
| mjlab 混合带载跟踪，表 II | Thor2 TSR 85.33%，HEFT 78.14%；FATS 83.26 对 72.28；根部水平误差 0.325 m 对 0.518 m | 同一测试片段、载荷和判据；是跟踪，不是操作任务完成率 |
| 自采片段带载消融，表 I | 原始配对相较打乱配对，TSR 高 7.48 个百分点，FATS 高 8.73 分 | 力分布保留，改动的是运动和力的配对关系；不是表 II 的同一测试口径 |
| 真机后拉 40 kg 载荷小车，图 5 | Thor2 14/15、仅随机力 9/15、SONIC 2/15 | 同一初始抓握及预录参考动作，无操作者补偿；不是自主接近与抓取 |
| Isaac Lab 自主推拉，表 III | GR00T 推车由 SONIC 的 23.33% 到 Thor2 的 73.33%；拉车 54.44% 到 81.11% | 两套 VLA 分别用匹配底层的示范微调，不是只替换控制器；每配置 180 次，是仿真 |

## 局限与风险

工作聚焦一台 G1 类平台；真机量化对照是 15 次受控拉车，其他负载任务主要展示遥操作。仿真 VLA 流程的 50 个百分点增益没有在真机完整自主链路上复验。作者项目提供演示，但未核实 Thor2 代码、权重或配对数据的公开发布。本库未做训练、真机或仿真复跑。

## 关联页面

- [全身动作跟踪](../methods/whole-body-motion-tracking.md)：比较参考姿态跟踪与带载全身补偿的接口。
- [强化学习](../methods/reinforcement-learning.md)：定位 PPO、特权教师与学生闭环微调在训练各阶段的作用。

## 参考来源

- [官方全文和证据核对记录](../../sources/papers/thor2_arxiv_2612_05666.md)。
- [BAAI 项目页：受控真机拉车及仿真自主推拉](https://baai-aether.github.io/Thor2/)。
- [论文 HTML：第 III–IV 节、图 1–6、表 I–III](https://arxiv.org/html/2612.05666v1)。

## 推荐继续阅读

先读第 III-B 节检查动作与力共同重定向的约束，再对照表 I 与表 II 区分相位消融和跨控制器比较；最后用表 III 核对自主试验如何分别微调高层策略。
