---
type: entity
project_id: freestrike
arxiv: "2612.26546"
code: https://github.com/ailab-pku/BadmintonLab-Motion
status: complete
updated: 2026-12-24
tags: [paper, humanoid, badminton, reward-design, whole-body-control, reinforcement-learning, sim2real, pku, booster]
summary: "FreeStrike 用容许多解的平衡/接近奖励与触球及出球前置条件门控训练 Booster T1；仿真 clear 触球且未因摔倒或过倾终止 99.84%，27 场真机 54/84 喂球符合速度与方向标准；公开参考源码与论文默认 receive 版本存在实质差异。"
original: ../../sources/papers/freestrike-arxiv-2612-26546.md
sources:
  - ../../sources/papers/freestrike-arxiv-2612-26546.md
  - ../../sources/repos/badmintonlab-motion.md
related:
  - ../methods/ppo.md
  - ../methods/amp-reward.md
  - ../tasks/loco-manipulation.md
  - ./paper-beyond-hitting-2612-03794.md
---

# FreeStrike：兼容任务目标的人形羽毛球全身控制

**FreeStrike: Learning Humanoid Badminton with Compatible Task Objectives**（[arXiv v1](https://arxiv.org/abs/2612.26546v1)，[论文全文](https://arxiv.org/pdf/2612.26546v1)，[作者代码](https://github.com/ailab-pku/BadmintonLab-Motion)，2026-12-16）。

## 一句话定义

在不指定固定挥拍姿态、击球点或击球时刻的情况下，以平衡和有效拍面为奖励资格门，联合学习步法、挥拍与出球控制，而不是只给速度奖励让机器人冒险摔倒。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PPO | Proximal Policy Optimization | 联合优化全身策略 |
| AMP | Adversarial Motion Prior | 用动作判别器提供可选风格偏好 |
| PD | Proportional-Derivative | 关节位置反馈控制 |
| VRPN | Virtual-Reality Peripheral Network | 动捕位姿传输 |
| RMSE | Root Mean Square Error | 轨迹位置误差 |

## 为什么重要

奖励相加若互相冲突，机器人可能通过破坏平衡换取更高的出球速度。FreeStrike 先明确必须实现哪些条件，再给满足这些条件的多种动作同样的信用；它并非通过固定步态、预定击球点或硬编码挥拍来解决冲突。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 北京大学、加速进化（Booster Robotics），智能并行技术全国重点实验室、软硬件协同人工智能系统北京市重点实验室 |
| 作者 | Bozhou Chen、Xingyun Wang（共同一作）、Rui Yang、Xingyang Gong、Yixin Zhu、Wenxin Li（通讯） |
| 本体 | Booster T1，23 个关节目标，右手固定球拍 |
| 训练 | Isaac Lab，4096 环境，PPO；可选 AMP，物理 200 Hz、actor 50 Hz |
| 部署 | 外部动捕球和躯干，ROS 2 LowState；94-D→23-D |
| 开放性 | 部分：公开 MIT 根许可的仿真训练/回放、数据样例、机器人资产及视频；精确论文部署配置与 checkpoint、真机 tracker 和原始日志未发布于核对的 commit |

## 核心原理

1. **保留解空间。** 令平衡、触球与效果的可行 rollout 集为 S_B、S_C、S_E，只需落在三者交集；不预先将平衡限制到一种姿态。论文默认 receive 中根高 ≥0.55 m 即满分，roll/pitch 各 ±45° 内不惩罚；超过容许区后渐降至 90° 零分。全过程有跌倒、过倾终止和脚滑/关节限制等过程约束。
2. **只为一次相遇付费。** 在飞球下降经过 0.30–1.30 m 高度窗时，以 200 Hz 物理子步记录球心与球拍甜区最近距离 d*；一次性支付 exp(-max(d*−0.10,0)/1)，而不是每帧支付靠近分。即使 miss 也可有接近分，若没有有效窗口样本则无分。投球生成有目标点/时间，但二者并非策略必须击球的点和时间。
3. **事件门控。** 首次滤波拍—球接触力 >1 N、未落地且碰前高度合格才锁存 hit；拍面局部 x 正负判断正确性。接近/触球/出球事件各自发奖时检查根高 ≥0.50 m 与 roll/pitch 各 ≤45°；触球和下一步出球还须拍面合格，错面仅进入恢复。出球速度 5 m/s 饱和，方位 ±30° 与仰角 [0°,40°] 满分，向外衰减。三个事件权重分别 3、1、5；恢复/后续平衡另计，因此不是安全保证。
4. **可选风格奖励。** FBX 人体动作→BVH→形态适配→五帧 IK；4 帧 52-D body velocity 和关节状态窗口送 208-D AMP 判别器，提供软风格约束，不规定挥拍相位。不用 AMP 的策略仍可学习任务。

## 流程总览

```mermaid
flowchart LR
  feed["喂球场景与二次阻力模型"] --> sim["Isaac Lab T1 仿真"]
  sim --> bal["全过程平衡/限制与恢复"]
  sim --> enc["下降窗口最近甜区距离"]
  sim --> hit["接触力锁存与拍面检查"]
  enc --> gate["事件发奖时身体门"]
  hit --> gate
  gate --> out["正确拍面后下一步出球效果"]
  bal --> ppo["PPO 联合优化"]
  gate --> ppo
  out --> ppo
  clips["可选重定向动作 AMP"] --> ppo
  ppo --> actor["actor + normalizer → T1"]
  mocap["外部动捕 + LowState"] --> actor
  actor --> cmd["23 关节位置目标 50 Hz"]
```

## 工程实践

论文 §V、附录 D/I/J 的实际部署观测（0-based，区间两端包含）如下；这是当前论文默认 receive 接口，而非公开参考源码配置。

| 索引 | 字段 | 帧与单位 |
|---|---|---|
| 0 | yaw | court +x 朝向，rad |
| 1–3 | root displacement | court frame，减 (0,0,0.7) m |
| 4–18 | shuttle history | 五帧 XYZ，court frame，m，旧→新，跨 80 ms |
| 19–21 | body gyro | rad/s |
| 22–24 | projected gravity | body-frame 单位向量 |
| 25–47 | 相对关节角 | rad |
| 48–70 | 相对关节速度 | rad/s |
| 71–93 | last raw action | 未缩放策略动作 |

- 94 维输入经 512/256/128 ELU MLP 输出 23 raw action；用关节排列矩阵、单轴 scale 和 nominal angle 变成位置目标，固定 PD，期望速度及前馈力矩为零。50 Hz 是目标发布频率，非电机内部 PD 频率。准备姿态策略另用 checkpoint，稳定跟随 5 s 后切换。
- `/Tracker1/pose` 球、`/Robott1/pose` 躯干外部动捕 PoseStamped，`/low_state` 23 关节及角速度，`/joint_ctrl` LowCmd。源 pose header stamp 为 VRPN 客户端接收时间而非曝光时间，各输入分锁，不是完全同步。仅球追踪查询到当前 tick；≤20 ms 保持、超龄锚定拟合曲线或重力/衰减/静止 fallback，350 ms 封顶。躯干 pose 暂停无年龄限制，不能直接当部署安全策略。
- 仿真球 m=5.19 g、二次阻力 k=0.00110 kg/m，碰撞由物理引擎决定；在线追踪拟合用线性阻力。默认训练 mixture 静止/手持/横越各 10%，来球 70%（正手 bank）；训练和实机信号域不同。

## 实验与评测

早期 court-return 仿真表 I，五个各自训练的策略（不等同当前默认 receive，分母均为全部尝试）：

| 球路 | AMP | 触球 | 场内回球 | 目标区域 |
|---|---|---:|---:|---:|
| 高远球 | 否 | 99.92% | 99.85% | 79.88% |
| 吊球 | 否 | 99.97% | 91.81% | 82.23% |
| 挑球 | 否 | 99.80% | 89.08% | 64.65% |
| 高远球 | 是 | 99.95% | 99.90% | 82.48% |
| 挑球 | 是 | 99.82% | 96.86% | 56.24% |

- 真机单策略 27 个测试 session、84 个识别喂球事件；54/84 (64.3%) 速度 3–35 m/s 且水平偏角 ≤45°，更严格 5–35 m/s 且 ≤30° 为 48/84 (57.1%)。54 个合格球中位 12.48 m/s；50 条观测到出球回穿 x=0，32/50 高于模拟网高。不是落区成功率、全场覆盖或多拍比赛成绩。

## AMP 策略与位置跟踪的对比实验

- 122,880 次 task-only clear 有 99.84% 同时触球且未因摔倒或过倾终止；AMP clear 同项 99.91%。成对 192 次 clear 的最近参考距离 AMP 0.955 vs 1.305，但触球 185 vs 191；训练喂球与正则不同，不能分离 AMP 净贡献。
- 独立位置重建 replay（25 sessions、84 feeds）100 ms gap 时 tracker 5.59 cm vs 恒速 12.43 cm 中位误差，69/84 改善；300 ms P95 反高于恒速（1.92 vs 1.74 m）。参考来自同一动捕，位置重建不等于闭环回球提升。

## 结论

**把目标定义成可行集合，再按前置条件发奖，可降低“挥得猛但摔倒”的激励，却仍需受控消融和完整真机指标验证。**

1. 平衡奖励留有姿态容许区，避免无必要地消除有效击球方案。
2. 最近距离一次结算，不鼓励为奖励而长时间贴球。
3. 奖励门不承担硬安全保证，额外检查每次尝试的摔倒与恢复。
4. 仿真落区率和实机速度/方向率是不同协议，禁止直接相减。
5. 对接权重前核验观测/动作顺序、归一化、拍面门和真实控制回路；公开版本与论文配置不一致。

## 源码运行时序图

下图仅描述作者公开仓库 [e297347](https://github.com/ailab-pku/BadmintonLab-Motion/tree/e297347f8296d5238823dc1e13de771a4e5abfd4) 实际仿真入口，非论文动捕部署实现。

```mermaid
sequenceDiagram
    autonumber
    actor D as Developer
    participant Tr as scripts/rsl_rl/train.py
    participant R as AMPOnPolicyRunner
    participant E as BadmintonLabMotionEnv.step
    participant S as Isaac Lab physics
    participant P as AMPPPO
    participant N as ReferenceMotionDataset
    D->>Tr: task + headless
    Tr->>E: gym.make + wrapper
    Tr->>R: learn
    R->>P: 初始化 AMP
    P->>N: load NPZ, normalize
    loop rollout
        R->>E: policy action
        loop 4 physics substeps
            E->>S: action + shuttle gravity / drag
            S-->>E: rigid-body state
        end
        E->>E: hit, fault, approach, AMP history, reward, reset
        E-->>R: obs, reward, done, extras
        R->>P: process_env_step + style
    end
    R->>P: update discriminator then PPO
    R-->>D: save checkpoint
```

回放入口 `play.py` 以 `--checkpoint` 恢复 runner、获取 inference policy、在 `env.step` 仿真执行。公开训练脚本存在，不代表实机程序或权重已发布。

## 局限与风险

- 指定击球点 baseline、拍面/身体各门控单独及组合消融在 §VII 列为后续；真机尚未完整联合评估摔倒、触球、过网与落点。
- 公开源码的 observation 配置按各字段推算是 104 维而非 94；下降窗口默认 1.5–2.0 m 且 x<0、控制步后结算，非论文默认 0.30–1.30 m 不限 x 及子步碰前采样。公开出球函数依赖 `_has_hit` 与身体门而未复用 `hit_bonus` 的拍面谓词；其速度/方向评分也不同。不能将公开代码视作论文式(4)或精确实验复现。详见[源码归档](../../sources/repos/badmintonlab-motion.md)。
- 未运行 Isaac Lab/GPU，未获得精确 checkpoint、真机 ROS2 tracker 源码和原始测试日志；当前只核对公开参考代码和作者实验报告。实机依赖外部动捕。

## 关联页面

- [PPO](../methods/ppo.md)：联合任务奖励的优化器。
- [AMP](../methods/amp-reward.md)：可选的动作风格，不强制参考轨迹。
- [Loco-Manipulation](../tasks/loco-manipulation.md)：下肢站位、平衡与末端高速接触兼容。
- [Beyond Hitting](./paper-beyond-hitting-2612-03794.md)：后者侧重多技能选择和目标区域条件，FreeStrike 侧重任务奖励的兼容性。
- [移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)：动态接触验收。

## 参考来源

- [论文通读归档](../../sources/papers/freestrike-arxiv-2612-26546.md)
- [公开固定源码归档](../../sources/repos/badmintonlab-motion.md)

## 推荐继续阅读

- [原文 §III–IV 与附录 D](https://arxiv.org/html/2612.26546v1) 对照事件门控、奖励配置及硬件接口。
- [公开代码 mdp/rewards.py](https://github.com/ailab-pku/BadmintonLab-Motion/blob/e297347f8296d5238823dc1e13de771a4e5abfd4/source/badmintonlab_motion/badmintonlab_motion/tasks/mdp/rewards.py) 对照代码和论文的差异。
