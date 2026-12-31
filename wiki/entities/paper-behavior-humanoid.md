---
type: entity
project_id: behavior-humanoid
arxiv: "2612.44088"
title: "BEHAVIOR Humanoid: A Large-scale Loco-manipulation Simulation Benchmark for Whole-body Intelligence"
tags: [paper, benchmark, humanoid, loco-manipulation, whole-body-control, imitation-learning, sim2real, unitree-g1, stanford, usc, northwestern]
status: complete
updated: 2026-12-31
project: https://behavior-humanoid.stanford.edu/
code: https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid
dataset: https://huggingface.co/datasets/Stanford-Behavior-Humanoid/BEHAVIOR-Humanoid
summary: "5 场景 50 项 G1 多阶段移动操作任务，BHDDL 顺序谓词及 SONIC 80 维动作接口，10,000 条成功遥操作示范；30 任务分场景多任务评估的最佳成功率 32.2%，未见扰动及真机迁移仍显著受限。"
original:
  - ../../sources/papers/behavior-humanoid-2612-44088.md
sources:
  - ../../sources/papers/behavior-humanoid-2612-44088.md
  - ../../sources/sites/behavior-humanoid.md
  - ../../sources/repos/behavior-humanoid.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/imitation-learning.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./behavior-1k.md
  - ./paper-humanoidarena.md
  - ./nvidia-sonic.md
  - ./paper-twist2.md
---

# BEHAVIOR Humanoid｜全身移动操作大规模评测

## 一句话定义

把 G1 的日常长时程全身操作任务、分阶段可执行验收、遥操作数据和共享的 SONIC 底层接口放到同一个仿真基准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| BHDDL | BEHAVIOR Humanoid Domain Definition Language | 任务、随机化及阶段目标语言 |
| WBC | Whole-Body Control | 全身协调控制 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| SR | Success Rate | 完整任务成功率 |
| OOD | Out of Distribution | 训练分布之外的条件 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Pengyu Mo、Po-Yun Cheng、Chao-Chin Cheng、Yu-Wei Lin、Junying Wang、Evans Han、Peter Xu、Shaofeng Yin、Yue Wang、Ruohan Zhang、C. Karen Liu、Yanjie Ze、Jiajun Wu |
| 机构 | 斯坦福大学、南加州大学、西北大学；Lightwheel 提供资产及数据采集/任务测试支持 |
| 论文 | [arXiv:2612.44088v1](https://arxiv.org/abs/2612.44088v1)，2026-12-28 |
| 资源 | [项目](https://behavior-humanoid.stanford.edu/) · [Benchmark](https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid) · [Policy](https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid-Policy) · [BHDDL](https://github.com/Behavior-Humanoid/BHDDL) · [数据](https://huggingface.co/datasets/Stanford-Behavior-Humanoid/BEHAVIOR-Humanoid) |
| 本体 | G1 29 身体关节、双手各 7 关节、2 颈关节；三指手遥操作只开/合，非独立手指灵巧操作 |

## 为什么重要

单次抓取成功不代表完成任务。基准支持超市、办公室、餐厅、住宅、仓库各十项任务，覆盖运送、开门、工具、脚部交互。50 项中 37 涉及行走、34 双臂、27 同时包含两者；复杂全身操作还要求手、躯干和腿在操作期间协同。与 [BEHAVIOR-1K](./behavior-1k.md) 的终态任务评测区别在于 BHDDL 有序阶段；与 [HumanoidArena](./paper-humanoidarena.md) 的跨 tracker 接口诊断互补，不是同一基准。

## 核心机制与流程总览

```mermaid
flowchart TD
  A["BHDDL 初态与有序目标"] --> B["MuJoCo 物理 1 kHz"]
  C["PICO 100 Hz 追踪"] --> D["SONIC 编码与解码 50 Hz"]
  D --> B
  B --> E["Isaac Sim RTX 异步渲染"]
  E --> C
  B --> F["状态 动作 事件和阶段记录 50 Hz"]
  E --> F
  F --> G["LeRobot 示范与离线图像"]
  G --> H["IL 或 VLA 训练"]
  H --> D
  B --> I["有序阶段及任务成功评估"]
```

BHDDL 扩展 BDDL：初态允许逻辑组合、方向/层级位置修饰、采样关联；`sampled` 可引用最初配置；`seq` 仅评估当前未完成阶段，完成后保留 credit。扫描、翻面、擦拭等短事件在物理步追踪，论文称多数谓词要求持续 0.2 s，最终成功还受运行器的 goal hold、失败监测和预算约束。不要把历史阶段 credit 误当所有历史条件仍同时成立。发布源码 `EvalConfig.goal_hold_ticks=100`（50 Hz 下 2 s），可由环境变量或评估参数覆盖；与谓词的 0.2 s 稳定要求不是同一计时器。

| 接口 | 论文/公开实现 |
|---|---|
| 视觉 | 论文策略使用左 active ego 和双腕 RGB 224×224；PICO 接收 H.264 双目视频。2026-12-31 数据集 meta/info.json 另含右 ego，共四路 224×224 / 50Hz RGB；发布通道数不等于评测策略输入数。 |
| 高层状态 | 48-D = 29 身体、7+7 手、2 颈位置、3 投影重力；原始仿真状态 103-D；不把特权状态全交给策略 |
| 高层动作 | 80-D = 64 SONIC latent、7 左手、7 右手、2 颈目标；50 Hz 训练数据 |
| 执行 | SONIC decoder 50 Hz；物理 dt=1 ms、decimation=20；遥操作异步渲染，策略评估暂停仿真等待推理 |
| 数据 | 10,000 次成功示范；官方 50 份 meta/info.json 独立汇总 29,022,311 帧 / 50 Hz = 161.235 h（实际发布元数据，非用户转述的 160.5 h） |

## 源码运行时序图

```mermaid
sequenceDiagram
  participant I as bhp-infer
  participant P as policy_eval_sync.run_trial
  participant M as policy runtime
  participant S as OnnxDecoder / SonicPolicy
  participant E as BHDDLEnv
  participant T as TaskEvaluator
  I->>P: 选策略 检查点 任务和时限
  loop 50 Hz 仿真 control tick
    P->>E: 获取仿真状态和相机
    P->>M: 48D 状态及已配置视图
    M-->>P: 80D action 或持有上一动作
    P->>S: 64D latent 加机器人状态
    S-->>P: 29 身体目标
    P->>E: 身体 左右手 颈目标
    E->>T: 物理步事件及阶段判断
    T-->>P: stage progress success
  end
  P-->>I: 回合记录与指标
```

依据固定 Benchmark 和 Policy 仓库的 `infer.py`、`policy_eval_sync.py`、`policy_inference.py`、`sim/env.py`、`sim/physics.py` 与 BHDDL 的 `condition_evaluation.py` / `mujoco/task.py`。该图表示 SONIC 视觉运动 rollout；源码还支持单独直接关节目标控制器，自定义实现不等于论文已评测模型。

## 实验与评测

| 设定 | ACT | GR00T N1.7 | π0.5 | XR1 |
|---|---:|---:|---:|---:|
| 30 任务分场景多任务训练/测试，SR | 12.8% | 11.8% | 26.7% | 32.2% |
| 同上平均阶段进度 | 37.7% | 38.0% | 50.3% | 56.2% |
| 15 任务单任务训练 SR | 10.0% | 9.0% | 16.3% | 14.3% |
| 同 15 任务多任务 SR | 13.3% | 10.7% | 31.7% | 33.3% |
| 7 个熟悉任务 Problem 0→1 | 10.7→1.4% | 12.1→7.1% | 19.3→3.6% | 17.1→10.7% |

- 每任务每策略 20 回合，时限为平均示范时间五倍，三场景各用独立多任务检查点，每场景 2000 条示范。论文以测试回合选 checkpoint（同一 20 回合），可能乐观；没有五场景全覆盖成绩。训练/评价约 23,700 H200 / 4,500 L40S GPU-hours。
- 全身且长时程7项 XR1 27/140、π0.5 26/140；其中三项工具使用四模型合计仅4/240。切菜全零；咖啡1/80。腕相机对三模型有平均收益，GR00T 23→11%；分阶段指令不稳定，不能只把失败归因于规划。
- Astra vanilla 2/60，RAX 冻结程序5/60（三任务），探索数据与测试分开，仿真暂停，RAX 代价636–1527M tokens/任务（大部分缓存输入），不是实时指标。
- 真机：三项单任务数字孪生，篮筐收集 GR00T 3/10、XR1 2/10，仿真均12/20；踏板桶两模型合计0/6，抽屉0/6，后两任务多数只抓到物体。实机 Dex3 抓握力矩约仿真 1/4。成功必须无人协助完成全部阶段。

## 对比与选型

[移动操作](../tasks/loco-manipulation.md)聚焦全身任务，[模仿学习](../methods/imitation-learning.md)是示范到策略的学习路径；[具身基准选型](../queries/embodied-eval-benchmark-selection-loop.md)提醒区分阶段指标、仿真成功与真机证据。BEHAVIOR Humanoid 与 HumanoidArena 共享全身控制语境，但任务数量、底层接口、训练与随机化协议并不相同，不能直接比较成功率。

## 结论

**核心判断：** 有示范与共享 tracker 的人形模型依然难以把多技能组合为可靠长程任务。

- 区分完成的历史阶段、最终成功、控制周期与墙钟时延；不要只读单个平均数。
- 多任务数据对比同时改变数据量、多样性、训练预算；不能把全部提升归因于数据多样性。
- 对真机迁移首先核验视觉与手部本体分布、底层可执行性，再做任务层比较。
- 任务特定事件是实现的仿真机制，并非严格物理重建；不把任务判据当真机安全保证。

## 工程实践与局限

12 月 30 日代码与数据发布。三个仓库 MIT，数据卡 MIT，第三方模型、资产和 Isaac Sim EULA 独立。公开训练支持七类策略，论文主要评测四类；Problem 1 文件及留出资产不公开，榜单完整五场景尚无成绩。数据仓 HF 12月31日新版（14888935）API 总存储约380.37 GB（旧快照378.47 GB）；重新核对全部50任务元信息，200示范/任务、10000 episode、29,022,311帧与原统计一致，四路图像、48D state /80D action 不变。未复核视频及 parquet 字节；单任务可按需下载，Isaac Sim 全链路需 RTX GPU，CPU headless 不等价视觉评估。源代码核验运行了 5 项无仿真 schema/阶段聚合断言，核对全部 50 数据元信息；未复跑 GPU 训练、物理环境或真机，未完整下载数据。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)
- [模仿学习](../methods/imitation-learning.md)
- [具身评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)

- [BEHAVIOR-1K](./behavior-1k.md)
- [HumanoidArena](./paper-humanoidarena.md)
- [SONIC](./nvidia-sonic.md)
- [TWIST2](./paper-twist2.md)
- [具身模型测评纵深](../../roadmap/depth-embodied-eval.md)
- [移动操作纵深](../../roadmap/depth-loco-manipulation.md)

## 推荐继续阅读

- [BHDDL 任务定义](https://github.com/Behavior-Humanoid/BHDDL)
- [官方文档与榜单](https://behavior-humanoid.stanford.edu/documentation/)

## 参考来源

- [论文原文归档](../../sources/papers/behavior-humanoid-2612-44088.md)
- [官网与数据核验](../../sources/sites/behavior-humanoid.md)
- [源码与运行入口](../../sources/repos/behavior-humanoid.md)
