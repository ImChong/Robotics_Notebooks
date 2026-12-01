---
type: entity
project_id: metacircle-supermimic-speedrun
project: https://github.com/MetaCircleAI/supermimic-speedrun
code: https://github.com/MetaCircleAI/supermimic-speedrun
tags: [metacircle-ai, humanoid, motion-tracking, model-based-rl, benchmark, training-efficiency]
status: complete
updated: 2026-12-01
summary: MetaCircle AI 固定 Unitree G1 跟踪任务、BONES-SEED 和评测器，比较单 H100 从头训练时间；公开 Joint policy 的 Adam 与 Muon 配方、权重和可查验记录。
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./metacircle-better-world-models.md
  - ./paper-supermimic.md
  - ./blinkmimic.md
  - ../methods/model-based-rl.md
  - ../methods/whole-body-motion-tracking.md
  - ../../roadmap/depth-rl-locomotion.md
original:
  - ../../sources/repos/metacircle-supermimic-speedrun.md
sources:
  - ../../sources/repos/metacircle-supermimic-speedrun.md
  - ../../sources/blogs/metacircle-better-world-models.md
  - ../../sources/repos/supermimic-unilab.md
---

# SuperMimic Speedrun | 单卡 H100 人形全身动作跟踪训练竞速

## 一句话定义

SuperMimic Speedrun 是 MetaCircle AI 在固定 Uni-SuperMimic 任务与评测下发布的开放训练竞速：一个 H100 从头训练 G1 策略，按末次 checkpoint 超过固定全库回报门槛的训练墙钟排名。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| MLP | Multi-Layer Perceptron | Uni-SuperMimic 基线策略 |
| EMA | Exponential Moving Average | 平滑跟踪策略权重 |
| BF16 | Brain Floating Point 16 | 训练混合精度设置 |
| HBM | High Bandwidth Memory | 规则所用 H100 的 80 GB 显存 |

## 为什么重要

把[全身动作跟踪](../methods/whole-body-motion-tracking.md)的排行榜改成可核查的任务合同，避免将任意数据、GPU 或计时口径混比较。它也示范怎样分别看[基于模型的强化学习](../methods/model-based-rl.md)的训练时间、均值回报与失败分布。

## 核心原理

- **规则：** 单张 H100 SXM 80 GB，锁定 Uni-SuperMimic 提交、已处理 BONES-SEED 哈希、动力学与奖励。训练从头开始且算法和环境种子为 1，预算在启动前固定。仅末次 checkpoint 参加正式判断；试验允许复用同代码同硬件的编译缓存，不得复用学习状态、经验或外部训练数据。
- **策略：** 将 10 帧参考与 10 帧历史做成 20 token，用分组投影做联合注意力，两路各自经 SwiGLU 再汇合为关节动作。策略从 9.12M 降到 1.67M，发布记录同时保留公共工程优化：BF16、编译、无同步训练循环、可微世界模型更新 CUDA Graph、合并有限性检查与遥测；两条参赛配方也避免从片段最后一帧取没有下一状态的训练转移。
- **Muon 方案：** 同一 Joint 策略，策略和世界模型的指定隐藏矩阵用 Muon，输入映射、动作头、偏置或归一化等其他参数用 Adam；critic 仍为 Adam，但也使用统一的 1.2e-3 学习率。记录同时把预算从 2,600 降到 1,600 步，不是只换优化器名称的消融。
- **计量：** 从首次 replay prefill 仿真步到 final checkpoint 完成落盘并同步，含训练中编译与捕获，不含启动加载和最终评测。评测 seed 为 0，16,384 并行环境覆盖 129,487 段等权归一化回报；严格大于 0.9363 才合格。

```mermaid
flowchart LR
  S["固定任务、动作库、训练 seed 与步数"] --> P["首次 replay 仿真步，启动计时"]
  P --> W["拟合世界模型，想象 rollout 更新策略"]
  W --> C["最后的 checkpoint 落盘并同步，停止计时"]
  C --> E["固定评测器跑完整动作库"]
  E --> Q["等权 norm_return 严格大于 0.9363"]
```

## 实验与评测

| 配方 | 达标耗时 | 迭代 | 全库 norm_return | 未完整跟踪片段 |
|---|---:|---:|---:|---:|
| 原 MLP + Adam（参考） | 65.33 min | 6,400 | 0.9363990 | 352 |
| Joint + Adam | 27.57 min | 2,600 | 0.9364643 | 433 |
| Joint + Muon/Adam | 16.08 min | 1,600 | 0.9393044 | 590 |

MLP 时间是较长运行中第一次过线的 learner 日志，不含 replay prefill，不是当前参赛计时。后两项按竞速计时且复用编译缓存。Muon 虽提高平均回报、缩短约 41.7% 计时，却多失败 157 段，排名不能代替失败敏感任务的验收。

## 工程实践

1. 从 [README](https://github.com/MetaCircleAI/supermimic-speedrun#run-the-current-record) 按 Linux / Python 3.12 / H100 环境准备固定 Uni-SuperMimic、机器人资产与受许可约束的 BONES-SEED。使用数据处理入口生成 `bones_seed_compact.pt`；launcher 核对源提交和数据哈希。
2. 通过 `run.sh` 跑当前配方，或 `tools/run_record.py --record` 选冻结记录；预先保存预算、seed、缓存冷热状态，检查 `training_complete.json` 与 `RECORD.json`。
3. 先用官方 `verify_records.py --full` 与 `run_record.py --verify` 核对发布记录。本次两项通过，重算三个 129,487 片段的均值，检查两个发布权重及快照源码；未执行模型反序列化、GPU 复训或机器人部署。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant R as run.sh / tools/run_record.py
  participant P as train/pipeline.py
  participant T as train_entry.py / learner
  participant E as eval_one.py
  participant F as 记录与 checkpoint
  R->>R: 校验 Uni-SuperMimic rev 与 motion SHA256，解析配方
  R->>P: 指定单卡、训练预算与运行目录
  P->>T: launch_train.py 启动固定迭代训练
  T->>T: 首次 replay prefill 开始计时，更新世界模型与策略
  T->>F: 刷写末权重，CUDA 同步后记录训练耗时
  P->>F: 核对完成状态和最终迭代
  P->>E: 只评估最终 checkpoint
  E->>F: 写逐片段数据及全库摘要
  P->>F: 汇总 RECORD.json 与过线状态
```

## 局限

训练动作库的覆盖不是未见动作泛化，也不等同于真机可靠性、机载推理时延或含部署的总用时。单 seed 纪录与冷启动跨硬件性能不可互推。原论文的库规模、训练实现和报告基线与此速跑并非同一实验；博客的 26.6 分钟是另一个对照口径。

## 关联页面

- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 定位固定任务合同、单卡墙钟竞速与长尾失败分布拆分在评测分层中的位置。
- [原版 SuperMimic](./paper-supermimic.md) · [三种世界模型架构案例](./metacircle-better-world-models.md)
- [BlinkMimic](./blinkmimic.md)：另一条工程加速路线，不做跨规则速度榜。
- [RL Locomotion 路线](../../roadmap/depth-rl-locomotion.md)

## 参考来源

- [Speedrun 源码、规则与纪录归档](../../sources/repos/metacircle-supermimic-speedrun.md)
- [Uni-SuperMimic 归档](../../sources/repos/supermimic-unilab.md)
- [作者控制案例原文归档](../../sources/blogs/metacircle-better-world-models.md)

## 推荐继续阅读

- [固定规则](https://github.com/MetaCircleAI/supermimic-speedrun/blob/3a4d1e1ed6bd68962f2797ac9f6c67d93beb1a87/RULES.md)
- [16.08 分钟记录与优化器拆分](https://github.com/MetaCircleAI/supermimic-speedrun/tree/3a4d1e1ed6bd68962f2797ac9f6c67d93beb1a87/records/2026-11-26_joint_muon)
