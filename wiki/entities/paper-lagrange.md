---
type: entity
status: complete
project_id: lagrange
arxiv: "2612.33284"
paper_url: https://arxiv.org/html/2612.33284v1
code: https://github.com/PoirotJin/Lagrange
tags: [simulation, reinforcement-learning, mujoco-warp, gpu, casia, ucas, bit]
topic: [simulation, reinforcement-learning]
updated: 2026-12-23
summary: Lagrange 在单张 GPU 上按场景拓扑编译 MuJoCo Warp 仿真桶，为每桶隔离接触池，并在策略采样边界按需扩容。
sources:
  - ../../sources/papers/lagrange.md
  - ../../sources/repos/lagrange.md
original:
  - ../../sources/papers/lagrange.md
related:
  - mujoco-warp.md
  - ../methods/ppo.md
  - ../tasks/locomotion.md
---

# Lagrange：异构机器人场景的拓扑编译与接触池隔离

## 一句话定义

Lagrange 在 MuJoCo Warp 上把地形、物体数量或关节结构不同的环境编译到多个 GPU 仿真桶中，为每桶分配独立接触预算，并在训练采样边界扩容。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GPU | Graphics Processing Unit | 在一张显卡上并行推进多个仿真桶。 |
| DOF | Degree of Freedom | 活跃与填充自由度共同影响动力学开销。 |
| CCD | Convex Collision Detection | 本论文以此标记凸碰撞路径及其暂存区成本。 |
| EPA | Expanding Polytope Algorithm | 凸碰撞路径的算法之一，关联每接触点的暂存开销。 |
| DP | Dynamic Programming | 在允许的候选分区中搜索成本与显存的 Pareto 前沿。 |
| RL | Reinforcement Learning | 用批量仿真采样训练策略。 |
| PPO | Proximal Policy Optimization | 论文用于比较端到端策略训练的算法。 |
| GAE | Generalized Advantage Estimation | 用于估计优势，四状态实现显式处理失效转移。 |
| VRAM | Video Random Access Memory | 编译和运行时扩容受到显存预算约束。 |
| NVML | NVIDIA Management Library | 主实验用它按进程统计峰值显存。 |
| FPS | Frames per Second | 此页指每秒环境步数，分别报告仅仿真与端到端训练。 |
| IQM | Interquartile Mean | 对结果中间一半计算均值，论文另报告 bootstrap 置信区间。 |
| CPU | Central Processing Unit | 独立 MuJoCo 评测使用 CPU 后端。 |
| OOM | Out of Memory | 统一填充基线在部分并行规模下触发的显存不足。 |

## 为什么重要

统一填充会在每个环境实例里分配最大场景所需的对象和自由度。把闲置物体停在半空可以避免接触，但仍须为其状态和工作区付费。把每种拓扑拆成独立实例串行步进又会增加提交开销。Lagrange 让兼容场景共享一套静态结构，同时把杂物堆等高接触场景的容量压力限制在所属桶。故障样本往往集中在任务最需要学习的接触状态，因此还需单独处理这些转移。

| 项目 | 信息 |
|---|---|
| 原文 | [arXiv:2612.33284v1](https://arxiv.org/abs/2612.33284v1)，2026-12-20 |
| 作者 | Fangcheng Jin、Yuqi Wang、Xiaoze Yuan、Guodong Yang、Zhengtao Zhang、En Li、Xinran Yu、Hongzheng Sun、Xiaolong Hui、Tianbo Yang、Boqian Liu |
| 机构 | 中国科学院自动化研究所、中国科学院大学人工智能学院、北京中科慧灵机器人技术有限公司、北京理工大学（[逐人署名对应](../../sources/papers/lagrange.md)） |

## 核心原理

1. **拓扑编译（§ III-A，算法 1）。** 将场景配方按对象槽数、关节物体签名和地形分组。不同地形或不同的非空关节物体签名不能合并。在各地形类内按活跃自由度排序，只枚举连续的候选段，以活跃和闲置自由度、地形因子及每桶启动开销估计步进成本，并单独计入凸碰撞暂存区。论文所测凸碰撞路径约需 16.8 KB/接触点。Pareto DP 保留成本与显存的非支配解，再跨地形按总预算合并。最优性限于候选空间和解析成本模型。
2. **接触池隔离与两阶段容量控制（§ III-B）。** 每桶有总接触容量 (C_b) 和每环境约束上限 (J_b)。论文第一阶段用每桶 256 个环境、40 步随机动作探测，以 99.9 分位数加 1.30–1.35 倍裕量并对齐容量。第二阶段在 GPU 记录整段采样的峰值和溢出，在采样边界读取。达到 90% 或出现新溢出时提议增长 1.5 倍，并检查配置上限及设备空闲显存。获准后只重分配该桶并重新捕获计算图，保留位置、速度、执行器状态、外力等状态与求解器热启动量。已经受影响的转移按故障语义处理。
3. **仿真故障与学习接口（§ III-C）。** 策略动作按桶分发，物理步进与检测结果汇总后返回统一批次。将仿真故障作为真实终止，会使错误的优势沿时间递推。严格模式遇故障停机，兼容模式将故障转成零奖励的超时自举，四状态 GAE 则切断失效行的反向递推，并从损失与统计更新中剔除失效样本。掩码只能阻断错误传播，恢复高接触样本的覆盖仍依赖合适的容量。

## 流程总览

依据 v1 图 1、算法 1 和第 III 节。

```mermaid
flowchart TD
  Recipe["单本体场景配方、硬件标定和显存预算"] --> Compiler["按拓扑分组并搜索可行的 Pareto 分区"]
  Compiler --> Probe["逐桶接触与约束容量探测"]
  Probe --> Buckets["独立接触池与 CUDA Graph"]
  Learner["共享策略与学习器"] -->|分发动作| Buckets
  Buckets -->|汇总观测、奖励和故障标记| Handler["故障处理与有效性约定"]
  Handler --> Learner
  Buckets -->|跨步峰值与溢出计数| Guard["采样边界检查容量与显存"]
  Guard -->|获准时迁移状态并重建目标桶| Buckets
```

## 源码运行时序图

以官方 `lagrange train g1-4topo` 为入口，对应仓库标签 `v0.1.0-arxiv`。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as lagrange.cli
  participant Session as training.lifecycle
  participant Builder as tasks.builtins
  participant RL as OnPolicyRunner 与 HumaLabRslRlVecEnv
  participant Env as InteractiveBucketedEnv
  participant Sim as HumaLabManagerEnv
  participant Guard as MonotonicHighWaterGuard
  CLI->>Session: _cmd_train 加载配置并调用 run_training_session
  Session->>Builder: _build_g1_4topo 解析 G1 XML 并探测各桶容量
  Builder->>Env: 构造三个 BucketSpec 对应的环境
  Session->>RL: 创建训练器和向量环境适配器
  loop 策略采样
    RL->>Env: step 传入动作批次
    Env->>Sim: 分桶调用 step_launch_physics
    Sim-->>Env: 汇总物理后处理与接触溢出标记
    Env-->>RL: 合并观测、奖励和有效性掩码
  end
  Session->>Guard: 迭代回调按配置检查峰值与显存
  opt 允许扩容
    Guard->>Sim: resize_contact_budget 迁移状态并重捕获图
  end
```

这个入口使用预定义分区、共享流和 30 步容量探测。验证通用编译走 M3 脚本和 `SceneCompiler.compile`。第三方 `OnPolicyRunner` 路径支持严格与超时兼容模式，入口显式拒绝需要掩码训练器的 `validity_aware`。

## 工程实践

- 先用 `lagrange doctor` 核对依赖与资产，再执行仓库 README 的训练命令。保留 `manifest.json` 里的源码版本、资产路径与校验值，以及配置、种子、峰值显存、每桶丢样率和扩容拒绝记录。
- 阅读[官方源码归档](../../sources/repos/lagrange.md)的入口表。M3 核查编译与容量控制消融，P0-3 检查渐进扩容，M4 检查 GPU 进程间断点续训。训练配置、脚本和参考锁文件均可公开获取，运行所需的机器人 XML 和关联资产需另备。

## 实验与评测

主实验单卡使用 **RTX 5880 Ada（48 GB）**，软件版本为 MuJoCo 4.1.0、MuJoCo Warp 4.1.0、Warp 1.17.0、PyTorch 2.8.0+cu128 与 rsl-rl-lib 6.1.0。各实验臂独立进程运行，动态吞吐测试施加正弦动作，学习评测另使用纯 CPU MuJoCo 4.1.0 检查位移和速度跟踪。

| 实验与条件 | 对照及原文结果 |
|---|---|
| Franka 9-DoF 四拓扑，表 I / 图 2 | 单方块、抽屉加方块、6 方块和 16 方块，比例 50/25/15/10。同引擎六臂对照含统一填充、四实例串行（Oracle/固定池）、四桶多流、融合固定池与自适应。32,768 环境时，自适应相对 Unified Oracle 为 636.3k / 373.1k FPS、9.37 / 44.72 GB（约 1.71×、少 79%），该轮仿真零丢样。4,096 环境的三种子 PPO 相对固定池串行为 189.7k / 103.4k FPS（约 1.84×）。与统一填充的五配对种子、匹配预算 PPO 另报告 187.2k / 149.7k FPS（1.25×）。 |
| G1 编译泛化，表 II | 12 个未见的 10/12 拓扑负载，显存上限 12/16/24 GB。自动编译 12/12 可行，统一填充和不计填充代价的贪心均 9/12。与共享成本模型的贪心实测吞吐接近。移除 CCD 成本后最大偏推车负载低估 6.6 GB。 |
| G1 四拓扑跨显卡容量，图 2c | 三张卡分别单卡测试。按图中约数，统一填充 → 自适应的最大可行并行环境数为 T4（16 GB）16k → 33k、L4（24 GB）49k → 131k、5880 Ada（48 GB）33k → 98k。数字取自各卡独立容量探测。 |
| 故障消融，表 IV / 图 3 | Franka 离线梯度审计中，5% 接触相关丢样时，最密集桶的梯度余弦由误作终止的 −0.214 提升至四状态 GAE 的 0.908。G1 在线低配额试验（4,096 环境、180 迭代、3 配对种子）中，四状态掩码组丢样 6.13%，带扩容控制的实验臂 0.085%，高配额 Oracle 0.003%。2→6→12 箱课程里，跨步峰值控制扩容三次，合计暂停 1.10 秒，12 次超预算请求均被拒绝。 |
| G1-29DoF 四拓扑学习与耐久，表 V / 图 4 | 平地、粗糙高程场、带关节推车、12 箱杂物，比例 50/20/20/10。5 配对种子、16,384 环境、200 迭代：相对统一填充为 131.8k / 92.7k 端到端 FPS、8.89 / 13.05 GB，回报及推车阈值约快 1.4×，计入冷启动容量探测后为 1.24–1.28×。耐久试验（3 配对种子、8,192 环境、2,000 迭代）达到 80% 杂物穿越阈值耗时约减半。 |

## 结论

**固定显存下同时训练多种场景，先检查凸碰撞工作区和丢样集中在哪些桶，再判断分桶与扩容的收益。**

1. 选分区时同时看峰值显存、动态吞吐与地形保真度。全拆通常节省填充，却会增加每桶启动成本。
2. 比较训练方案时固定仿真版本、场景比例和评测阈值，分别报告端到端吞吐、含冷启动耗时及独立评测成绩。
3. 单独记录每桶丢样率。全局平均可能掩盖最密集场景长期缺样，四状态 GAE 也无法从丢弃的样本学习。
4. 确认扩容前后状态一致，保留超预算拒绝记录。状态迁移的逐位一致只覆盖被迁移的状态量。

## 与其他工作对比

论文表 III 的 mjlab、Newton、Isaac Lab 和 Genesis 探针用于辨认拓扑能力或资源瓶颈，环境资产、求解器与任务口径有差异。mjlab 另有同版本 MuJoCo Warp 3.10 对照：其统一 G1 配置 8k 环境用 42.8 GB、16k OOM，Lagrange 在 8k / 16k 分别用 3.4 / 6.2 GB。机制归因主要看表 I 的同版本六臂；跨框架容量探针和 GPU 物理 FPS 不能直接换算为训练优势。

## 局限与风险

- 自动编译面向单一机器人本体。Go1、G1-21DoF 与 G1-29DoF 的联合训练依赖人工按本体分桶、桶内归一化。其 G1-29DoF 航向方差更大。
- 峰值显存模型省略 Warp 的跨桶池复用，可能保守划分。单调扩容会保留需求回落后闲置的容量，预算耗尽仍会限制后续采样。
- 论文主实验覆盖单卡及 CPU sim-to-sim，真机与多卡扩展留待后续。公开仓库为 Apache-2.0，发布了训练和验证入口。已核查的标签与 Releases 中未见外部资产包、预训练权重或完整实验原始记录。本次入库通过论文与源码核对记录作者的测量。

## 关联页面

- [MuJoCo Warp](mujoco-warp.md) — 底层仿真、批处理与求解器。
- [PPO](../methods/ppo.md) — 优势估计与策略更新。
- [Locomotion](../tasks/locomotion.md) — 速度跟踪与复杂地形任务。
- [RL 运控纵深路线 Stage 2](../../roadmap/depth-rl-locomotion.md) — 混合场景采样和计时口径。
- [跨本体迁移纵深路线 Stage 3](../../roadmap/depth-cross-embodiment.md) — 手工分桶和逐本体归一化。
- [接触丰富操作纵深路线 Stage 3](../../roadmap/depth-contact-manipulation.md) — 密集接触桶的样本完整性检查。

## 参考来源

- [Lagrange 论文原文归档](../../sources/papers/lagrange.md)
- [Lagrange 官方仓库归档](../../sources/repos/lagrange.md)

## 推荐继续阅读

- [MuJoCo Warp 官方源码与文档入口](https://github.com/google-deepmind/mujoco_warp)
- [论文 § IV 与表 I–V](https://arxiv.org/html/2612.33284v1#S4)
