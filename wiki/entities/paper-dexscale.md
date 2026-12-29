---
type: entity
project_id: dexscale
arxiv: "2612.04162"
project: https://dex-scale-framework.github.io/
code: https://github.com/NVlabs/DexScale
repository_owner: NVlabs
tags: [paper, repo, nvidia, reinforcement-learning, distributed-training, humanoid]
status: complete
updated: 2026-12-29
summary: "把强化学习的仿真采样、GPU 经验缓存和学习器拆分为各自可编辑和扩缩容的组件。"
original:
  - ../../sources/papers/dexscale_arxiv_2612_04162.md
  - ../../sources/repos/dexscale-v1.md
sources:
  - ../../sources/repos/dexscale-v1.md
  - ../../sources/papers/dexscale_arxiv_2612_04162.md
related:
  - ../methods/reinforcement-learning.md
  - ../methods/ppo.md
  - ../methods/agent-planning-feedback.md
  - ../tasks/humanoid-locomotion.md
---

# DexScale：可在线编辑的解耦式机器人持续学习框架 | DexScale: A Disaggregated, Live-Editable Framework for Continual Robot Learning at Scale

## 一句话定义

将仿真采样、GPU 经验缓存和策略学习拆成各自可调整的组件，让研究人员与语言模型智能体在作业运行中修改任务、奖励及计算资源，不必每次重启整套作业。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习 |
| PPO | Proximal Policy Optimization | 用作同步及解耦训练的对照 |
| ADR | Automatic Domain Randomization | 实验中难度自动递增的域随机化课程 |
| DoF | Degrees of Freedom | 演示中由策略实际控制的关节自由度 |

## 为什么重要

大规模仿真作业变更奖励时，重建场景本身可能比改代码更慢。DexScale 的重点是缩短反复试验的周转时间，同时显式定义兼容状态，而不是假设运行中的任何改动都无需复位。

## 核心机制与流程

```mermaid
flowchart LR
    A["研究者或智能体提交变更"] --> B["控制面判断保留与重置边界"]
    B --> C["仿真采集器生成经验"]
    C --> D["发布本节点 GPU 缓存槽"]
    D --> E["学习器持租约读取已写满槽"]
    E --> F["跨节点聚合梯度"]
    F --> G["发布新策略与归一化统计"]
    G --> C
    F --> H["评测并保存带亲缘的检查点"]
    H --> A
```

- 轨迹不经 CPU，也不跨节点；各节点的学习器同步梯度。缓存先写满再发布，读取时持有租约防止覆盖；不同算法分别配置采样、保留和流量控制。
- 原地改奖励只改变后续采集，不会重算缓存里已有的奖励。扩缩学习器在更新边界切换，新加入者继承当前策略和优化器状态；需要新学习进程的变更可从检查点恢复，但其缓存从空开始。
- 仿真场景仅在兼容时继续驻留；换机器人、并行环境数或物理引擎时需要重建。采集器异步使用已发布策略，轨迹可能落后，策略版本差异不能当作同步 PPO 处理。

## 实验与评测

- **Kuka–Allegro 四 GPU，达到 ADR 50：** 解耦方案 2.47±0.10 小时（6 次，平均 9.9 GPU 小时），同步方案 7.33±0.41 小时（4 次，29.3 GPU 小时）。这是两套训练配方的 2.97× 墙钟对比；并行环境数为 3,072 对 16,384、每次 PPO 更新轮数为 1 对 5，不能把增益归因到解耦这一项。
- **奖励改版：** 四 GPU、16,384 环境热场景复用至首个训练指标 28 秒，对照完整重启 423 秒；各路径开发期间计时一次且不含节点调度等待，28 秒也不等同只热替换采集器的时延。PhysX 138.4→3.8 秒和 Newton 21.7→1.4 秒是更窄的纯仿真初始化口径。
- **持续试验：** 一项弹性实验在同一作业内顺序加入 5 项技能；另一项 Unitree H2 研究由人查看滚动视频、智能体看指标并调整，9 天发起 1,021 次训练，涉及 8 项任务的专用策略。两者均在仿真中，不是同一个 8 技能真机策略。

## 与其他工作对比

不同于紧耦合采样与更新的 [PPO](../methods/ppo.md) 常规运行配方，解耦改变的是组件生命周期与经验搬运方式；当物理引擎或渲染器不同，仍要求数据共享坐标系、单位、动作约定。双引擎评测的 ADR 难度各自定义，报告中的跨引擎表现不等于已证实跨仿真到真机迁移。

## 源码运行时序图

2026-12-17 已核对 [官方发布源码](https://github.com/NVlabs/DexScale/blob/333a34ff0a60efd3ba37654d364e2381f994e14f/src/dex_scale/runners/rollout.py)与[学习器入口](https://github.com/NVlabs/DexScale/blob/333a34ff0a60efd3ba37654d364e2381f994e14f/src/dex_scale/runners/learner.py)，下图来自静态核对。

```mermaid
sequenceDiagram
    participant A as rollout runner
    participant B as GPU replay
    participant C as learner runner
    A->>B: 发布已采集轨迹
    B->>C: 读取经验并更新策略
    C-->>A: 返回执行状态或更新结果
```


## 工程实践

**Release 1.1.0（2026-12-29 复查）：** [官方发布提交](https://github.com/NVlabs/DexScale/commit/bc8a6354251dc6b0c7f217c08277862394fde756) 更新为 Isaac Lab v3.1.0 / Isaac Sim 6.3.0.0 / DexRL 1.1.0，Linux x86_64、Python 3.12、NVIDIA 驱动 ≥580.65.06。先安装锁定模拟器栈（uv sync --frozen --inexact），再以 editable 方式安装 DexRL/DexScale 并应用 stage-reuse patch，此后避免在 Lab checkout 重新 uv sync/run 覆盖补丁。Recorder Rerun 服务器生命周期由 Isaac Lab 管理，stage reuse 保留 visualizer、完整 teardown 关闭服务器，pool worker 崩溃时清理同进程组残留子进程；新增测试针对 recording identity 和 worker 子进程清理。参见 [1.1.0 发布源码归档](../../sources/repos/dexscale-v1.md)。上述为静态源码和文档核对，并非新的性能实测，原论文 v2 数字保持不变。


每条实验记录保存场景、奖励、策略版本和检查点亲缘。调整前先列出允许保留的状态；检查某个任务是否被“更快的采集器”主导，以及无探索噪声的独立评测是否仍稳定。不要将跨版本奖励的混合缓冲当成来自同一目标函数。

## 局限与风险

[技能演示](https://dex-scale-framework.github.io/#skills)是仿真结果，作者说明未用示范或离线训练数据，部分技能承接较早学到的策略；这不等于所有技能从零训练，也不证明一个多技能真机策略。论文未证明无限持续学习而不遗忘，训练源码现已发布；本次未实跑，也未验证论文策略权重或 rollout 数据。发布许可限 NVIDIA 处理器上的非商业研究或评估。

## 结论

DexScale 给出如何持续运行并修改大型 RL 实验的架构；最有辨识度的口径是变更后恢复时间和状态保留契约，而非脱离训练配方的单个加速倍率。

## 关联页面

- [强化学习](../methods/reinforcement-learning.md) · [PPO](../methods/ppo.md)
- [智能体规划与反馈](../methods/agent-planning-feedback.md) · [人形机器人运动](../tasks/humanoid-locomotion.md)

- [DexRL](./nvidia-dexrl.md) 提供算法与经验契约；[Dex](./nvidia-dex.md) 提供灵巧任务。

## 参考来源

- [完整技术报告归档](../../sources/papers/dexscale_arxiv_2612_04162.md) · [官方项目页](https://dex-scale-framework.github.io/)

## 推荐继续阅读

- [仿真到真机工作流](../methods/sim2real-transfer-workflow.md)
