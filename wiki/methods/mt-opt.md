---
type: method
tags: [rl, multi-task, manipulation, google-robotics, off-policy]
status: complete
updated: 2026-12-12
related:
  - ./qt-opt.md
  - ./reinforcement-learning.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/mt-opt-arxiv-2104-08212v2.md
  - ../../sources/blogs/ted_xiao_embodied_three_eras_primary_refs.md
summary: "MT-Opt 用图像成功检测器按相关技能重标整回合，并平衡各任务及成功失败样本，再学习任务条件连续动作 Q；真机评估 12 项基本任务。"
original:
  - ../../sources/papers/mt-opt-arxiv-2104-08212v2.md
---

# MT-Opt（规模化多任务机器人强化学习）

## 一句话定义

**MT-Opt** 把 [QT-Opt](./qt-opt.md) 改成按任务选动作的多任务 Q 学习系统，在多台真机之间共享经验，并按技能关系与终局视觉成功检测重标回合。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习 |
| SD | Success Detector | 依据终局图像检测指定任务成功与否 |
| RLDS | Reinforcement Learning Datasets | 开放回合及步骤数据格式 |
| TFDS | TensorFlow Datasets | TensorFlow 数据集目录和加载系统 |

## 为什么重要

容易的宽泛任务可以为更难的细分任务提供正负样例；难任务不再完全依赖自身成功采集，但任意任务互相共享会扰乱学习。

## 主要技术路线与核心机制


```mermaid
flowchart LR
  R["真机按任务采集并保存回合"] --> E["依技能分组路由到相关任务"]
  E --> S["成功检测器读取终局图像并给各任务重标"]
  S --> B["分任务、分成功失败采样"]
  B --> Q["共享且由任务条件化的连续动作 Q"]
  Q --> R
```

- 算法 1 重标整个回合而非单个转移，保留跨任务正负例；本文的技能组由人工定义。再对任务比例和单任务内正负比例重平衡。
- 七台真机数据训练和评估 12 项语义抓取、放置等任务，主比较使用离线训练。表 II 中按技能重标加平衡，12 项平均 0.58、六项数据最少的任务平均 0.50；原任务采样且不平衡为 0.32/0.18；全共享加平衡为 0.35/0.21。
- §VII-F 向 14 项扩展时新增 11K 次拾布、3K 次覆盖尝试，成功率 70%/44%，只用新数据的基线 33%/5%。这是新增数据微调，不是零样本完成新技能。

## 工程实践

先用成对的正负终局样例检查成功检测器能否区分任务而不是工作台背景。把同组重标、全重标、不共享三套采样和训练分支做对照，分别报任务宏平均与稀缺任务成绩。

### 源码运行时序（公开数据加载器，静态核对）

```mermaid
sequenceDiagram
  participant B as MtOpt
  participant G as _split_generators
  participant W as Beam worker
  participant T as TFRecordDataset
  B->>G: 按 rlds 或 sd 选择分片和 split
  G->>W: _generate_examples 枚举文件
  W->>T: _generate_examples_one_file 读取并解码记录
  T-->>W: 回合步骤或带 success 标记的图像
  W-->>B: 用 episode_id 或 task_code 生成样本键
```

[加载器](https://github.com/tensorflow/datasets/blob/v4.9.9/tensorflow_datasets/robotics/mt_opt/mt_opt.py) 的 `rlds` schema 有动作、图像、状态与 episode flags，但未声明每步 reward；`sd` 是单独图像标注。此源码时序不意味着论文训练集的重标、平衡、控制和机器人采集流程都已发布。未运行。

## 局限

视觉终局可判定是任务前提；遮挡、终局外的过程要求或组内语义差异会迫使改奖励与采样。跨任务共享依赖数据分布，公开加载器不等同论文全栈。

## 推荐继续阅读

先看 IV-B 和表 II 对比过度共享，再读 VII-E/F 对比离线重标与新增数据微调。

## 关联页面

- [MDP](../formalizations/mdp.md) · [QT-Opt](./qt-opt.md)
- [强化学习](./reinforcement-learning.md) · [操作任务](../tasks/manipulation.md)
- [具身三个时代](../queries/robot-learning-three-eras-narrative.md)

## 参考来源

- [论文及公开数据源码核对](../../sources/papers/mt-opt-arxiv-2104-08212v2.md)
