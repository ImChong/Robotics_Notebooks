---
type: method
tags: [imitation-learning, language-conditioned, zero-shot, google-robotics, manipulation]
status: complete
updated: 2026-12-12
related:
  - ./imitation-learning.md
  - ./dial-instruction-augmentation.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/bc-z-arxiv-2202-02005v1.md
  - ../../sources/blogs/ted_xiao_embodied_three_eras_primary_refs.md
summary: "BC-Z 结合真机示范与人工接管，用语言或视频表征驱动闭环行为克隆。论文语言条件在 29 项留出任务上平均 32%，24 项非零子集平均 44%。"
original:
  - ../../sources/papers/bc-z-arxiv-2202-02005v1.md
---

# BC-Z（机器人模仿学习的零样本任务泛化）

## 一句话定义

**BC-Z** 用语言或人类演示视频指定任务，以真机示范及人工接管产生的纠偏数据训练单个图像到动作策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| BC | Behavior Cloning | 监督式行为克隆 |
| HG-DAgger | Human-Gated Dataset Aggregation | 人员按需接管，聚合执行偏离后的专家示范 |
| FiLM | Feature-wise Linear Modulation | 用任务嵌入产生按通道的缩放和偏置 |

## 为什么重要

新任务可以只换条件，不为每条指令重新训练策略。HG-DAgger 则把纠偏动作带进训练分布，补足只从原始专家轨迹学习看不到偏离状态的问题。

## 主要技术路线与核心机制


```mermaid
flowchart LR
  D["专家遥操作与策略中的人工接管"] --> T["聚合机器人示范和位姿变化标签"]
  L["语言嵌入，或语言对齐后的人类视频嵌入"] --> P["FiLM 条件视觉策略"]
  O["当前机器人 RGB 图像"] --> P
  T --> P
  P --> U["训练预测未来动作，执行只取第一步"]
  U --> O
```

- 100 项操作训练任务先采集 11,108 条纯专家示范，再经过 16 轮共享自治增加 14,769 条，共 25,877 条；人类视频另计 18,726 个视角样本。
- 冻结句编码器给 512 维条件；视频分支用行为克隆梯度和余弦语言回归对齐。图像经 FiLM-ResNet 与动作头，输出末端位置/轴角增量和夹爪角。论文按位姿变化自适应选未来步来构造增量，在训练中预测轨迹，推理只执行首步并重新观测。
- §6.2 的语言条件在 29 项真机留出任务总体平均 32%，有非零语言成功的 24 项平均 44%，不是任意未见任务的 44%；视频条件在 9 项留出任务非零，评测指令使用 10 段人类视频均值，不是单视频零样本。

## 工程实践

先固定任务、物体组合和干扰物数量，在同样的真机协议下同时记录全部任务平均、非零子集和人工接管频次。复现实验要区别公开语言模型训练口与真机遥操作/安全接管；不能以离线损失替代闭环结果。

### 源码运行时序（语言配置，静态核对）

```mermaid
sequenceDiagram
  participant Trainer as run_t2r_trainer
  participant Input as WeightedRecordInputGenerator
  participant Model as BCZModel
  participant Loss as training_outputs
  Trainer->>Input: train_eval_model 根据 Gin 加载两个任务族 TFRecords
  Input->>Model: BCZPreprocessor 整理 RGB 和动作标签
  Trainer->>Model: inference_network_fn 读取 sentence_embedding
  Model->>Model: resnet_film_network 与 infer_outputs 生成动作组件
  Trainer->>Model: model_train_fn 传入预测和标签
  Model->>Loss: 按动作组件计算训练损失
```

受 [公开 Gin 配置和代码](https://github.com/google-research/tensor2robot/tree/034f49c435168151930c6a07abea48b0df58b74b/research/bcz) 限定，未安装依赖、下载数据或运行训练。

## 局限

训练中的任务语句多遵循动词加名词的结构，场景和物体变化的成功率不均，视频条件更弱；不能据此承诺任意语言、任意硬件或机器人无失败运行。

## 推荐继续阅读

先看原文图 3、§6.2 表 2 和附录 C–E，再对照公开语言配置与任务划分。

## 关联页面

- [部分可观测决策过程](../formalizations/pomdp.md)
- [Behavior Cloning](./behavior-cloning.md) · [Imitation Learning](./imitation-learning.md) · [DIAL](./dial-instruction-augmentation.md)
- [操作任务](../tasks/manipulation.md) · [具身三个时代](../queries/robot-learning-three-eras-narrative.md)

## 参考来源

- [论文与代码核对](../../sources/papers/bc-z-arxiv-2202-02005v1.md)
- [Google Research 作者文章](https://research.google/blog/can-robots-follow-instructions-for-new-tasks/)
