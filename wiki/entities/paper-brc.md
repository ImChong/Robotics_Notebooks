---
type: entity
title: "Beyond Representation Collapse：动作学习如何重塑 JEPA 表征"
project_id: brc
arxiv: "2612.39328"
project: https://oionus.github.io/brc/
tags: [paper, jepa, manipulation, visual-representation, imitation-learning, zju]
status: complete
updated: 2026-12-25
summary: "对照冻结、投影、末层、全量适配，揭示高斯匹配和有效秩不能单调预测闭环控制；紧凑动作头加历史和夹爪读出。"
related:
  - ./paper-lewm.md
  - ../methods/visual-representation-learning.md
  - ../methods/robot-visual-perception.md
original:
  - ../../sources/papers/brc-arxiv-2612-39328.md
sources:
  - ../../sources/papers/brc-arxiv-2612-39328.md
  - ../../sources/sites/brc-project.md
---
# Beyond Representation Collapse：How Action Learning Reshapes JEPA Features for Robot Manipulation

## 一句话定义

在同一 JEPA 预训练初始化与动作头下比较视觉适配边界，发现分布防塌缩指标不能代替闭环操作能力评估。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| JEPA | Joint Embedding Predictive Architecture | 预测隐表示的预训练框架 |
| SIGReg | Sketched Isotropic Gaussian Regularization | 随机投影高斯匹配 |
| BC | Behavior Cloning | 示范动作监督 |
| ViT | Vision Transformer | 图像编码器 |
| H/G | History / Gripper reader | 历史条件与夹爪独立修正 |
| OFT | Optimized Fine-Tuning | 风格回归动作头对照 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Kunyi Tang、Shupei Gong、Haojie Zhang、Jing Wang、Shuailong Mou、Jun Wu、Qiuguo Zhu |
| 机构 | 浙江大学（Zhejiang University） |
| 原文 | [arXiv v1](https://arxiv.org/abs/2612.39328v1)，2026-12-23 |
| 项目 | [官网及三任务视频](https://oionus.github.io/brc/)；尚未发现公开策略代码/权重 |

## 为什么重要

防止表示成为常量或少数维度塌缩，仅说明特征分布有变化；抓取时几厘米偏差可能要求完全不同动作。一个 progress 探针很高的冻结编码器仍可能在闭环中错过物体。

## 核心原理

外部和腕部图像横向拼接，ViT-Tiny patch14 得 CLS 投影192维，与本体状态组合：LIBERO 的 EEF 位置、轴角、双指位置。相邻两观测 token 和单独 one-hot task token 更新后，当前 token 经过条件映射与 mixer 平行预测 K=8 动作；模拟执行完 chunk 才重规划。预训练时使用下一表示预测、SIGReg（1024投影/17节点）及物理辅助监督，控制时丢弃预测器/辅助头。BC 的 L1 动作损失按冻结、仅 projector、最后 block+projector、全量 fine-tuning 四种条件训练。H/G 在冻结 base 后各读最近四个决策快照：H 改 decoder condition，G 只改夹爪，首 chunk 另加 bias。Piper 为关节目标与连续夹爪宽度，不沿用模拟二值夹爪规则。

```mermaid
flowchart LR
  I["外部/腕部图像与本体"] --> E["ViT + CLS投影"]
  E --> T["相邻两观测 token"]
  Y["one-hot任务"] --> T
  T --> M["Transformer + 条件 mixer"]
  H["最近四次决策历史"] --> M
  M --> G["夹爪通道修正 G"]
  G --> A["八步动作块"]
```

## 实验与评测

| 视觉适配（主评估seed） | 成功率 | SIGReg ↓ | 有效秩 |
|---|---:|---:|---:|
| 冻结 | 55.22% | 1.205 | 92.56 |
| projector | 69.35% | 4.260 | 59.76 |
| last block+proj | 74.37% | 7.439 | 55.50 |
| 全量 | 87.33% | 2.448 | 74.17 |

三训练/三评估种子对的端点均值 54.77→86.82%（共用一个pretrain）。保留 SIGReg λ0.09 后 81.38% vs BC-only86.82%，paired interval 跨零 [−16.36,5.47] pp，即该设定下降不代表预训练正则无价值。三黑碗任务450配对 starts：冻结/投影/末层/全量 completions 149/306/318/442，冻结→投影144/157净增来自单方contact，末层→全量102/124来自双方contact，初态匹配不等于相同接触状态。

主实验1693演示、40个已知LIBERO任务，Base17M 86.82%，OFT-style58M 83.08%、FM83M 81.13%（比较区间跨零）；H+G 91.54%，夹爪首 chunk 开启单独追回149/233增益。2000全数据重新预训练的单checkpoint三评估seed94.88%，H20/G5三reader seed pair 95.25%，非主实验。Piper 3任务每30 demonstrations、每任务40 trials：101/120 vs PSG-JEPA 83/120，McNemar p=.0039；15匹配对部分 rerun，baseline视图与decoder亦不同。

## 与其他工作对比

- [LeWM](paper-lewm.md) 是预测预训练起点；这篇关注直接动作学习，而非计划时使用 latent rollout。
- Base 与 OFT 和 flow matching 采用同初始化/训练轮数；不是显著全面领先的结论。H/G 的附加训练与 40 epoch Base 对照仍有不同计算量。

## 工程实践

先固定数据/初始化和动作头，再比较 adaptation 边界；独立记录接触、lift、finish、夹爪首帧条件，不能仅按均值 success 或 rank 选择编码器。当前官网未链接可运行源码，源码运行时序图不适用；未复现。

## 结论

**防塌缩不等于可控制，应按实际动作与接触阶段验证。**

1. 在相同初态配对验证视觉微调。
2. 区分首动作/夹爪条件与长历史贡献。
3. 用任务接触、抬升、完成分层评价。
4. 真机结果限三个 Piper 任务，不外推到新本体和开放指令。

## 局限与风险

固定相机、已知 task ID、单初始预训练、探针训练轨迹可能重叠，未证明开放任务泛化或因果分离；无 GPU/真机独立复现。

## 关联页面

- [LeWM](paper-lewm.md)
- [视觉表征学习](../methods/visual-representation-learning.md)
- [机器人视觉感知](../methods/robot-visual-perception.md)

## 参考来源

- [全文及实验口径](../../sources/papers/brc-arxiv-2612-39328.md)
- [官方项目核对](../../sources/sites/brc-project.md)

## 推荐继续阅读

- [原文](https://arxiv.org/abs/2612.39328v1)
