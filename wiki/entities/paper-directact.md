---
type: entity
project_id: paper-directact
arxiv: "2612.29037"
code: https://github.com/iPPLab/DirectAct
status: complete
updated: 2026-12-19
tags: [robotics, action-chunking, imitation-learning]
summary: "保留高层模型提供的条件，让动作专家直接回归整块动作而不滚动去噪。"
original: ../../sources/papers/paper-directact.md
sources:
  - ../../sources/papers/paper-directact.md
related:
  - ../methods/action-chunking.md
  - ../methods/imitation-learning.md
---

# DirectAct：动作专家单次直接预测动作块 / DirectAct: Action Experts Can Just Predict the Action Chunk without Denoising

## 一句话定义

保留高层模型提供的条件，让动作专家直接回归整块动作而不滚动去噪。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| VLA | Vision–Language–Action | 以图像和语言为条件产生动作 |

## 为什么重要

闭环控制不必把动作专家的每一步都视为不可删减；是否需要多步生成，应当与条件是否足以区分多种正确解一起判断。

## 方法与核心原理

把动作专家的输入与目标改为单次输出，和多步及一步基线比较。论文另外构造双路线示范，测试两条路径对同一观测不可辨时，确定性输出会在哪些位置取平均。

```mermaid
flowchart TD
  N0["观测经世界模型或视觉语言模型"] --> N1
  N1["动作专家一次前向"] --> N2
  N2["生成动作块"] --> N3
  N3["执行短窗口并更新观测"]
```

## 评测与对比

Fast-WAM/RoboTwin 的整体分数差距小于 0.25 个百分点；作者报告动作专家 7.74–9.47 倍加速，但整套策略只有 1.19–1.98 倍。

### 原文补充核对

直接预测器沿用动作专家，把投影后的动作内容置零、时间条件固定为 0（保留位置编码），用归一化示范动作块训练。RoboTwin 上把原来训练好的流匹配策略直接改成一步只有 79.06%，重新训练的 DirectAct 为 91.03%，十步流匹配为 91.26%。Franka 真机为 88.5% 对 89.5%，其中插圆柱为 41/50 对 50/50；30 Hz 是动作指令刷新。表 7 实测真机计算链路的专家/整策略约 5.06/44.90 ms，不含感知到电机全链路。

## 工程实践

下面是公开入口的静态调用顺序，不是运行结果。

```mermaid
flowchart TD
  N0["读取模型身份、检查点与归一化 NPZ"] --> N1
  N1["加载策略"] --> N2
  N2["按模型身份指定专家步数并运行"] --> N3
  N3["校验形状并写归一化动作 NPZ"]
```

## 局限

演示中同一状态兼容互冲路线时，直接回归可能落到两条路线中间；需分清多样性来自场景可见差别还是同一观测的多种正确动作。

## 关联

- [Action Chunking](../methods/action-chunking.md)
- [Imitation Learning](../methods/imitation-learning.md)


## 参考来源与继续阅读

- [作者原文](https://arxiv.org/abs/2612.29037v1) · [核对记录](../../sources/papers/paper-directact.md)
- [固定版本的源码入口](https://github.com/iPPLab/DirectAct/blob/f3400b1df565317c80d5a2f8969bb083652d1e9c/scripts/infer.py)（静态核对，未执行）
