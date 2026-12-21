---
type: entity
project_id: wisp-weight-space-programming
tags: [paper, robotics, manipulation]
status: complete
updated: 2026-12-20
arxiv: "2612.29333"
summary: "用视觉语言模型在试验之间写小网络的结构与权重，试验中仅让小网络用关节与触觉反馈闭环控制。"
original: ../../sources/papers/paper-wisp-weight-space-programming.md
sources:
  - ../../sources/papers/paper-wisp-weight-space-programming.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../concepts/tactile-sensing.md
  - ../methods/ppo.md
---

# WISP：直接写权重的灵巧手策略 / WISP: Dexterous Manipulation Policies from Scratch via Weight Space Programming

## 一句话定义

用视觉语言模型在试验之间写小网络的结构与权重，试验中仅让小网络用关节与触觉反馈闭环控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| WISP | Weight-space Iterative Synthesis of Policies | 直接迭代写策略权重 |
| VLM | Vision–Language Model | 视觉语言模型 |
| PPO | Proximal Policy Optimization | 近端策略优化 |

## 为什么重要

将开放式推理移到试验间，使每拍控制仍能利用本地关节和触觉反馈。

## 核心原理

初稿由任务语言和运动学模型生成。试跑后，VLM 读侧视相机图像和传感序列，自己判断失败原因，再用数值沙盒计算候选权重。无显式标量奖励、成功标签、示范或梯度拟合；沙盒可做运动学和数值计算。快环使用关节状态、指尖接触力及历史状态/动作，不输入相机。窗口长也可随策略改写（§III–IV）。

```mermaid
flowchart LR
  A[任务和运动学] --> B[VLM 写结构与权重]
  B --> C[小网络凭关节与触觉闭环]
  C --> D[VLM 阅读录像和传感序列]
  D --> B
```

## 实验对比与复现边界

- 表 I：三项无扰动仿真，最多 32 次试验，在该比较的成功率口径内离匹配 PPO 检查点不超过 2.5 个百分点；网球平均旋转仅 9.71 rad，而 PPO 为 17.59 rad。仿真控制 20 Hz，不外推真机。
- 表 II：六项真机任务各生成一套策略，耗时 3.3–20 分钟、2–13 次试验；最终固定策略每项另评 30 次。螺母对准并旋入、开瓶盖、转网球各 30/30，螺丝刀对准 11/30。

布局变量有时被写死进权重，例如螺栓在试验前的位置；换布置后快环并不能通过图像更新它。扰动是在训练修订与评测时都施加，不是纯零样本扰动。

### 源码运行时序图

未核实到官方可运行源码，不绘制源码运行时序。

## 结论

WISP 的视觉语言模型位于试验之间，闭环运行的是小网络。

- 检查触觉反馈实际接进哪一层。
- 单独记录搜索试验和最终评测。
- 把未成功的任务与偶然成功的样本留在记录中。

## 工程实践

先在仿真检查小网络输入、运行频率和输出约束，保持策略搜索与最终评估分离。

## 局限

真机六项任务的少量试验不能外推到未见本体或通用技能库。

## 相关页面

- [agentic-manipulation-policies](../methods/agentic-manipulation-policies.md)
- [tactile-sensing](../concepts/tactile-sensing.md)
- [ppo](../methods/ppo.md)

## 参考来源与推荐继续阅读

- [论文原文（arXiv v1）](https://arxiv.org/abs/2612.29333v1)
- [来源与核对范围](../../sources/papers/paper-wisp-weight-space-programming.md)

## 关联页面

- [纵深路线](../../roadmap/depth-contact-manipulation.md)
