---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "固定前向加噪和可学习的反向过程；噪声预测的简化训练损失与变分推导有关，训练单时间步不等于采样一步。"
project_id: ddpm
arxiv: "2006.11239"
code: "https://github.com/hojonathanho/diffusion"
original:
  - ../../sources/papers/shenlan-course-ddpm.md
sources:
  - ../../sources/papers/shenlan-course-ddpm.md
related:
  - ../methods/diffusion-policy.md
  - ../methods/action-chunking.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# DDPM：去噪扩散概率模型 / Denoising Diffusion Probabilistic Models

## 一句话定义

固定前向加噪和可学习的反向过程；噪声预测的简化训练损失与变分推导有关，训练单时间步不等于采样一步。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| DDPM | Denoising Diffusion Probabilistic Model | 带固定正向扩散与学习式去噪的模型 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["采样时间步与噪声"]
  N1["训练预测噪声"]
  N2["从高斯噪声按反向过程逐步采样"]
  N0 --> N1 --> N2
```

## 工程实践

图像生成质量来自论文图像实验；机器人 Diffusion Policy 需另外加入观测条件及动作块执行。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

训练随机选一个时间步并闭式加噪，采样原设置从高斯做 1,000 步反向去噪；简化噪声目标去掉 ELBO 的随时间权重。CIFAR10 训练参考集 FID 3.17 和测试参考集 5.24 不应混用。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

采样步数和调度器会影响时延；不要以图像 FID 代替机器人的任务成功。

## 关联页面

- [diffusion-policy](../methods/diffusion-policy.md)
- [action-chunking](../methods/action-chunking.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-ddpm.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
