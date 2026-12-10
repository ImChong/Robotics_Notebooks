---
type: entity
tags:
  - mamba
  - ssm
  - computer-vision
  - deep-learning
  - backbone
status: complete
updated: 2026-12-10
summary: "ChangeMamba 将 Mamba 用于遥感/视频变化检测，建模双时相长程依赖以突出变化区域。"
related:
  - ../concepts/state-space-model-ssm.md
  - ../comparisons/rnn-cnn-transformer-mamba.md
  - ../entities/transformer-cv-curriculum.md
sources:
  - ../../sources/papers/changemamba_arxiv_2404_03425.md
  - ../../sources/courses/transformer_cv_applications_syllabus.md
original: ../../sources/papers/changemamba_arxiv_2404_03425.md
---

# ChangeMamba

## 一句话定义

ChangeMamba 将 Mamba 用于遥感/视频变化检测，建模双时相长程依赖以突出变化区域。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CD | Change Detection | 变化检测任务 |
| ChangeMamba | ChangeMamba | 变化检测 Mamba |
| Bi-temporal | Bi-temporal inputs | 双时相输入 |
| SSM | State Space Model | 时序/空间状态建模 |
| F1 | F1 Score | 变化检测常用指标 |

## 为什么重要

- 课程第 7 章 Mamba 视觉谱系节点；对照 Transformer 骨干的效率–精度权衡。
- 为机器人侧长序列感知（视频、扫描图、触觉历史）提供可选结构。

## 核心原理

以 SSM/Mamba 块替代或混合自注意力：将 2D/视频特征展成扫描序列，经选择性状态更新后再映射回空间特征，接分类或密集预测头。

```mermaid
flowchart LR
  X["视觉特征"] --> SCAN["扫描顺序"] --> SSM["Mamba/SSM 块"] --> Y["任务头"]
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

| 项 | 建议 |
|----|------|
| 复现 | 跟随官方仓库与扫描核版本 |
| 对照 | 同 FLOPs 对比 DeiT/Swín/SegFormer |
| 作业 | 医学线关注 U-Mamba/SegMamba 与 BraTS 协议 |

## 局限与风险

生态与预训练权重少于 ViT；自定义核影响移植。任务论文数字需在统一数据协议下解读。

## 关联页面

- [SSM](../concepts/state-space-model-ssm.md)
- [架构对比](../comparisons/rnn-cnn-transformer-mamba.md)
- [Transformer CV 课程策展](../entities/transformer-cv-curriculum.md)
- [Visual Representation Learning · 视觉表征学习](../methods/visual-representation-learning.md)：对照基于 SSM/Mamba 块提取双时相长程视觉特征的表征学习方法。
- [FCN 全卷积网络](../methods/fcn-semantic-segmentation.md)：比较像素级密集预测头与经典全卷积语义分割架构在空间特征恢复上的联系。

## 参考来源

- [changemamba_arxiv_2404_03425](../../sources/papers/changemamba_arxiv_2404_03425.md)
- [Transformer 视觉应用课程大纲](../../sources/courses/transformer_cv_applications_syllabus.md)

## 推荐继续阅读

- [相关论文](https://arxiv.org/abs/2404.03493)
