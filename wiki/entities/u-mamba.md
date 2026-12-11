---
type: entity
tags:
  - mamba
  - ssm
  - computer-vision
  - deep-learning
  - backbone
status: complete
updated: 2026-11-25
summary: "U-Mamba 在 U-Net 式编解码中嵌入 Mamba 块，增强医学图像分割的长程上下文，对应课程作业相关的医学分割线。"
related:
  - ../concepts/state-space-model-ssm.md
  - ../comparisons/rnn-cnn-transformer-mamba.md
  - ../entities/transformer-cv-curriculum.md
original:
  - ../../sources/papers/u_mamba_arxiv_2401_04722.md
sources:
  - ../../sources/courses/transformer_cv_applications_syllabus.md
---

# U-Mamba

## 一句话定义

U-Mamba 在 U-Net 式编解码中嵌入 Mamba 块，增强医学图像分割的长程上下文，对应课程作业相关的医学分割线。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| U-Mamba | U-Mamba | U-Net+Mamba 医学分割 |
| SSM | State Space Model | 长程建模 |
| U-Net | U-Net | 编解码骨架 |
| BraTS | BraTS Challenge | 脑肿瘤分割数据 |
| Dice | Dice Score | 医学分割指标 |

## 为什么重要

- 课程第 7 章 Mamba 视觉谱系节点；对照 Transformer 骨干的效率–精度权衡。
- 为机器人侧长序列感知（视频、扫描图、触觉历史）提供可选结构。

## 核心原理

以 SSM/Mamba 块替代或混合自注意力：将 2D/视频特征展成扫描序列，经选择性状态更新后再映射回空间特征，接分类或密集预测头。

```mermaid
flowchart LR
  X["视觉特征"] --> SCAN["扫描顺序"] --> SSM["Mamba/SSM 块"] --> Y["任务头"]
```

## 工程实践

| 项 | 建议 |
|----|------|
| 复现 | 跟随官方仓库与扫描核版本 |
| 对照 | 同 FLOPs 对比 DeiT/Swín/SegFormer |
| 作业 | 医学线关注 U-Mamba / [SegMamba](./paper-segmamba.md) 与 BraTS 协议 |

### 源码运行时序图

**不适用**：本页为课程大纲医学分割模型整理；arXiv:2401.04722 所列第三方汇总页不包含可运行官方源码。

## 局限与风险

生态与预训练权重少于 ViT；自定义核影响移植。任务论文数字需在统一数据协议下解读。

## 关联页面

- [SSM](../concepts/state-space-model-ssm.md)
- [架构对比](../comparisons/rnn-cnn-transformer-mamba.md)
- [Transformer CV 课程策展](../entities/transformer-cv-curriculum.md)
- [U-Net](../methods/unet.md)：在 U-Net 对称编码器–解码器与跳跃连接结构中嵌入 Mamba 块，以增强长程空间上下文建模能力。
- [Visual Representation Learning · 视觉表征学习](../methods/visual-representation-learning.md)：结合局部卷积表征与状态空间序列建模，用于医学图像分割及长序列密集视觉特征提取。

## 参考来源

- [Transformer 视觉应用课程大纲](../../sources/courses/transformer_cv_applications_syllabus.md)

## 推荐继续阅读

- [相关论文](https://arxiv.org/abs/2401.04722)
