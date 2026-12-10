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
summary: "MambaIR 把 Mamba/SSM 用于图像恢复（去噪、超分等），利用长程建模改善伪影与全局一致性。"
related:
  - ../concepts/state-space-model-ssm.md
  - ../comparisons/rnn-cnn-transformer-mamba.md
  - ../entities/transformer-cv-curriculum.md
sources:
  - ../../sources/papers/mambair_arxiv_2402_15648.md
  - ../../sources/courses/transformer_cv_applications_syllabus.md
original: ../../sources/papers/mambair_arxiv_2402_15648.md
---

# MambaIR

## 一句话定义

MambaIR 把 Mamba/SSM 用于图像恢复（去噪、超分等），利用长程建模改善伪影与全局一致性。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MambaIR | Mamba for Image Restoration | 恢复任务 Mamba |
| IR | Image Restoration | 图像恢复总称 |
| SSM | State Space Model | 序列建模核 |
| PSNR | Peak Signal-to-Noise Ratio | 恢复指标 |
| SSIM | Structural Similarity | 结构相似指标 |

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

```mermaid
sequenceDiagram
    autonumber
    participant O as options/ (YAML 任务配置)
    participant R as basicsr/ (Train & Test Pipeline)
    participant M as MambaIR / MambaIRv2 扫描 SSM 块
    O->>R: 加载图像超分/去噪/JPEG 去伪影配置与数据集切片
    R->>M: 将二维图像特征多方向展开为序列经选择性状态空间模型聚合长程依赖
    M-->>R: 复原高清纹理并输出 PSNR / SSIM 定量与可视化结果
```
上述时序依据 `csguoh/MambaIR` 官方仓库 `options/`、`basicsr/` 与 `realDenoising/` 目录结构。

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
- [Visual Representation Learning · 视觉表征学习](../methods/visual-representation-learning.md)：对应以 Mamba/SSM 块构建视觉特征空间长程扫描建模的图像表征与恢复骨干路线。
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：对应为机器人视觉观测去噪、超分及长序列传感预处理提供低复杂度特征增强的感知支撑。

## 参考来源

- [mambair_arxiv_2402_15648](../../sources/papers/mambair_arxiv_2402_15648.md)
- [Transformer 视觉应用课程大纲](../../sources/courses/transformer_cv_applications_syllabus.md)

## 推荐继续阅读

- [相关论文](https://arxiv.org/abs/2402.15648)
