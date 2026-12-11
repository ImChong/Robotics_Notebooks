---
type: entity
tags:
  - mamba
  - ssm
  - computer-vision
  - deep-learning
  - backbone
status: complete
updated: 2026-12-11
summary: "RS-Mamba 面向遥感图像的 Mamba 骨干/任务模型，处理大幅面遥感场景下的长程空间依赖与高效推理。"
related:
  - ../concepts/state-space-model-ssm.md
  - ../comparisons/rnn-cnn-transformer-mamba.md
  - ../entities/transformer-cv-curriculum.md
original:
  - ../../sources/repos/rsmamba.md
sources:
  - ../../sources/courses/transformer_cv_applications_syllabus.md
---

# RS-Mamba

## 一句话定义

RS-Mamba 面向遥感图像的 Mamba 骨干/任务模型，处理大幅面遥感场景下的长程空间依赖与高效推理。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RS | Remote Sensing | 遥感 |
| RS-Mamba | Remote Sensing Mamba | 遥感 Mamba 方法 |
| SSM | State Space Model | 核心算子 |
| SAR | Synthetic Aperture Radar | 可能的遥感模态 |
| mIoU | mean IoU | 分割常用指标 |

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
| 作业 | 医学线关注 U-Mamba/SegMamba 与 BraTS 协议 |

### 源码运行时序图

对应官方仓库 [`KyanChen/RSMamba@3fa3056`](https://github.com/KyanChen/RSMamba/tree/3fa3056)（基于 OpenMMLab MMPretrain 注册架构：`configs/rsmamba/rsmamba_aid_b.py` 等配置与选择性扫描骨干）。以下按 MMPretrain 训练/推理入口展示流程：

```mermaid
sequenceDiagram
    autonumber
    actor CLI as "MMEngine Runner (configs/rsmamba/rsmamba_aid_b.py)"
    participant Data as "AID / NWPU 遥感数据管道"
    participant Back as "RSMamba Backbone (多方向视觉 SSM 扫描块)"
    participant Head as "分类/密集预测头与评估器"

    CLI->>Data: 加载高分辨率遥感图像并做缩放增广
    loop 训练迭代与验证间隔
        Data->>Back: 将 Patch 特征按多路径序列展平并送入选择性状态空间更新
        Back-->>Head: 重排回空间特征图计算交叉熵或分割损失
    end
```

## 局限与风险

生态与预训练权重少于 ViT；自定义核影响移植。任务论文数字需在统一数据协议下解读。

## 关联页面

- [SSM](../concepts/state-space-model-ssm.md)
- [架构对比](../comparisons/rnn-cnn-transformer-mamba.md)
- [Transformer CV 课程策展](../entities/transformer-cv-curriculum.md)
- [Visual Representation Learning · 视觉表征学习](../methods/visual-representation-learning.md)：RS-Mamba 采用选择性状态空间模型替代或混合自注意力，为大幅面图像提供长程空间视觉表征学习能力。
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：其面向扫描特征的高效序列建模思路，可为机器人长序列视觉观测与密集分割任务提供骨干网络参考。

## 参考来源

- [Transformer 视觉应用课程大纲](../../sources/courses/transformer_cv_applications_syllabus.md)

## 推荐继续阅读

- [相关论文](https://arxiv.org/abs/2403.19654)
