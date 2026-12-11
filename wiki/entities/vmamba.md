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
summary: "VMamba 提出 2D 选择性扫描（SS2D）等视觉化状态空间模块，构建分层 Visual State Space 骨干，在分类/检测/分割上挑战 ViT。"
related:
  - ../concepts/state-space-model-ssm.md
  - ../comparisons/rnn-cnn-transformer-mamba.md
  - ../entities/transformer-cv-curriculum.md
original:
  - ../../sources/papers/vmamba_arxiv_2401_10166.md
sources:
  - ../../sources/courses/transformer_cv_applications_syllabus.md
---

# VMamba

## 一句话定义

VMamba 提出 2D 选择性扫描（SS2D）等视觉化状态空间模块，构建分层 Visual State Space 骨干，在分类/检测/分割上挑战 ViT。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VMamba | Visual Mamba | 视觉状态空间骨干 |
| SS2D | 2D Selective Scan | 二维选择性扫描 |
| VSS | Visual State Space block | 基本块 |
| FPN | Feature Pyramid | 下游检测分割颈 |
| mIoU | mean IoU | 分割指标 |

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

对应官方仓库 [`MzeroMiko/VMamba@2ed52ea`](https://github.com/MzeroMiko/VMamba/tree/2ed52ea)（主入口 `classification/main.py`、核心骨干 `classification/models/vmamba.py` 及 SS2D 选择性扫描实现）。以下按分类/主干运行链路展示四向交叉扫描流水线：

```mermaid
sequenceDiagram
    autonumber
    actor CLI as "classification/main.py"
    participant Model as "classification/models/vmamba.py (VSSM)"
    participant SS2D as "Cross-Scan / Selective Scan (四向 2D 扫描)"
    participant Loss as "LabelSmoothingCrossEntropy / Optimizer"

    CLI->>Model: 根据 YAML 配置加载层级金字塔 VMamba 模型与分布式设置
    loop 训练与验证步
        Model->>SS2D: 将 2D 特征图沿四个对角/行列方向展开为 1D 序列并执行 SSM 递推
        SS2D-->>Model: Cross-Merge 还原 2D 空间表征进入下一阶段下采样
        Model-->>Loss: 经全局池化与分类头输出预测并反传梯度
    end
```

## 局限与风险

生态与预训练权重少于 ViT；自定义核影响移植。任务论文数字需在统一数据协议下解读。

## 关联页面

- [SSM](../concepts/state-space-model-ssm.md)
- [架构对比](../comparisons/rnn-cnn-transformer-mamba.md)
- [Transformer CV 课程策展](../entities/transformer-cv-curriculum.md)
- [Visual Representation Learning · 视觉表征学习](../methods/visual-representation-learning.md)：通过二维选择性扫描（SS2D）构建分层视觉状态空间主干，为图像与长序列感知学习多尺度视觉特征。
- [目标检测（Object Detection）](../methods/object-detection.md)：结合 FPN 等检测分割颈部结构，可作为通用视觉骨干服务目标检测与语义分割等密集预测任务。

## 参考来源

- [Transformer 视觉应用课程大纲](../../sources/courses/transformer_cv_applications_syllabus.md)

## 推荐继续阅读

- [相关论文](https://arxiv.org/abs/2401.10166)
