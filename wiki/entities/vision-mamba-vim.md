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
summary: "Vim 将双向 Mamba 扫描引入视觉骨干，以近线性复杂度做图像分类与密集预测，探索无注意力的通用视觉主干。"
related:
  - ../concepts/state-space-model-ssm.md
  - ../comparisons/rnn-cnn-transformer-mamba.md
  - ../entities/transformer-cv-curriculum.md
original:
  - ../../sources/papers/vision_mamba_vim_arxiv_2401_09417.md
sources:
  - ../../sources/courses/transformer_cv_applications_syllabus.md
---

# Vision Mamba（Vim）

## 一句话定义

Vim 将双向 Mamba 扫描引入视觉骨干，以近线性复杂度做图像分类与密集预测，探索无注意力的通用视觉主干。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Vim | Vision Mamba | 视觉 Mamba 骨干 |
| SSM | State Space Model | 核心序列算子 |
| BiMamba | Bidirectional Mamba | 双向扫描 |
| ViT | Vision Transformer | 对照注意力骨干 |
| FPS | Frames Per Second | 部署关注点 |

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

对应官方仓库 [`hustvl/Vim@dd0358a`](https://github.com/hustvl/Vim/tree/dd0358a)（分类入口 `vim/main.py`、模型实现 `vim/models_mamba.py` 及检测配置 `det/configs/common/models/mask_rcnn_vimdet.py`）。以下按 `vim/main.py` 展示双向视觉状态空间模型训练链：

```mermaid
sequenceDiagram
    autonumber
    actor CLI as "vim/main.py"
    participant Data as "datasets.py (build_dataset)"
    participant Model as "vim/models_mamba.py (VisionMamba)"
    participant Eng as "engine.py (train_one_epoch / evaluate)"

    CLI->>Data: 加载 ImageNet 数据增强管线与类别数配置
    CLI->>Model: 通过 timm register_model 实例化双向 SSM 骨干 (含位置编码)
    loop 训练 epoch
        Eng->>Model: 对 Patch Token 序列做前向与反向双通道扫描融合
        Model-->>Eng: 取中间/末尾类别 Token 输出 logits 并按 NativeScaler 更新权重
    end
```

## 局限与风险

生态与预训练权重少于 ViT；自定义核影响移植。任务论文数字需在统一数据协议下解读。

## 关联页面

- [SSM](../concepts/state-space-model-ssm.md)
- [架构对比](../comparisons/rnn-cnn-transformer-mamba.md)
- [Transformer CV 课程策展](../entities/transformer-cv-curriculum.md)
- [Visual Representation Learning · 视觉表征学习](../methods/visual-representation-learning.md)：采用双向 Mamba 扫描替代传统自注意力，从图像与长视觉序列中提取近线性复杂度的视觉表征。
- [目标检测（Object Detection）](../methods/object-detection.md)：可作为图像分类与密集预测的通用视觉主干网络，支持目标检测等下游感知任务的特征提取。

## 参考来源

- [Transformer 视觉应用课程大纲](../../sources/courses/transformer_cv_applications_syllabus.md)

## 推荐继续阅读

- [相关论文](https://arxiv.org/abs/2401.09417)
