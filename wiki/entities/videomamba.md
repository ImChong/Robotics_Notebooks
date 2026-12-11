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
summary: "VideoMamba 用状态空间模型做高效视频理解，在长视频上相对 Transformer 降低注意力平方复杂度。"
related:
  - ../concepts/state-space-model-ssm.md
  - ../comparisons/rnn-cnn-transformer-mamba.md
  - ../entities/transformer-cv-curriculum.md
original:
  - ../../sources/papers/videomamba_arxiv_2403_06977.md
sources:
  - ../../sources/courses/transformer_cv_applications_syllabus.md
---

# VideoMamba

## 一句话定义

VideoMamba 用状态空间模型做高效视频理解，在长视频上相对 Transformer 降低注意力平方复杂度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VideoMamba | VideoMamba | 视频理解 Mamba |
| SSM | State Space Model | 时序建模 |
| CLIP | CLIP 特征 | 常用视觉前端 |
| K400 | Kinetics-400 | 动作识别基准 |
| FLOPs | Floating Point Ops | 算力指标 |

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

对应官方仓库 [`OpenGVLab/VideoMamba@37355c2`](https://github.com/OpenGVLab/VideoMamba/tree/37355c2)（涵盖图像/分类入口 `videomamba/image_sm/main.py` -> `models/videomamba.py`，视频预训练配置 `videomamba/video_mm/configs/pretrain.py` 及底层 `mamba` / `causal-conv1d` CUDA 算子）。以下按核对入口展示时空 Mamba 运行流：

```mermaid
sequenceDiagram
    autonumber
    actor CLI as "videomamba/image_sm/main.py / video_mm"
    participant Net as "models/videomamba.py (Bi-Mamba 视觉编码器)"
    participant Scan as "mamba/csrc/selective_scan & causal-conv1d"
    participant Eng as "engine.py (train_one_epoch / evaluate)"

    CLI->>Net: create_model 创建时空 VideoMamba 模型并构建 Mixup/数据集
    loop 训练/评估 epoch
        Eng->>Net: 输入时空管状特征块并沿时间与空间维展开序列
        Net->>Scan: 调用选择性扫描 CUDA 核执行双向线性复杂度序列建模
        Scan-->>Eng: 输出视频分类或跨模态对齐表征计算损失与精度
    end
```

## 局限与风险

生态与预训练权重少于 ViT；自定义核影响移植。任务论文数字需在统一数据协议下解读。

## 关联页面

- [SSM](../concepts/state-space-model-ssm.md)
- [架构对比](../comparisons/rnn-cnn-transformer-mamba.md)
- [Transformer CV 课程策展](../entities/transformer-cv-curriculum.md)
- [Visual Representation Learning · 视觉表征学习](../methods/visual-representation-learning.md)：以选择性状态空间模型替代自注意力进行时空序列扫描，实现线性复杂度的长视频视觉特征表征学习。
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：为机器人视频流、扫描观测等长序列视觉感知提供低算力开销的时序骨干候选。

## 参考来源

- [Transformer 视觉应用课程大纲](../../sources/courses/transformer_cv_applications_syllabus.md)

## 推荐继续阅读

- [相关论文](https://arxiv.org/abs/2403.06977)
