---
type: entity
tags:
  - vit
  - tnt
  - transformer
  - image-classification
  - backbone
status: complete
updated: 2026-12-11
summary: "TNT（Transformer-in-Transformer）在 patch 内再对 pixel token 做内层 Transformer，增强局部建模，是 ViT 之后的视觉 Transformer 变体。"
related:
  - ../concepts/vision-transformer.md
  - ./cvt.md
  - ../entities/transformer-cv-curriculum.md
sources:
  - ../../sources/papers/tnt_arxiv_2103_00112.md
  - ../../sources/courses/transformer_cv_applications_syllabus.md
original: ../../sources/papers/tnt_arxiv_2103_00112.md
---

# TNT（Transformer-in-Transformer）

## 一句话定义

**TNT** 把每个图像块进一步拆成 **pixel-level token**，用内层 Transformer 建模块内结构，外层 Transformer 建模块间关系，形成「Transformer 套 Transformer」的视觉骨干。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| TNT | Transformer-in-Transformer | 内外双层视觉 Transformer |
| ViT | Vision Transformer | 对照基线：仅 patch 级 token |
| Pixel token | Inner-block tokens | 块内像素/子块序列 |
| Patch token | Outer tokens | 块级序列 |
| CLS | Class Token | 分类聚合 token |

## 为什么重要

- 课程 2.3.2 与作业 2 直接基于 TNT 做分类。
- 针对 ViT「块内结构被线性投影抹平」的问题，用内层注意力补局部归纳。

## 核心原理

1. 图像分 patch；每个 patch 展成更细的 pixel token 序列。  
2. **Inner Transformer** 更新块内表示并汇总。  
3. **Outer Transformer** 在 patch 序列上做全局交互并分类。

```mermaid
flowchart TB
  IMG["图像"] --> PATCH["分块"]
  PATCH --> INNER["Inner Transformer<br/>pixel tokens"]
  INNER --> OUTER["Outer Transformer<br/>patch tokens"]
  OUTER --> CLS["分类头"]
```

## 工程实践

| 项 | 建议 |
|----|------|
| 作业 | 固定 ImageNet/CIFAR 配置，先复现官方精度再改增强 |
| 超参 | 内外层深度与头数分开调；显存高于同规模 ViT |
| 机器人 | 作骨干需测延迟；局部增强不一定转化为闭环收益 |

### 源码运行时序图

对应官方仓库 [`huawei-noah/CV-Backbones@f90e129`](https://github.com/huawei-noah/CV-Backbones/tree/f90e129) 下的 `tnt_pytorch/` 子目录（模型定义 `tnt_pytorch/tnt.py`、`pyramid_tnt.py` 与训练入口 `tnt_pytorch/train.py`）。以下按核对源码展示双层嵌套 Transformer 块前向链：

```mermaid
sequenceDiagram
    autonumber
    actor CLI as "tnt_pytorch/train.py"
    participant Model as "tnt_pytorch/tnt.py (TNT)"
    participant Inner as "Inner Transformer (像素小块级注意力)"
    participant Outer as "Outer Transformer (视觉 Patch 级注意力)"

    CLI->>Model: 送入图像张量并切分为外层 Patch 与内层子像素块
    loop 每个 TNT Block 堆叠层
        Model->>Inner: 在单个 Patch 内部子块间做局部自注意力更新细节特征
        Inner-->>Outer: 投影融合进外层 Patch 嵌入向量
        Outer-->>Model: 在全局 Patch 序列间做自注意力交互
    end
    Model-->>CLI: 经分类头输出预测 logits 并反传优化
```

## 局限与风险

计算与实现复杂度高于 ViT/CvT；社区生态小于 ViT/DINOv2。选型时与 [CvT](./cvt.md)、纯 ViT 做精度–延迟对照。

## 关联页面

- [Vision Transformer](../concepts/vision-transformer.md)
- [CvT](./cvt.md)
- [Transformer CV 课程策展](../entities/transformer-cv-curriculum.md)
- [Visual Representation Learning · 视觉表征学习](../methods/visual-representation-learning.md)：通过内外双层 Transformer 分别建模像素块内局部结构与全局 patch 关系，丰富视觉特征表征能力。
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：作为保留细粒度局部特征的视觉骨干候选，可支撑机器人视觉感知中的分类与密集识别任务。

## 参考来源

- [tnt_arxiv_2103_00112](../../sources/papers/tnt_arxiv_2103_00112.md)
- [Transformer 视觉应用课程大纲](../../sources/courses/transformer_cv_applications_syllabus.md)

## 推荐继续阅读

- [TNT (NeurIPS 2021) arXiv:2103.00112](https://arxiv.org/abs/2103.00112)
