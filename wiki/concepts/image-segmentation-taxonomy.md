---
type: concept
tags:
  - segmentation
  - semantic-segmentation
  - instance-segmentation
  - panoptic-segmentation
  - computer-vision
status: complete
updated: 2026-12-12
summary: "图像分割三类任务：语义（像素类别）、实例（区分同类别个体）、全景（stuff+things 统一）；决定标注协议、指标与模型头设计。"
related:
  - ../methods/fcn-semantic-segmentation.md
  - ../methods/mask-rcnn.md
  - ../entities/paper-segment-anything.md
  - ../entities/human-body-and-accessories-dataset.md
  - ../entities/transformer-cv-curriculum.md
  - ../queries/robot-perception-stack-selection-loop.md
sources:
  - ../../sources/papers/kirillov-panoptic-segmentation-cvpr-2019.md
  - ../../sources/datasets/human-body-and-accessories.md
  - ../../sources/courses/transformer_cv_applications_syllabus.md
original: ../../sources/papers/kirillov-panoptic-segmentation-cvpr-2019.md
---

# 图像分割任务分类（语义 / 实例 / 全景）

## 一句话定义

**语义分割**给每个像素一个类别；**实例分割**还要区分同类别不同物体；**全景分割**统一可数 things 与不可数 stuff，输出整图一致的像素–段表示。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SemSeg | Semantic Segmentation | 像素级类别，不区分个体 |
| InstSeg | Instance Segmentation | 实例掩码+类别 |
| Panoptic | Panoptic Segmentation | things+stuff 统一 |
| mIoU | mean Intersection over Union | 语义分割主指标 |
| PQ | Panoptic Quality | 全景分割主指标 |

## 为什么重要

- 课程 4.1.1：先分清任务再选 FCN/Mask R-CNN/SETR/SAM。
- 机器人语义地图、抓取掩码、可行驶区域对应不同任务级别。

## 核心原理

| 任务 | 输出 | 典型指标 | 代表方法 |
|------|------|----------|----------|
| 语义 | 类图 | mIoU | FCN、SegFormer |
| 实例 | 每实例 mask | mask AP | Mask R-CNN |
| 全景 | 段 id+类 | PQ | PanopticFPN、SEEM |

```mermaid
flowchart TB
  IMG["图像"] --> S["语义：每像素类"]
  IMG --> I["实例：每物体掩码"]
  IMG --> P["全景：stuff+things"]
```

全景结果不是独立语义图和实例列表的简单并列。原文 §3 要求每个非 void 像素只属于一个段；同类 things 用实例 ID 区分，stuff 的实例 ID 无关。普通图像实例分割可以保留互相重叠的候选掩码，也不要求覆盖整图。

原文 §4 的 PQ 按类别计算，再跨类别平均；只匹配同类、IoU **严格大于** 0.5 的预测与真值段。归一项计入未匹配的预测与真值段，因此同样高的已匹配段 IoU，并不抵消漏掉的小物体。逐类有 PQ = SQ × RQ：SQ 是已匹配段的平均 IoU，RQ 为段识别的 F1 形式；不要直接拿全局平均 SQ 和平均 RQ 相乘。

## 工程实践

| 项 | 建议 |
|----|------|
| 标注 | 勿把实例数据当纯语义训完就部署抓取 |
| 机器人 | 可行驶/地形→语义；拣选→实例；场景理解→全景/开放词 |
| 基础模型 | [SAM](../entities/paper-segment-anything.md) 偏交互/类别无关；需另接语义 |
| 人体解析数据 | [Human Body And Accessories](../entities/human-body-and-accessories-dataset.md) 将人体区域、服饰与配件细分为 19 类；标签掩码仍不等于关键点或实例跟踪 |

## 局限与风险

2019 年原文定义的是可见区域、预设类别的单图输出；逐帧实例 ID 不自动成为时序跟踪 ID。抓取前仍需深度、标定和闭环验证，PQ 不证明抓取成功。

## 关联页面

- [PartLLM](../entities/paper-partllm.md) — 三维形状的提示式部件分解。
- [FCN](../methods/fcn-semantic-segmentation.md)
- [Mask R-CNN](../methods/mask-rcnn.md)
- [Human Body And Accessories](../entities/human-body-and-accessories-dataset.md) — 细粒度人体部件与服饰分割数据集
- [SEEM](../entities/seem.md)
- [Transformer CV 课程策展](../entities/transformer-cv-curriculum.md)
- [机器人视觉感知栈选型闭环知识链](../queries/robot-perception-stack-selection-loop.md) — 语义/实例/全景之分决定②层选什么头、③层能提升到什么粒度

## 参考来源

- [CVPR 全文与核对记录](../../sources/papers/kirillov-panoptic-segmentation-cvpr-2019.md)

- [Transformer 视觉应用课程大纲](../../sources/courses/transformer_cv_applications_syllabus.md)
- [Human Body And Accessories 数据集归档](../../sources/datasets/human-body-and-accessories.md)

## 推荐继续阅读

- [Kirillov et al. Panoptic Segmentation (CVPR 2019)](https://arxiv.org/abs/1801.00868)
