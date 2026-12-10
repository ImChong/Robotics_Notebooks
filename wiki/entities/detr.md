---
type: entity
tags:
  - object-detection
  - detr
  - transformer
  - set-prediction
  - computer-vision
status: complete
updated: 2026-12-10
summary: "DETR 将检测建模为集合预测：CNN 骨干 + Transformer 编解码器 + 可学习 object queries，以匈牙利匹配训练，推理无需 NMS。"
related:
  - ../methods/object-detection.md
  - ./deformable-detr.md
  - ./rf-detr.md
  - ../entities/transformer-cv-curriculum.md
  - ../queries/robot-perception-stack-selection-loop.md
sources:
  - ../../sources/papers/detr_arxiv_2005_12872.md
  - ../../sources/courses/transformer_cv_applications_syllabus.md
original: ../../sources/papers/detr_arxiv_2005_12872.md
---

# DETR（DEtection TRansformer）

## 一句话定义

**DETR** 用 Transformer 编解码器把目标检测变成固定数量的 **集合预测**：object queries 经交叉注意力读图像特征，匈牙利算法对齐预测与真值，**推理端去掉 NMS**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DETR | DEtection TRansformer | 集合预测检测框架 |
| Query | Object Query | 可学习检测槽位 |
| Hungarian | Hungarian Matching | 二分图最优匹配损失 |
| NMS | Non-Maximum Suppression | 传统后处理，DETR 通常不需要 |
| AP | Average Precision | COCO 精度 |

## 为什么重要

- 课程 3.3.1 与作业 3（VisDrone 训练）的核心模型。
- 开启检测 Transformer 路线，衍生 Deformable DETR、RT-DETR、[RF-DETR](./rf-detr.md) 等。

## 核心原理

CNN 抽特征 → Transformer encoder 建模全局 → decoder 以 N 个 query 做交叉注意力 → 并行输出类+框。训练用匹配损失（分类 + 框 L1/GIoU）。

```mermaid
flowchart LR
  IMG --> CNN --> ENC["Transformer Encoder"]
  Q["Object Queries"] --> DEC["Transformer Decoder"]
  ENC --> DEC --> OUT["N 个框+类"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant M as main.py
    participant D as datasets/ (COCO Loader)
    participant N as models/ (detr.py + matcher.py)
    participant E as engine.py (train_one_epoch / evaluate)
    M->>D: 构建图像增广管线并加载批量标注框
    D->>N: 图像过 CNN + Transformer 编解码器并由 Hungarian matcher 匹配 N 个 object queries
    N->>E: 反向传播集合预测分类与 GIoU 损失并直接无 NMS 输出最终框
```
上述时序依据 `facebookresearch/detr` 官方仓库 `main.py`、`engine.py`、`models/` 与 `datasets/`。

## 工程实践

| 项 | 建议 |
|----|------|
| 收敛 | 原版收敛慢，需长 schedule；优先试 Deformable DETR |
| 数据 | COCO 预训练再迁 VisDrone；注意小目标 |
| 实现 | 官方 Facebook DETR / MMDetection |
| 部署 | query 数影响延迟；对比 YOLO 测 FPS |

## 局限与风险

小目标与训练时长曾是痛点；勿在未改 schedule 时断言「Transformer 检测不行」。实时场景看 RT-DETR/RF-DETR。

## 关联页面

- [Deformable DETR](./deformable-detr.md)
- [RF-DETR](./rf-detr.md)
- [Object Detection](../methods/object-detection.md)
- [Transformer CV 课程策展](../entities/transformer-cv-curriculum.md)
- [机器人视觉感知栈选型闭环知识链](../queries/robot-perception-stack-selection-loop.md) — 免 NMS 集合预测是②层「单阶段 vs 两阶段 vs DETR」的第三条路线
- [R-CNN 族（R-CNN / Fast R-CNN / Faster R-CNN）](../methods/rcnn-family.md) — 对照两阶段候选区域与 DETR 集合预测，区分匈牙利训练匹配和推理 NMS。

## 参考来源

- [detr_arxiv_2005_12872](../../sources/papers/detr_arxiv_2005_12872.md)
- [Transformer 视觉应用课程大纲](../../sources/courses/transformer_cv_applications_syllabus.md)

## 推荐继续阅读

- [DETR (ECCV 2020) arXiv:2005.12872](https://arxiv.org/abs/2005.12872)
