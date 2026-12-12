---
type: entity
tags: [paper, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-12
project_id: aff-maskprompt-open-vocabulary-affordance-segmentation-with
url: "https://ojs.aaai.org/index.php/AAAI/article/view/32200"
venue: "AAAI 2025"
summary: "先以物体掩膜提供形状先验，再用短语和视觉特征给物体细部标注可供性。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/aff_source_maskprompt_full.md
  - ../../sources/papers/affordance_awesome_maskprompt-open-vocabulary-affordance-segmentation-with.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/aff_source_maskprompt_full.md
---

# MaskPrompt: Open-Vocabulary Affordance Segmentation with Object Shape Mask Prompts / 用掩膜提示做开放词汇可供性分割

## 一句话定义

先以物体掩膜提供形状先验，再用短语和视觉特征给物体细部标注可供性。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| Affordance | Action possibility | 对象或环境在给定条件下可支持的交互 |
| RGB-D | Red–Green–Blue and Depth | 同时包含彩色和深度的观测 |
| IoU | Intersection over Union | 预测区域和标注区域交并比 |

## 为什么重要

开放词汇目标检测能定位物体但不能直接告诉机器人应握住哪一部分。

## 核心机制（方法）

开放词汇检测提供物体候选，分割模型据提示产出掩膜；掩膜提示特征增强把实例与整图信息结合。类别无关的掩膜解码器预测细部区域，再同 CLIP 文本分类嵌入进行相似度匹配，并测试细粒度描述提示。

```mermaid
flowchart LR
  N0["图像与文本"] --> N1
  N1["物体掩膜提示"] --> N2
  N2["局部特征增强"] --> N3
  N3["细部掩膜与词汇匹配"]
```

## 实验与评测

表 1 的 OVAS-25 含 28 个实体类和 25 个可供性类。ResNet-101 配置 mIoU 71.26，OV-PARTS 为 65.99；IIT-AFF 和 UMD 另列为闭词汇场景，不把三组结果混评。

## 与其他工作对比

表 3 同一实验中，逐步加入三个模块后 OVAS-25 mIoU 从 60.51 到 71.26；这个消融并不是换骨干的收益。

## 工程实践

在二维感知链分别监测候选物体漏检与部位掩膜错误；若要给操作端，先结合深度把部位和物体坐标绑定。

### 源码运行时序图

本次未核实该论文有可审计的官方训练或部署源码。

## 局限与适用边界

二维分割无几何可达性、抓稳或碰撞避让保证，物体掩膜先验的错误会继续传给分割。

## 结论

先以物体掩膜提供形状先验，再用短语和视觉特征给物体细部标注可供性。实际应用要独立检查论文的中间预测和最终动作，不能将二者当作同一验收指标。

## 关联页面

- [机器人操作任务](../tasks/manipulation.md)：补上区域感知到接触、规划和执行之间的环节。
- [视觉语言动作模型](../methods/vla.md)：区分语义或部件预测，与能在时序闭环中执行的策略。
- [可供性学习综述](paper-affordance-learning-embodied-ai-survey.md)。
- [可供性技术地图](../overview/affordance-awesome-technology-map.md)。

## 参考来源

- [论文全文](https://ojs.aaai.org/index.php/AAAI/article/download/32200/34355)；[原文与核对记录](../../sources/papers/aff_source_maskprompt_full.md)。
- [原有策展索引](../../sources/papers/affordance_awesome_maskprompt-open-vocabulary-affordance-segmentation-with.md)（只用来保留分类和历史来源）。

## 推荐继续阅读

先从原文的实验协议复核上文对照，再用[可供性技术地图](../overview/affordance-awesome-technology-map.md)对照不同监督与输出模态。
