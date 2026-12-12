---
type: entity
tags: [paper, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-12
project_id: aff-context-based-affordance-segmentation-from-2d-images-for
url: "https://www.sciencedirect.com/science/article/abs/pii/S0921889018309990"
venue: "RAS 2019"
summary: "用对象与部件标签转换出不完整的多标签可供性监督，再用上下文网络预测场景级区域。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/aff_source_context_full.md
  - ../../sources/papers/affordance_awesome_context-based-affordance-segmentation-from-2d-images-for.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/aff_source_context_full.md
---

# Context-based Affordance Segmentation from 2D Images for Robot Actions / 从二维图像按场景上下文分割机器人可供性

## 一句话定义

用对象与部件标签转换出不完整的多标签可供性监督，再用上下文网络预测场景级区域。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| Affordance | Action possibility | 对象或环境在给定条件下可支持的交互 |
| RGB-D | Red–Green–Blue and Depth | 同时包含彩色和深度的观测 |
| IoU | Intersection over Union | 预测区域和标注区域交并比 |

## 为什么重要

同一物体表面不只支持一类动作，缺标也不等于该动作不可行。

## 核心机制（方法）

转换表把已有场景对象、部件语义映射到 12 类可重叠的可供性标签；无法可靠映射的值记为未知，选择性 BCE 不把未知当负例。全卷积编码和解码用图像上下文输出各可供性概率图，另用仿真样本补充监督。

```mermaid
flowchart LR
  N0["原始对象和部件标注"] --> N1
  N1["转换表与未知区"] --> N2
  N2["上下文网络"] --> N3
  N3["多标签区域"]
```

## 实验与评测

论文从现有图像标注构建约 22,000 个部分标注样本。表 4 把自动转换的 ADEE 与人工修正的 Expert50 分列，也把两种 IoU 二值化阈值和 mAP 分开；后续机器人演示不与这些像素分数混报。

## 与其他工作对比

表 5 比较混合训练策略；训练来源不同与前景分割监督完整度不同是两项因素，不能用一个结果给真机策略排位。

## 工程实践

数据接口应保存标签适用范围及未知值掩膜，并记录是否有人为修正测试标签。候选区域要再投影为机器人坐标和动作目标。

### 源码运行时序图

作者公开的是简化版，README 指定 PyTorch 0.4 和独立 DRN 依赖，Expert50 原图不随仓提供。未下载外部权重、未跑训练。

```mermaid
sequenceDiagram
  participant P0 as train.py
  participant P1 as common.py
  participant P2 as 数据加载器
  participant P3 as 网络
  P0->>P1: 解析模型与数据集名称
  P1->>P2: get_dataset_type 与 initialize_model
  P2->>P3: 训练批次移至 CUDA
  P3->>P0: 前向与 model.loss；验证择优保存
```

## 局限与适用边界

对象部件转换规则可能遗漏语境和交互对象状态；真人或场景未知标签并非负类。

## 结论

用对象与部件标签转换出不完整的多标签可供性监督，再用上下文网络预测场景级区域。实际应用要独立检查论文的中间预测和最终动作，不能将二者当作同一验收指标。

## 关联页面

- [机器人操作任务](../tasks/manipulation.md)：补上区域感知到接触、规划和执行之间的环节。
- [视觉语言动作模型](../methods/vla.md)：区分语义或部件预测，与能在时序闭环中执行的策略。
- [可供性学习综述](paper-affordance-learning-embodied-ai-survey.md)。
- [可供性技术地图](../overview/affordance-awesome-technology-map.md)。

## 参考来源

- [论文全文](https://eckerlab.org/pdf/affordance_segmentation_preprint.pdf)；[原文与核对记录](../../sources/papers/aff_source_context_full.md)。
- [作者仓库或项目页](https://gitlab.gwdg.de/cns-group-public/aff-seg/-/tree/44389fce0af79db36499d1efd8bfae65e8486283)。
- [原有策展索引](../../sources/papers/affordance_awesome_context-based-affordance-segmentation-from-2d-images-for.md)（只用来保留分类和历史来源）。

## 推荐继续阅读

先从原文的实验协议复核上文对照，再用[可供性技术地图](../overview/affordance-awesome-technology-map.md)对照不同监督与输出模态。
