---
type: entity
tags: [paper, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-12
project_id: aff-glance-intermediate-connectors-and-geometric-priors-for
url: "https://ieeexplore.ieee.org/abstract/document/11445074"
venue: "ICCV 2025"
summary: "冻结的语言与三维特征通过中间层相互校准，用多视角分割信息提出几何约束的三维查询。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/aff_source_glance_full.md
  - ../../sources/papers/affordance_awesome_glance-intermediate-connectors-and-geometric-priors-for.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/aff_source_glance_full.md
---

# GLANCE: Intermediate Connectors and Geometric Priors for Language-Guided Affordance Segmentation on Unseen Object Categories / 用中间连接器与几何先验做语言引导的未见类别可供性分割

## 一句话定义

冻结的语言与三维特征通过中间层相互校准，用多视角分割信息提出几何约束的三维查询。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| Affordance | Action possibility | 对象或环境在给定条件下可支持的交互 |
| RGB-D | Red–Green–Blue and Depth | 同时包含彩色和深度的观测 |
| IoU | Intersection over Union | 预测区域和标注区域交并比 |

## 为什么重要

在对象类别未见时，语言模型辨认“能做什么”和定位到具体三维区域是两类不同的错误。

## 核心机制（方法）

CMC 让冻结的点云分支和语言分支之间交换特征。GAQG 从渲染的多视角区域取得几何候选，通过视图内与跨视图一致性筛选，并把候选映射至三维；掩膜解码结合查询与输入问题给出逐点定位。

```mermaid
flowchart LR
  N0["点云与语言"] --> N1
  N1["跨模态中间层对齐"] --> N2
  N2["多视图几何查询"] --> N3
  N3["掩膜解码"]
```

## 实验与评测

LASO 表 1：Seen mIoU 23.3，GEAL 为 22.0；Unseen mIoU 18.7，GEAL 为 16.7。在 Unseen 的 SIM 上为 0.532 对 0.567，并非所有指标均领先。

## 与其他工作对比

表 3 中移除跨视图检查后 mIoU 从 23.3 降为 21.9；补充材料按问题类型展示结果，但不能据此推断任何新的动作词都可泛化。

## 工程实践

落地应固定多视图渲染协议、点云坐标和文本格式；先看几何候选找不找得到，再核对语言解码是否选对部位。

### 源码运行时序图

作者公开快照 README 未给完整复现说明；当前训练入口实际实例化 get_PointRefer，get_PointSAM 被注释，不把这些文件等同于论文完整组件或已跑通代码。

```mermaid
sequenceDiagram
  participant P0 as 训练 CLI
  participant P1 as 数据加载器
  participant P2 as PointRefer 入口
  participant P3 as 损失与评估
  P0->>P1: 读取 YAML 与参数
  P1->>P2: LangSHAPE 或 AffordQ 数据
  P2->>P3: get_PointRefer 构建模型
  P3->>P0: HM_Loss 与测试 evaluate
```

## 局限与适用边界

未见类别设置并非无条件开放世界；三维掩膜也不是自动通过碰撞检查的机器人动作。

## 结论

冻结的语言与三维特征通过中间层相互校准，用多视角分割信息提出几何约束的三维查询。实际应用要独立检查论文的中间预测和最终动作，不能将二者当作同一验收指标。

## 关联页面

- [机器人操作任务](../tasks/manipulation.md)：补上区域感知到接触、规划和执行之间的环节。
- [视觉语言动作模型](../methods/vla.md)：区分语义或部件预测，与能在时序闭环中执行的策略。
- [可供性学习综述](paper-affordance-learning-embodied-ai-survey.md)。
- [可供性技术地图](../overview/affordance-awesome-technology-map.md)。

## 参考来源

- [论文全文](https://openaccess.thecvf.com/content/ICCV2025/papers/Li_Intermediate_Connectors_and_Geometric_Priors_for_Language-Guided_Affordance_Segmentation_on_ICCV_2025_paper.pdf)；[原文与核对记录](../../sources/papers/aff_source_glance_full.md)。
- [会议补充材料](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Li_Intermediate_Connectors_and_ICCV_2025_supplemental.pdf)。
- [作者仓库或项目页](https://github.com/Monoxide-Chen/GLANCE/tree/687285898c73b71cbe09f32c62ecf7206d161e0a)。
- [原有策展索引](../../sources/papers/affordance_awesome_glance-intermediate-connectors-and-geometric-priors-for.md)（只用来保留分类和历史来源）。

## 推荐继续阅读

先从原文的实验协议复核上文对照，再用[可供性技术地图](../overview/affordance-awesome-technology-map.md)对照不同监督与输出模态。
