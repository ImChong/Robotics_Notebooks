---
type: entity
tags: [paper, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-12
project_id: aff-object-based-affordances-detection-with-convolutional-ne
url: "https://ieeexplore.ieee.org/document/8206484/"
venue: "IROS 2017"
summary: "先在物体框内预测逐像素可供性，用稠密 CRF 修边，并把区域椭圆映射为机器人抓取坐标系。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/aff_source_densecrf_full.md
  - ../../sources/papers/affordance_awesome_object-based-affordances-detection-with-convolutional-ne.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/aff_source_densecrf_full.md
---

# Object-Based Affordances Detection with Convolutional Neural Networks and Dense Conditional Random Fields / 目标检测、卷积和稠密 CRF 联合的物体可供性识别

## 一句话定义

先在物体框内预测逐像素可供性，用稠密 CRF 修边，并把区域椭圆映射为机器人抓取坐标系。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| Affordance | Action possibility | 对象或环境在给定条件下可支持的交互 |
| RGB-D | Red–Green–Blue and Depth | 同时包含彩色和深度的观测 |
| IoU | Intersection over Union | 预测区域和标注区域交并比 |

## 为什么重要

有杂物时用检测框限制关注区域，再做区域形状与三维姿态转换，比分割像素直接送控制端更可诊断。

## 核心机制（方法）

检测器从 RGB 找候选框，深度 CNN 在框内预测部位类别；稠密 CRF 利用局部对比修正边界。由掩膜中心和二维点的协方差主方向拟合椭圆，再结合深度和坐标关系估计六自由度抓取系。

```mermaid
flowchart LR
  N0["彩色图检测与深度区域"] --> N1
  N1["框内 CNN"] --> N2
  N2["稠密 CRF 与掩膜"] --> N3
  N3["椭圆主轴"] --> N4
  N4["抓取位姿"]
```

## 实验与评测

表 III 的加权 F 值：框内 CNN 为 68.57，加稠密 CRF 后为 69.62。另在 WALK-MAN 上，表 IV 六类物体平均成功率 90.0% 对矩形基线 76.7%；抬起并保持 10 秒计为成功。

## 与其他工作对比

抓取表中的两种方法共用 BB-CNN 产生的可供性输入；不能把抓取提升全部归因于分割阶段加 CRF。

## 工程实践

用同一实例掩膜分别回放矩形和椭圆策略来定位收益；需另校验 RGB-D 外参、读取高度、夹爪可达性和碰撞。

### 源码运行时序图

论文指向作者项目页，但本次未确认可审计训练代码或真机控制实现。

## 局限与适用边界

把候选区域都当作可抓是机器人实验假设，不能推出模型验证了倒水、切割或长程任务。

## 结论

先在物体框内预测逐像素可供性，用稠密 CRF 修边，并把区域椭圆映射为机器人抓取坐标系。实际应用要独立检查论文的中间预测和最终动作，不能将二者当作同一验收指标。

## 关联页面

- [机器人操作任务](../tasks/manipulation.md)：补上区域感知到接触、规划和执行之间的环节。
- [视觉语言动作模型](../methods/vla.md)：区分语义或部件预测，与能在时序闭环中执行的策略。
- [可供性学习综述](paper-affordance-learning-embodied-ai-survey.md)。
- [可供性技术地图](../overview/affordance-awesome-technology-map.md)。

## 参考来源

- [论文全文](https://www.csc.liv.ac.uk/~anguyen/assets/pdfs/2017_IROS_CRFSeg.pdf)；[原文与核对记录](../../sources/papers/aff_source_densecrf_full.md)。
- [作者仓库或项目页](https://sites.google.com/site/ocnncrf/home)。
- [原有策展索引](../../sources/papers/affordance_awesome_object-based-affordances-detection-with-convolutional-ne.md)（只用来保留分类和历史来源）。

## 推荐继续阅读

先从原文的实验协议复核上文对照，再用[可供性技术地图](../overview/affordance-awesome-technology-map.md)对照不同监督与输出模态。
