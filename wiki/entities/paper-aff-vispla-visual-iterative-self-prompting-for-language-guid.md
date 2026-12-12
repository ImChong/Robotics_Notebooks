---
type: entity
tags: [paper, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-12
project_id: aff-vispla-visual-iterative-self-prompting-for-language-guid
url: "https://neurips.cc/virtual/2025/poster/119081"
venue: "NeurIPS 2025"
summary: "把本轮三维可供性掩膜的几何反馈变成下一轮视觉提示，逐步修正语言指定的区域。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/aff_source_vispla_full.md
  - ../../sources/papers/affordance_awesome_vispla-visual-iterative-self-prompting-for-language-guid.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/aff_source_vispla_full.md
---

# ViSPLA: Visual Iterative Self-Prompting for Language-Guided 3D Affordance Learning / 视觉迭代自提示的语言引导三维可供性学习

## 一句话定义

把本轮三维可供性掩膜的几何反馈变成下一轮视觉提示，逐步修正语言指定的区域。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| Affordance | Action possibility | 对象或环境在给定条件下可支持的交互 |
| RGB-D | Red–Green–Blue and Depth | 同时包含彩色和深度的观测 |
| IoU | Intersection over Union | 预测区域和标注区域交并比 |

## 为什么重要

粗分割给出的遮挡边界与多部位歧义可通过反馈再处理，避免把第一轮掩膜当作最终候选。

## 核心机制（方法）

先用语言条件和点云得到初始掩膜；IDGSP 从当前掩膜提取几何线索并生成新的视觉提示，多阶段解码器据此融合点特征更新掩膜。INAFS 使用隐式三维场监督，SCSP 约束不同阶段的多尺度频域一致性并限制不必要的空间抖动。

```mermaid
flowchart LR
  N0["点云与语言"] --> N1
  N1["初始掩膜"] --> N2
  N2["几何自提示"] --> N3
  N3["多阶段解码"] --> N4
  N4["精化掩膜"]
```

## 实验与评测

表 1 的 LASO Unseen 平均 IoU 为 17.1、AUC 81.5，GEAL 对应 16.7、80.9。PIAD 和 LASO 是独立分割基准；另将 LASO 到 PIAD 跨数据集迁移与域内评估分列。

## 与其他工作对比

与一次输出的掩膜相比，作者测试多阶段迭代；表 3 消融不能推论任意迭代次数都带来更高分。

## 工程实践

在线预算应分别评估各轮耗时和掩膜在目标点处的稳定性，而不是只对最后的均值做选择。

### 源码运行时序图

论文开源清单未提供可复现代码入口，展示页不是源码发布。

## 局限与适用边界

不是抓取姿态或控制器；论文开源清单未提供可复现代码入口，未运行模型。

## 结论

把本轮三维可供性掩膜的几何反馈变成下一轮视觉提示，逐步修正语言指定的区域。实际应用要独立检查论文的中间预测和最终动作，不能将二者当作同一验收指标。

## 关联页面

- [机器人操作任务](../tasks/manipulation.md)：补上区域感知到接触、规划和执行之间的环节。
- [视觉语言动作模型](../methods/vla.md)：区分语义或部件预测，与能在时序闭环中执行的策略。
- [可供性学习综述](paper-affordance-learning-embodied-ai-survey.md)。
- [可供性技术地图](../overview/affordance-awesome-technology-map.md)。

## 参考来源

- [论文全文](https://papers.nips.cc/paper_files/paper/2025/file/5eee634cb9729b8bcc2ec9f2a46a74ae-Paper-Conference.pdf)；[原文与核对记录](../../sources/papers/aff_source_vispla_full.md)。
- [作者仓库或项目页](https://hritam-98.github.io/VisPLA/)。
- [原有策展索引](../../sources/papers/affordance_awesome_vispla-visual-iterative-self-prompting-for-language-guid.md)（只用来保留分类和历史来源）。

## 推荐继续阅读

先从原文的实验协议复核上文对照，再用[可供性技术地图](../overview/affordance-awesome-technology-map.md)对照不同监督与输出模态。
