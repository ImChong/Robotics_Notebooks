---
type: entity
project_id: embodiedbrain-3d-visual-harness
tags: [paper, agent, spatial-memory, navigation]
status: complete
updated: 2026-12-10
arxiv: "2611.39655"
project: "https://aim-uofa.github.io/EmbodiedBrain/"
summary: "让冻结的视觉语言模型在统一三维空间内主动写记忆，并通过俯视图选择可执行的导航目标。"
original: ../../sources/papers/embodiedbrain_3d_visual_harness_arxiv_2611_39655.md
sources:
  - ../../sources/papers/embodiedbrain_3d_visual_harness_arxiv_2611_39655.md
related:
  - ../methods/robot-agent-harness.md
  - ../tasks/vision-language-navigation.md
  - ../tasks/zero-shot-object-navigation.md
  - ./paper-supernav-1-5.md
  - ./paper-embodiedbrain.md
---

# EmbodiedBrain：面向具身智能体的三维视觉执行框架 | EmbodiedBrain: 3D Visual Harness for Embodied Agents

## 一句话定义

让冻结的视觉语言模型在统一三维空间内主动写记忆，并通过俯视图选择可执行的导航目标。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLM | Vision-Language Model | 多模态决策器 |
| BEV | Bird’s-Eye View | 可指点的俯视表示 |
| SPL | Success weighted by Path Length | 成功与路径效率联合指标 |

## 为什么重要

对齐第一人称图像、局部顶视图、占据图和 RGB 俯视重建；分别维护任务进度、空间位置、证据帧及跨目标场景记忆。联合动作先执行记忆更新，再由任务适配器执行导航或交互并回传状态。

## 核心机制与流程

```mermaid
flowchart LR
    A["多视角观测与目标"]
    B["查询场景和证据记忆"]
    C["先编辑记忆再选目标"]
    D["任务接口执行并反馈"]
    A --> B --> C --> D
```

## 工程实践

将俯视图像素到世界点的变换、规划前的可通行检查与控制后的实际到达记录分开；新目标清理任务短期状态但保留场景几何与长时记忆。真机下游使用 A* 和 G1 底盘速度接口。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与评测

ON-100 的 R2R-CE 子集上报告 81.0% SR、70.2 SPL（表 1），不能外推至完整测试集。G1 EDU 在单项真机演示完成先到床边、再去果蔬区、最后返回同一张床的序列，末段改变了照明。

## 与其他工作对比

[对照：SuperNav-1.5](paper-supernav-1-5.md)。SuperNav-1.5 用结构化节点和几何工具支持跨时段导航；本文将证据选择与多任务接口交给模型主动管理。与中兴的同名规划模型 arXiv:2510.20578 不是同一项目，互不合并。 另见[中兴同名论文](paper-embodiedbrain.md)。

## 结论

核心是把记忆写入和目标选择放在同一个可执行空间。优先用重复目标验证是否真的复用证据，而不只观察最终一次导航是否成功。

## 局限与风险

真机只报告单项定性场景，未提出大样本成功率。项目页代码标注 Coming Soon；下方是论文流程，而非源码实测。

## 关联页面

- [机器人智能体框架](../methods/robot-agent-harness.md)
- [视觉语言导航](../tasks/vision-language-navigation.md)
- [零样本目标导航](../tasks/zero-shot-object-navigation.md)

## 参考来源

- [原文与核对归档](../../sources/papers/embodiedbrain_3d_visual_harness_arxiv_2611_39655.md)
- [arXiv 摘要](https://arxiv.org/abs/2611.39655v1) · [PDF](https://arxiv.org/pdf/2611.39655v1) · [原文 HTML](https://arxiv.org/html/2611.39655v1) · [项目主页](https://aim-uofa.github.io/EmbodiedBrain/)

## 推荐继续阅读

- [SuperNav-1.5](paper-supernav-1-5.md)
