---
type: entity
status: complete
project_id: paper-force-aware-keypoint-policies
arxiv: "2612.30865"
venue: arXiv
updated: 2026-12-22
tags: [paper, robotics, manipulation, sony]
summary: "融合少量工具几何关键点与指尖触觉史，预测后续特征和力，以生成工具抓放动作块。"
sources:
  - ../../sources/papers/force-aware-keypoint-policies_arxiv_2612_30865.md
original:
  - ../../sources/papers/force-aware-keypoint-policies_arxiv_2612_30865.md
related:
  - ../methods/tactile-impedance-control.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - paper-gfc.md
---

# FAKP：用关键点与触觉预测夹具传力｜Force-Aware Keypoint Policies: Visuo-Tactile Generalization for Tool-Use

## 一句话定义

融合少量工具几何关键点与指尖触觉史，预测后续特征和力，以生成工具抓放动作块。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| FAKP | Force-Aware Keypoint Policies | 力感知关键点策略 |
| DIFT | Diffusion Features | 转移参考图关键点 |
| ACT | Action Chunking Transformer | 根据感知输出动作块 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 索尼集团 |
| 作者 | Yuka Ariki、Tetsuya Narita |
| 原文 | [arXiv:2612.30865v1](https://arxiv.org/html/2612.30865v1) |

## 为什么重要

夹钳的长度和弹性变化会改变夹持所需的力，图片上相近的姿态不意味着稳定的夹取。

## 核心原理

两个夹尖、两个物体点和一个盘点由 DIFT 在首帧定位，此后由轻量 U-Net 跟踪；13 维相对几何特征和触觉各取最近 18 帧，交叉注意力预测未来 18 步特征和力。ACT 合并腕视图、本体数据、历史和预测，生成末端笛卡尔位姿及夹爪命令；系统报告 10 Hz。

### 流程总览

```mermaid
flowchart TD
  N0["顶视 RGB 提取关键点"]
  N1["相对几何与触觉历史"]
  N2["交叉注意力预测后续力"]
  N3["ACT 输出末端和夹爪动作"]
  N4["连续抓取与放置"]
  N0 --> N1 --> N2 --> N3 --> N4
```

## 工程实践

把未知工具分刚度区间并分开报告训练区间外抓取。10 Hz 是该策略的动作输出，不能据此推断电机环。

## 实验与评测

真机共六把夹钳，三把训练且共 55 条示范，三把留出。另测镊子；多指手八条示范后的结果为定性演示。数字为作者报告，未独立复现。

## 与感知基线对比

用相同的训练示范比较仅图像、图像加触觉和完整模型。前两种配置用于观察加入触觉后的变化，完整模型进一步用相对几何与触觉历史预测未来特征和力。按留出夹钳分别读结果，能区分训练区间内和区间外的抓取表现。

## 结论

融合少量工具几何关键点与指尖触觉史，预测后续特征和力，以生成工具抓放动作块。

- 未知夹钳依然需要同类关键点可见且能迁移，先测遮挡。
- 用力反馈区分滑移与几何定位失准，分别记中间事件和任务完成。
- 多指手演示不能与夹钳的定量结果合并。

## 局限与风险

每种夹钳与抓放位置组合只有三次试验、单训练种子；夹尖遮挡或工具在夹爪内的位置变化都会干扰相对几何和力学映射。

原文与按标题检索均未确认有公开官方实现。

## 关联页面

- 方法：[触觉与阻抗控制](../methods/tactile-impedance-control.md)、[模仿学习](../methods/imitation-learning.md)
- 任务：[机器人操作](../tasks/manipulation.md)
- 对照阅读：[GFC](paper-gfc.md)

## 参考来源

- [预印本一手资料归档](../../sources/papers/force-aware-keypoint-policies_arxiv_2612_30865.md)

## 推荐继续阅读

- [原文 PDF（v1）](https://arxiv.org/pdf/2612.30865v1)
