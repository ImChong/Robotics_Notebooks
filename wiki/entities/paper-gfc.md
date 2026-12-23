---
type: entity
status: complete
project_id: paper-gfc
arxiv: "2612.31145"
venue: arXiv
updated: 2026-12-22
tags: [paper, robotics, manipulation, shanghai-innovation-institute, cmu, iit]
summary: "根据轨迹各段的预测耦合学习轨迹级度量，再随机变形度量来构造生成策略的前向扰动。"
sources:
  - ../../sources/papers/gfc_arxiv_2612_31145.md
original:
  - ../../sources/papers/gfc_arxiv_2612_31145.md
related:
  - ../methods/diffusion-policy.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - paper-force-aware-keypoint-policies.md
  - paper-res-jepa.md
---

# GFC：按整段动作的几何结构构造加噪过程｜GFC: Geometry-First Corruption for Generative Imitation Learning

## 一句话定义

根据轨迹各段的预测耦合学习轨迹级度量，再随机变形度量来构造生成策略的前向扰动。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| GFC | Geometry-First Corruption | 几何优先的前向扰动 |
| IID | Independent and Identically Distributed | 独立同分布噪声对照 |
| GMM | Gaussian Mixture Model | 用于拟合终点的混合模型 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 宁波东方理工大学、上海创智学院、卡尔斯鲁厄理工学院、诺丁汉大学、卡内基梅隆大学、意大利技术研究院 |
| 作者 | Sheng Liu、Yanhao Huang、Heng Zhang、Fan Ye、Arash Ajoudani、Ding Zhao、Xiaocong Li |
| 原文 | [arXiv:2612.31145v1](https://arxiv.org/html/2612.31145v1) |

## 为什么重要

同一个动作块的接近、接触和退出相互约束；逐坐标独立加噪不会显式照顾这些关联。

## 核心原理

用跨段预测对扰动的响应细化轨迹度量；随机自伴随场改变度量，沿度量梯度推进前向状态，不再单独抽坐标噪声。固定前向链后训练残差反向模型，并单独拟合有观测条件的终点源。

### 流程总览

```mermaid
flowchart TD
  N0["示范动作块"]
  N1["估计跨段预测敏感度"]
  N2["学习并随机变形轨迹度量"]
  N3["生成前向样本对"]
  N4["训练反向策略与终点分布"]
  N5["条件采样并滚动执行"]
  N0 --> N1 --> N2 --> N3 --> N4 --> N5
```

## 工程实践

工程对照需固定动作块、观测、评测预算和终点源建模能力，再单独更换前向扰动；另记录动作 jerk、块切换不一致和成功率。

## 实验与评测

论文在 Kinova Gen3 上评估 T 块避障推送与纸盒立起两项自定义任务，每项各 100 次。数字为作者报告，未独立复现。

## 与 Diffusion Policy 对比

在作者设置的真机试验中，GFC 与该文的 Diffusion Policy 实现分别在 T 块避障推送成功 87/100 与 2/100，在纸盒立起成功 75/100 与 0/100。比较针对该文的任务、基线和完整策略配置，包含前向扰动与条件终点源的变化。

## 结论

根据轨迹各段的预测耦合学习轨迹级度量，再随机变形度量来构造生成策略的前向扰动。

- 比较扰动核时对齐终点分布拟合能力。
- 测动作块切换比只测单步平滑更贴近滚动执行。
- 真机大差距应按任务、训练设置及基线完成次数解读。

## 局限与风险

整条模型不仅改变加噪，还学习条件终点源；整套策略的增益不能全部归给几何扰动。反向重建损失本身不保证最终生成分布匹配。

原文与按标题检索均未确认有公开官方实现。

## 关联页面

- 方法：[扩散策略](../methods/diffusion-policy.md)、[模仿学习](../methods/imitation-learning.md)
- 任务：[机器人操作](../tasks/manipulation.md)
- 对照阅读：[FAKP](paper-force-aware-keypoint-policies.md)、[Res-JEPA](paper-res-jepa.md)

## 参考来源

- [预印本一手资料归档](../../sources/papers/gfc_arxiv_2612_31145.md)

## 推荐继续阅读

- [原文 PDF（v1）](https://arxiv.org/pdf/2612.31145v1)
