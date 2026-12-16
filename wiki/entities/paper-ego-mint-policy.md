---
type: entity
project_id: ego-mint-policy
arxiv: "2612.19892"
project: https://renming-huang.github.io/EgoMINT/
tags: [paper, manipulation]
status: complete
updated: 2026-12-16
original:
  - ../../sources/papers/ego-mint-policy-arxiv-2612-19892.md
sources:
  - ../../sources/papers/ego-mint-policy-arxiv-2612-19892.md
related:
  - ../methods/imitation-learning.md
  - ../methods/robot-learning-data-pipelines.md
summary: "有动作的机器人示范、人类手部轨迹和未标注视频提供不同层级监督。粗粒度 token 跨本体共享；运动学与连续动作由机器人数据补，不能把视觉行为 token 当成真实关节命令。"
---

# 用共享行为 token 混合训练人类与机器人数据 | Ego-MINT: Learning Generalist Manipulation Policies from Ego-Centric Human and Robot Data

## 一句话定义

有动作的机器人示范、人类手部轨迹和未标注视频提供不同层级监督。

## 英文缩写速查

- **VLA**（Vision–Language–Action）：视觉语言动作策略。

## 为什么重要

人类视频可以加强行为理解，但没有机器人动作标签时不能直接回归机器人控制量。

## 核心机制

有动作的机器人示范、人类手部轨迹和未标注视频提供不同层级监督。粗粒度 token 跨本体共享；运动学与连续动作由机器人数据补，不能把视觉行为 token 当成真实关节命令。

```mermaid
flowchart LR
    A["机器人轨迹与人类视频"] --> B
    B["共享多尺度残差量化"] --> C
    C["按监督质量选 token 前缀"] --> D
    D["流匹配动作块"]
```

## 实验与评测

数据合计 11,128 小时，不是机器人动作标签总量。表 III：真机四个基础任务各 20 次，在未见布局上，Ego-MINT 的 15 条机器人示范从 65.0% 起，加 15 条人类视频后为 86.25%；30 条机器人示范为 91.25%。各条件不要混成零样本成功率。

## 与其他工作对比

与直接对齐人手和机器人手逐帧轨迹不同，方法先学共享行为并控制前缀细度；缺少传感或可控动作的差异不会仅靠量化自动消失。Ego-MINT 不等于人体手与相机重建数据集 MINT。

## 工程实践

按每任务机器人示范和人类视频分别记账；one-shot 表示新任务一条机器人示范，不代表零标注。

## 局限

实验针对所测人手视频和机器人；跨形态适配仍需要目标机器人资料。

## 结论

有动作的机器人示范、人类手部轨迹和未标注视频提供不同层级监督。

## 推荐继续阅读

复查§III–VI、表 III、局限。区分数据、算法、评测协议和可复现材料，不将作者数字视为本地实测。

## 关联页面

- [方法入口](../methods/imitation-learning.md)
- [应用与验证](../methods/robot-learning-data-pipelines.md)

## 参考来源

- [一手原文](https://arxiv.org/html/2612.19892v1) · [作者项目页](https://renming-huang.github.io/EgoMINT/)
- [核查归档](../../sources/papers/ego-mint-policy-arxiv-2612-19892.md)
