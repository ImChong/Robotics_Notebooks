---
type: overview
tags: [whole-body-control, world-model, humanoid]
status: complete
updated: 2026-12-17
original:
  - ../../sources/blogs/supermimic-differentiable-control-part-2.md
sources:
  - ../../sources/blogs/supermimic-differentiable-control-part-2.md
summary: "八项人形运控工作对照：区分沿用可微训练、复用重置采样、以及只重训基线。"
---

# SuperMimic 之后的八项人形运控研究 | Eight Developments in Differentiable Humanoid Control

## 一句话定义

从同一篇中文策展出发，对照八项人形机器人研究在训练和部署分别改了什么。

## 英文缩写速查

- **WBC**：全身控制。
- **WM**：世界模型，此处主要学习身体或接触动力学。

## 为什么重要

「引用 SuperMimic」不等于「用了同一套训练算法」。先分清是复用了整条可微训练、只借一项训练配方，还是把它当对照，才能解释论文结果。

## 核心机制

```mermaid
flowchart LR
  A["SuperMimic：可微动力学与跟踪"] --> B["改条件：视觉、局部路径、语言"]
  A --> C["扩任务：载荷、约束避障、跨本体"]
  A --> D["复用重置采样：DynaFlow+"]
  A -. "重训作对照" .-> E["SHADOW：地形与接触梯度"]
```

## 工程实践

把验收拆成三个问题：世界模型预测准不准、它给的梯度是否指向仿真中真实改善的方向、训练后的策略在未见条件或真机是否有效。不要混用三组结果。

## 局限与风险

本页是导航，不是独立实验或复现报告。二手文章对作者署名、仿真或真机结果、机构和版本的描述以各项目一手来源为准。

## 关联页面

- [Super Visual Mimic](../entities/paper-super-visual-mimic.md)：训练共用运动解码器，把特权参考和深度视觉联合学习；跨物理引擎仍只是仿真。
- [A3 路径条件运控](../entities/paper-path-conditioned-humanoid-motion-priors.md)：先蒸馏步态，再在学生访问的状态优化路径编码与动作解码。
- [Human, Meta-Human, Humanoid](../entities/paper-human-meta-human-humanoid.md)：把第三视角视频的接触和物体约束带进重定向与可微控制。
- [DIRECT](../entities/paper-direct-text-humanoid.md)：语言驱动生成与执行一起训练，检索命中率不等于真机走完指令。
- [SuperSafe](../entities/paper-supersafe-humanoid.md)：约束训练允许为避障牺牲一部分跟踪精度；候选安全集并非整机认证。
- [Kin-Π](../entities/paper-kin-pi.md)：按本体拓扑学习动力学，共享策略，用物理归一化避免伪形态差异。
- [DynaFlow+](../entities/paper-dynaflow-plus.md)：借用低回报重置采样；论文消融直接衡量的是连续窗口推演。
- [SHADOW](../entities/paper-shadow-humanoid-control.md)：相近技术路线，重训 SuperMimic 作比较；检查地形梯度方向，不只比较预测误差。

## 参考来源

- [中文原文及阅读记录](../../sources/blogs/supermimic-differentiable-control-part-2.md)
- 八项一手来源见上方各独立详情。

## 推荐继续阅读

先对照 Super Visual Mimic 和 SHADOW 的地形信息如何进入训练，再比较 DynaFlow+ 的窗口衔接与 Kin-Π 的跨本体归一化。
