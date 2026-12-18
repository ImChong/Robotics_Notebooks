---
type: entity
project_id: sage-dexman
title_en: "Grounding Dexterous World Action Models in Physical Representations"
tags: [robotics, manipulation]
status: complete
updated: 2026-12-18
arxiv: "2612.24998"
original:
  - ../../sources/papers/sage-dexman.md
sources:
  - ../../sources/papers/sage-dexman.md
related:
  - ../methods/generative-world-models.md
  - ../methods/imitation-learning.md
summary: "用三维点流和手部运动学约束灵巧手 WAM"
---

# SAGE-DEXMAN：用三维点流和手部运动学约束灵巧手 WAM

*Grounding Dexterous World Action Models in Physical Representations*

## 一句话定义

联合预测未来视频及手物三维点流，然后以手部拓扑和正运动学连接关节动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB | Red Green Blue | 摄像机彩色观测 |
| DoF | Degrees of Freedom | 本体可独立控制的自由度 |
| VLA | Vision-Language-Action | 从感知与任务条件到动作的策略类别 |

## 为什么重要

把像素变化、三维手物运动、手部拓扑及动作的误差分别对照，避免以画面相似度代替物理验收。

## 核心机制

视觉观测与任务条件 → 联合预测未来视频及手物三维点流 → 以手部拓扑和正运动学连接关节动作 → 推理仅下发动作块。

```mermaid
flowchart LR
  A["视觉观测与任务条件"] --> B["联合预测未来视频及手物三维点流"]
  B --> C["以手部拓扑和正运动学连接关节动作"]
  C --> D["推理仅下发动作块"]
```

## 实验与评测

22 项仿真及六项真机灵巧操作，相对最强受测对照平均成功率分别提高 5.6 和 16.7 个百分点。

## 与其他工作对比

在 Bench2Dex 22 项五指灵巧手仿真任务（Table 1，每任务 200 次、120k 更新预算）中，Sage-DexMan 取得 53.2% SR 与 73.5% LSCR，优于最强基线 Cosmos 3（高出 5.6 个百分点 SR 与 4.6 个百分点 LSCR；在 16/22 项任务提升 SR、17/22 项提升 LSCR），也优于同用 Cosmos 3 底座与相同示范的四种适配方案（其中最强 OpenWAM 为 46.2% SR / 67.0% LSCR）。在 6 项真机灵巧操作中，平均成功率较最强基线高出 16.7 个百分点。区别于隐式学习视频–动作对应的 WAM，Sage-DexMan 将手物三维点流与手部可微正运动学显式接入视频先验。

## 源码运行时序图

不适用：论文 Code 链接通向 Intern Robotics 通用文档，未核实 Sage-DexMan 独立可运行入口；[论文所列项目页](https://sage-physicalai.github.io/dexman/)也未打开。

## 工程实践

训练时相机投影、局部 3D 运动与可微 URDF 正运动学分别约束相邻模态。附录 B.4 与 §4.1：仿真 20 Hz 执行整段 32 步；真机 15 Hz 每执行 16 步异步请求下一段，均非模型推理频率。

把像素变化、三维手物运动、手部拓扑及动作的误差分别对照，避免以画面相似度代替物理验收。未在本地运行训练或机器人评测。

## 局限与风险

作用链加入了物理结构，但未证明跨任意手型的接触稳定或夹持安全。

## 结论

22 项仿真及六项真机灵巧操作，相对最强受测对照平均成功率分别提高 5.6 和 16.7 个百分点。

## 关联页面

- [相关方法：generative-world-models](../methods/generative-world-models.md)
- [相关方法：imitation-learning](../methods/imitation-learning.md)

## 参考来源

- [一手资料核对记录](../../sources/papers/sage-dexman.md)
- [原文](https://arxiv.org/html/2612.24998v1)

## 推荐继续阅读

- [原始实验与实现细节](https://arxiv.org/html/2612.24998v1)
