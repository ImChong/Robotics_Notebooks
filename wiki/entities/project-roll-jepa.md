---
type: entity
project_id: roll-jepa
title_en: "Roll-JEPA: Temporally Factorized Latent Prediction for Robot Manipulation"
tags: [robotics, manipulation]
status: complete
updated: 2026-12-17
code: https://github.com/teee000/Roll-JEPA
original:
  - ../../sources/repos/roll-jepa.md
sources:
  - ../../sources/repos/roll-jepa.md
related:
  - ../methods/generative-world-models.md
  - ../methods/imitation-learning.md
summary: "分段潜空间预测训练操作策略"
---

# ROLL-JEPA：分段潜空间预测训练操作策略

*Roll-JEPA: Temporally Factorized Latent Prediction for Robot Manipulation*

## 一句话定义

共享预测器分段推进潜变量，然后终点特征及动作头监督。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB | Red Green Blue | 摄像机彩色观测 |
| DoF | Degrees of Freedom | 本体可独立控制的自由度 |
| VLA | Vision-Language-Action | 从感知与任务条件到动作的策略类别 |

## 为什么重要

8、20 或其他训练细节不要从显卡耗时反推；复验须固定种子、检查点和每任务回合数。

## 核心机制

腕部图像与本体状态 → 共享预测器分段推进潜变量 → 终点特征及动作头监督 → 部署时跳过预测器并输出动作块。

```mermaid
flowchart LR
  A["腕部图像与本体状态"] --> B["共享预测器分段推进潜变量"]
  B --> C["终点特征及动作头监督"]
  C --> D["部署时跳过预测器并输出动作块"]
```

## 实验与评测

最佳检查点在 40 个联合训练任务通过 1934/2000 次 LIBERO 仿真，长任务子集 92%；单 RTX 5090 约两小时、推理 19.88M 参数均为作者报告。

## 源码运行时序图

源码固定至 [a5cb4fa](https://github.com/teee000/Roll-JEPA/tree/a5cb4fabc3de92a4c3bbd7d830b608bc0ee4e971)。以下是 `eval_roll_jepa.py` 的仿真评估路径，训练另由 `train_roll_jepa.py` 执行。

```mermaid
sequenceDiagram
  autonumber
  participant E as LIBERO 环境
  participant R as Roll-JEPA 评估器
  participant M as 策略
  E-->>R: 观测与本体状态
  R->>M: 队列为空时传入图像、状态、任务 ID
  M-->>R: 反归一化动作块
  R->>E: 取队首动作执行
  E-->>R: 新观测与终止标记
```


## 工程实践

- 最佳结果对应 Unfreeze-at-30、epoch 44、seed 8；Goal / Spatial / Object / Long 分别为 97.6% / 98.6% / 98.6% / 92.0%，每个任务 50 次。
- [数据下载](https://modelscope.cn/models/yangfan97/roll_jepa_libero/files)；参考渲染用 MuJoCo 3.3.7、robosuite 1.4.1。README 区分捆绑依赖的 robosuite 1.4.0 / Gym 0.25.2 与参考转换的 1.4.1 / 0.26.2。复验时锁定相机和渲染栈，不混用已渲染数据。
- 固定快照未见 LICENSE，不据源码公开推断可以再分发；本次未运行训练或评测。

## 局限与风险

未证明跨任务零样本及真机泛化；多个检查点在同一基准对比，独立复查应另留任务与初始化。

## 结论

最佳检查点在 40 个联合训练任务通过 1934/2000 次 LIBERO 仿真，长任务子集 92%；单 RTX 5090 约两小时、推理 19.88M 参数均为作者报告。

## 关联页面

- [相关方法：generative-world-models](../methods/generative-world-models.md)
- [相关方法：imitation-learning](../methods/imitation-learning.md)

## 参考来源

- [一手资料核对记录](../../sources/repos/roll-jepa.md)
- [原文](https://github.com/teee000/Roll-JEPA)

## 推荐继续阅读

- [原始实验与实现细节](https://github.com/teee000/Roll-JEPA)
