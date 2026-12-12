---
type: entity
project_id: vr4wam
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-12
arxiv: "2612.12528"
project: https://robbyant-research.github.io/VR4WAM/
code: https://github.com/robbyant-research/VR4WAM
original:
  - ../../sources/papers/vr4wam.md
sources:
  - ../../sources/papers/vr4wam.md
  - ../../sources/repos/vr4wam.md
  - ../../sources/sites/vr4wam.md
related:
  - ../methods/generative-world-models.md
  - ../methods/behavior-cloning.md
summary: "固定 WAM 架构、逐项改变状态空间，用受控实验分离视觉表征与网络规模的影响。"
---

# 世界动作模型的视觉表征研究 / Exploring Visual Representations for World-Action Models

## 一句话定义

固定 WAM 架构、逐项改变状态空间，用受控实验分离视觉表征与网络规模的影响。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| WAM | World-Action Model | 联合预测世界变化和动作的模型 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 香港科技大学、南京大学、诺丁汉大学、蚂蚁集团 Robbyant |
| 作者或维护者 | Jiacheng Dong、Lin-Zhuo Chen 等 |

固定 WAM 架构、逐项改变状态空间，用受控实验分离视觉表征与网络规模的影响。

## 核心原理

研究将两种重建隐空间与四种预训练编码器表征置于同一骨干下，从头训练超过 100 个模型。Feature Forcing 预测第二种表征并将预测结果反馈给世界分支；不是把两个冻结编码输出简单拼成输入。

```mermaid
flowchart LR
  S0["固定架构和控制接口"] --> S1
  S1["切换视觉状态空间"] --> S2
  S2["比较单空间及双空间耦合"] --> S3
  S3["预训练后分任务闭环评测"]
```

## 源码运行时序图

固定提交 [`625d85a20`](https://github.com/robbyant-research/VR4WAM/tree/625d85a201b8a603d51af03665b9c87a7da26ad0)，依据[源码入口](https://github.com/robbyant-research/VR4WAM/blob/625d85a201b8a603d51af03665b9c87a7da26ad0/scripts/train.py)静态追踪，未运行完整训练或评测。

```mermaid
sequenceDiagram
  participant U as 入口
  participant P as 任务管线
  participant E as 执行模块
  participant O as 产物
  U->>P: 训练启动脚本交给 Accelerate
  P->>E: Hydra 组合 benchmark 与 space/coupling
  E->>E: 按训练窗口读取样本并更新 WAM
  E-->>O: 写出参数及评测所需的统计文件
```

## 评测与证据

约 24,000 小时双臂数据的预训练版本，在 RoboTwin、RoboCasa 取得作者报告的领先成绩；RoboDojo 的领先限定为无记忆策略。要把分布内拟合和分布外泛化分开比较。 Feature Forcing 有额外计算开销；作者报告的真机结果建立在任务专用后训练上。

## 与其他工作的对比

- **对比单视觉空间或简单拼接冻结编码**：在固定 WAM 骨干下受控对比两种重建隐空间与四种预训练编码器；提出 Feature Forcing 预测第二种表征并反馈给世界分支，而非简单拼接冻结编码特征。
- **对比有记忆策略与不同评测分布**：在 RoboTwin、RoboCasa 取得领先，在 RoboDojo 的领先限定为无记忆策略对比；FR3 管插入经 46 条示范后训练，耦合版分布内 **15/20**、未见初始位置 **9/20**。

## 结论

视觉表征状态空间的选择显著影响世界动作模型的闭环表现，其中受控耦合表征（Feature Forcing）在双臂与仿真任务上优于单一空间基线，但仍受限于算力开销与分布外泛化。

- 复现或微调公开权重时，必须严格匹配空间组合、动作归一化统计量与检查点版本。
- 评估时须把分布内拟合与未见初始位置/分布外泛化分开报告，并计入 Feature Forcing 的额外计算成本。
- 官方代码与权重虽已公开，但约 24,000 小时预训练原始数据未公开，无法直接从零复训同等规模底座。

## 工程实践

官方代码和模型公开，约 24,000 小时预训练原始数据不公开。复现时需匹配训练与评测的空间组合、动作归一化统计、数据版和检查点。

## 局限与风险

特定骨干、预训练编码器与评测分布的结论，不代表所有 WAM 或真机条件；已有权重不等于能从原始数据复训。FR3 管插入经过 46 条指定任务示范后训练；耦合版在分布内为 15/20、未见初始位置为 9/20。

## 关联页面

- [方法入口：generative-world-models](../methods/generative-world-models.md)
- [交叉阅读：behavior-cloning](../methods/behavior-cloning.md)

## 参考来源

- [论文原文归档](../../sources/papers/vr4wam.md)
- [官方发布材料](../../sources/repos/vr4wam.md)
- [官方项目入口](../../sources/sites/vr4wam.md)

## 推荐继续阅读

- [Exploring Visual Representations for World-Action Models（arXiv HTML）](https://arxiv.org/html/2612.12528v2)
- [公开权重](https://huggingface.co/Robbyant-Research/VR4WAM)
