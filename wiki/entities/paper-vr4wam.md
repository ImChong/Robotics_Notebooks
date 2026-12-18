---
type: entity
project_id: vr4wam
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-18
arxiv: "2612.12528"
project: https://robbyant-research.github.io/VR4WAM/
code: https://github.com/robbyant-research/VR4WAM
original:
  - ../../sources/papers/vr4wam.md
sources:
  - ../../sources/papers/vr4wam.md
  - ../../sources/repos/vr4wam.md
  - ../../sources/sites/vr4wam.md
  - ../../sources/models/vr4wam.md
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

### 异步部署代码路径

[rtc_policy_runner.py](https://github.com/robbyant-research/VR4WAM/blob/625d85a201b8a603d51af03665b9c87a7da26ad0/scripts/deploy/rtc_policy_runner.py) 与 [rtc_inference.py](https://github.com/robbyant-research/VR4WAM/blob/625d85a201b8a603d51af03665b9c87a7da26ad0/src/vr4wam/research/rtc_inference.py) 的静态核对。下图是异步、仍有旧动作可执行的常规分支；不把控制 tick 的示例值当成硬件实测频率。

```mermaid
sequenceDiagram
  participant C as 控制周期
  participant R as 异步 RTC 调度
  participant W as 后台推理
  C->>R: 新观测与当前参考锚点
  R->>W: 旧动作剩余前缀重锚后，异步请求下一块
  R-->>C: 继续从当前动作块取指令
  W-->>R: 解码为物理坐标的动作块
  C->>R: 后续周期检查新块
  R-->>C: 按已过去的步数对齐后切换
```

## 评测与证据

约 24,000 小时双臂数据的预训练版本，在 RoboTwin、RoboCasa 取得作者报告的领先成绩；RoboDojo 的领先限定为无记忆策略。要把分布内拟合和分布外泛化分开比较。 Feature Forcing 有额外计算开销；作者报告的真机结果建立在任务专用后训练上。

按论文附录 E 表 9，规模化预训练后再微调的百分比；三列为 Wan VAE / V-JEPA 2.1 / 耦合版：

| 基准与条件 | Wan VAE | V-JEPA 2.1 | 耦合版 |
|---|---:|---:|---:|
| LIBERO-Plus，论文的原任务指令口径 | 77.5 | 78.8 | 87.1 |
| RoboTwin 2.0，干净场景 | 85.8 | 89.0 | 89.1 |
| RoboTwin 2.0，随机化场景 | 61.8 | 67.1 | 67.0 |
| RoboCasa-Panda，24 项 | 64.1 | 62.8 | 70.0 |

耦合版在 LIBERO-Plus 提升 8.3 个百分点（对最强单空间），但 RoboTwin 随机化场景与单 V-JEPA 2.1 基本持平。附录 F 的评测器发布指令是另一口径，不能混报。Feature Forcing 在推理时**不运行第二个视觉编码器**，但会多一次世界 Transformer 前向来预测辅助特征；不等于没有额外推理开销，也不解码未来画面。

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

[固定权重发布](../../sources/models/vr4wam.md)有 3 个预训练权重和 12 个仿真基准微调权重，含 32 维 PCA 接口与各基准归一化统计。优先按基准与变体下载，不要把预训练权重直接当目标基准的微调策略。模型卡标注单份约 12 GB，文件大小不等于运行显存；不应假定 8 GB 显卡可以直接加载。报告中的真机任务专用权重不在该清单。

## 局限与风险

特定骨干、预训练编码器与评测分布的结论，不代表所有 WAM 或真机条件；已有权重不等于能从原始数据复训。FR3 管插入经过 46 条指定任务示范后训练；耦合版在分布内为 15/20、未见初始位置为 9/20。

## 关联页面

- [方法入口：generative-world-models](../methods/generative-world-models.md)
- [交叉阅读：behavior-cloning](../methods/behavior-cloning.md)

## 参考来源

- [论文原文归档](../../sources/papers/vr4wam.md)
- [官方发布材料](../../sources/repos/vr4wam.md)
- [官方项目入口](../../sources/sites/vr4wam.md)
- [官方模型卡与版本固定的发布清单](../../sources/models/vr4wam.md)

## 推荐继续阅读

- [Exploring Visual Representations for World-Action Models（arXiv HTML）](https://arxiv.org/html/2612.12528v2)
- [公开权重](https://huggingface.co/Robbyant-Research/VR4WAM)
