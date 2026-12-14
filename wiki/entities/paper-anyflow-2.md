---
type: entity
project_id: anyflow-2
arxiv: "2612.05524"
project: https://nvlabs.github.io/AnyFlow/2.0/
code: https://github.com/NVlabs/AnyFlow/tree/main/AnyFlow2.0
tags: [paper, video-generation, diffusion, distillation]
status: complete
updated: 2026-12-14
original:
  - ../../sources/papers/anyflow_2_arxiv_2612_05524.md
sources:
  - ../../sources/papers/anyflow_2_arxiv_2612_05524.md
  - ../../sources/repos/anyflow-2.md
related:
  - ../methods/video-generation-workflow.md
  - ../methods/generative-world-models.md
summary: "在学生模型实际产生的状态上同时监督去噪速度和分布，并用连续曲率头从一次主干计算解码同一步内的多个状态。"
---

# AnyFlow 2.0：用分布轨迹回归蒸馏大规模视频扩散模型 | Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression

## 一句话定义

NVIDIA 的 AnyFlow 2.0 在学生自己生成的去噪轨迹上，用同一批中间状态做速度回归和分布对齐，以减少生成所需的主干评估次数。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| DTR | Distributional Trajectory Regression | 对同一批学生状态联用轨迹与分布监督 |
| NFE | Number of Function Evaluations | 去噪函数评估次数，不是推理耗时 |
| LoRA | Low-Rank Adaptation | 发布的低秩适配权重，须配合基模 |

## 为什么重要

单做速度回归不一定能让少步学生覆盖教师的整体样本分布；单做分布匹配又可能丢失多样性。AnyFlow 2.0 将两种监督施加在学生真正会走到的位置，而不是让两种目标各自训练不同的状态。

## 核心机制

学生对一个粗去噪区间执行一次主干计算。连续曲率头输出速度基，按查询时间组合并积分，从同一主干特征得到区间内部的状态和速度。速度与教师监督对齐，分布目标则用局部加噪和带源区间条件的学生分数估计来匹配。双向模型蒸馏是一阶段训练；在因果视频应用中，DTR 替换原训练管线的轨迹初始化阶段，仍有前后阶段。

```mermaid
flowchart LR
    state["学生实际到达的去噪状态"] --> backbone["每个粗区间一次主干计算"]
    backbone --> head["连续曲率头解码中间状态与速度"]
    head --> velocity["教师速度监督"]
    head --> distribution["局部加噪后对齐样本分布"]
    velocity --> update["联合更新学生"]
    distribution --> update
```

## 实验与评测

- **Wan2.1-T2V-14B，表 7：** 480×832、4 NFE 下，AnyFlow 2.0 的 VBench Overall 为 85.02，略低于使用合成训练数据的一代 AnyFlow 的 85.06；同期 V-JEPA 2 的同提示多样性 L2 为 25.41 对 22.55。不能写成所有指标都超过一代。
- **因果世界模型，表 9：** 在 SolarWM-H3 的初始化比较中，4 NFE 的 Orbia Overall 为 65.77，原 AnyFlow 初始化为 63.55，Causal Forcing 为 62.75。该分数衡量视频世界模型，不是机器人任务成功率。
- **流式渲染，表 10：** 保持其余后训练配方时，SolarRenderer 因果版的 Gemini 评审 Overall Elo 从 1312 提至 1404，仍低于该表 4 NFE 双向 SolarRenderer 的 1413。评审分数不代表执行延迟。

## 与第一代对比

[第一代 AnyFlow](https://arxiv.org/abs/2605.13724)每个区间预测平均速度；2.0 用一组基函数描述步内速度变化，并引入共用中间状态的联合监督。4 NFE 说明去噪步数减少，不含文本编码、视频解码或写盘等成本。

## 源码运行时序图

[固定源码](../../sources/repos/anyflow-2.md)静态核对 Wan 文生视频示例。示例载入 Wan2.1 基模和对应 LoRA，输出 81 帧、480×832 视频，编码为 16 fps；这里的 16 fps 是输出媒体帧率。

```mermaid
sequenceDiagram
    autonumber
    participant D as demo.py
    participant P as WanAnyFlow2Pipeline
    participant T as Transformer 和连续基
    participant S as FlowMapDiscreteScheduler
    participant V as VAE
    D->>P: 载入基模和 LoRA，传入提示与四步配置
    P->>S: 设置时间步
    loop 四个去噪区间
        P->>T: 输入当前潜变量与区间两端
        T-->>P: 返回区间预测
        P->>S: 更新潜变量
    end
    P->>V: 解码潜变量
    P-->>D: 返回图像帧
    D->>D: 编码 MP4
```

## 工程实践与局限

双向实验所称 data-free 是不用真实目标媒体或预先算好的教师轨迹，不意味着不用提示词、引用媒体、教师或算力。因果后训练采用原应用的数据与训练配方，不能套用双向的 data-free 标签。公开代码、适配器、测试配置与预计算样例为主要复现入口；引用基模的独立许可。未在本库实跑，不能把 16 张 GB200 的论文配置外推到单卡。

## 结论

2.0 的主要收益是在少步生成中同时兼顾质量和多样性，并提供更好的因果视频轨迹初始化，不是机器人控制或端到端时延结论。

## 关联页面

- [视频生成工作流](../methods/video-generation-workflow.md)
- [生成式世界模型](../methods/generative-world-models.md)

## 参考来源

- [论文全文与核对口径](../../sources/papers/anyflow_2_arxiv_2612_05524.md)
- [固定源码与发布资源](../../sources/repos/anyflow-2.md)

## 推荐继续阅读

- [NVIDIA 官方项目页](https://nvlabs.github.io/AnyFlow/2.0/)
