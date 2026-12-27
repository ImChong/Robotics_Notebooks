---
type: entity
project_id: sparsedrivev2
tags: [paper, autonomous-driving, trajectory-scoring, path-velocity-factorization, navsim, bench2drive]
status: complete
updated: 2026-12-26
arxiv: "2603.29163"
code: https://github.com/swc-17/SparseDriveV2
weights: https://huggingface.co/wenchaosun/SparseDriveV2
venue: ECCV 2026
original: ../../sources/papers/sparsedrivev2_arxiv_2603_29163.md
sources:
  - ../../sources/papers/sparsedrivev2_arxiv_2603_29163.md
  - ../../sources/repos/sparsedrivev2.md
related:
  - ./paper-sparsedrive.md
  - ./paper-diffusiondrive.md
  - ./paper-rcl-ref-e25271fa6f028e5611cf-navsim-data-driven-non-reactive-autonomous-vehic.md
  - ./painode-104-bench2drive.md
  - ../methods/trajectory-optimization.md
  - ../methods/imitation-learning.md
summary: "SparseDriveV2 把静态轨迹词表分解为几何路径和时间速度序列，通过两阶段粗筛与联合精评分，使262144个候选无需全部进行昂贵的场景交互。"
---

# SparseDriveV2：超密静态词表的端到端驾驶评分

Wenchao Sun 等，清华大学、Horizon Continental Technology、Horizon。[论文](https://arxiv.org/abs/2603.29163)（v1 20 页，仓库公告 ECCV 2026 接收）。与 [SparseDrive](./paper-sparsedrive.md) 原论文独立。

## 一句话定义

把几何路径和速度序列分别评分，保留最有希望的组合，再做联合的场景评分，选择现有轨迹而非生成新轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| PDMS | PDM Score | NAVSIM v1 综合指标 |
| EPDMS | Extended PDM Score | NAVSIM v2 扩展指标 |
| DFA | Deformable Aggregation | 沿路径/轨迹采样视觉特征 |
| MHA | Multi-Head Attention | 多头注意力 |

## 为什么重要

静态词表从 8192 扩到 262144 不必将其全部送过复杂网络；Hydra-MDP scaling 显示更密候选能改善覆盖，但 32768 单体候选在48GB L20上 OOM。将空间几何与时间速度分开后，粗筛网络只需分别对1024条 path和256条 velocity进行评分。

## 核心原理

1. 从示范提取等空间间隔路径和等时间间隔速度，分别 K-means 聚类。
2. 累计距离 s(t)=Σ v(k)Δt，沿路径插值组合轨迹；缺失空间部分用有效性 mask。
3. 相机特征、本体状态与 path/vel embedding 交互，逐层 top-k；第一层128×64，第二层 NAVSIM v1 20×20、v2 20×10。
4. 对最后组合场景再条件化，预测指标子分数，选综合最高轨迹。NAVSIM 教师指标 BCE 加示范软分类；Bench2Drive 按附录 A 仅做模仿学习。路径/速度分别评分不保证最优联合组合保留。

## 流程总览

```mermaid
flowchart TD
  A["离线示范"] --> P["1024 路径 anchors"]
  A --> V["256 速度 anchors"]
  O["多相机与车辆状态"] --> E["场景与状态特征"]
  P --> C["路径与速度独立粗评分"]
  V --> C
  E --> C
  C --> K["两层 top-k 过滤"]
  K --> J["候选轨迹组合、特征重条件化"]
  E --> J
  J --> S["指标联合评分"]
  S --> T["选最高分轨迹"]
```

## 评测与基线对比

| 设定 | 作者报告 |
|---|---|
| NAVSIM v1 | PDMS 92.0（后续官方权重表92.22） |
| NAVSIM v2 | 修正后 EPDMS 90.1、旧口径86.7（后续权重90.38/87.04） |
| Bench2Drive CARLA | Driving Score 89.15、成功率70.00%、五类能力均值67.67 |

NAVSIM 4s horizon、0.5s 间隔8步与50m path；三相机256×512、ResNet34。Bench2Drive 附录A 3s 6步、15m path，六相机256×704、ResNet50，而非摘要一律ResNet34。仿真闭环≠道路实车验证。

原文在 NAVSIM v2 上按修正后的 EPDMS 口径报告 SparseDriveV2 90.1、DiffusionDriveV2 87.5。旧口径下两者分别为 86.7 和 85.5。复核排名时应在同一评分口径下比较。 [原文归档](../../sources/papers/sparsedrivev2_arxiv_2603_29163.md)

## 工程实践

main 及 bench2drive 分支分别提供训练/评估。原始 NPY 已核对四组 shape/hash，NAVSIM path (1024,50,3)、velocity (256,8)；B2D path (1024,15,2)、velocity (256,6)。公开4个 checkpoint、词表及 B2D 数据索引（未下载反序列化模型文件）；代码 Apache-2.0，权重许可未标明。当前代码实际预载组合轨迹/掩码并按 batch repeat 后 gather，不等于彻底消除稠密轨迹内存。

### 源码运行时序图

```mermaid
sequenceDiagram
    participant A as SparseDriveAgent.forward
    participant M as SparseDriveModel.forward
    participant H as TrajectoryHead.forward
    participant D as CustomTransformerDecoder
    A->>M: camera_feature status_feature
    M->>H: 视觉与状态编码
    H->>D: path vel embeddings 与冻结词表
    D->>D: 两层 top-k gather
    D->>D: 联合变形聚合 预测指标
    D-->>H: argmax 轨迹与 loss_dict
    H-->>M: trajectory
    M-->>A: output
```

## 局限

词表覆盖仍取决于示范，粗筛可能删除实际最好的联合候选；论文附录展示导航意图错误。模型预测安全指标并非安全证明。NAVSIM旧版与修正评分不可混比；作者报告未独立复现。

## 结论

静态词表可通过因子化表示和分层打分获得更高覆盖；模型不必动态生成每条候选，但仍需联合筛选验证。

## 关联页面

- [SparseDrive](./paper-sparsedrive.md) / [DiffusionDrive](./paper-diffusiondrive.md)
- [NAVSIM](./paper-rcl-ref-e25271fa6f028e5611cf-navsim-data-driven-non-reactive-autonomous-vehic.md) / [Bench2Drive](./painode-104-bench2drive.md)
- [轨迹优化](../methods/trajectory-optimization.md) / [模仿学习](../methods/imitation-learning.md)

## 参考来源

- [论文归档](../../sources/papers/sparsedrivev2_arxiv_2603_29163.md)
- [官方源码与模型](../../sources/repos/sparsedrivev2.md)

## 推荐继续阅读

- [SparseDrive](./paper-sparsedrive.md)
- [DiffusionDrive](./paper-diffusiondrive.md)
