---
type: entity
project_id: counterstrike-10k
tags: [dataset, multi-agent, world-model, video]
status: complete
updated: 2026-12-18
arxiv: "2612.01376"
project: https://arnieramesh.com/counterstrike/dataset/
code: https://github.com/AnirudhhRamesh/CounterStrike-Dataset
summary: "同一 CS2 游戏回合的十视角回放、音频和动作状态标注；10K 已托管版本为 Dust II 子集，适合研究跨视角时间对齐与共享世界模型，不是真机数据。"
original:
  - ../../sources/papers/counterstrike-25k-arxiv-2612-01376.md
  - ../../sources/datasets/counterstrike-10k.md
sources:
  - ../../sources/papers/counterstrike-25k-arxiv-2612-01376.md
  - ../../sources/datasets/counterstrike-10k.md
  - ../../sources/repos/counterstrike-dataset.md
related:
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/generative-world-models.md
  - ./webdataset.md
---

# CounterStrike-10K：十视角同步游戏回放数据 / CounterStrike-10K: Synchronized Multi-View Gameplay Dataset

## 一句话定义

同一职业级 CS2 游戏回合的十视角回放、音频和动作状态标注，可用于研究多个智能体看到的世界是否一致；不是机器人或真实世界动作数据。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| POV | Point of View | 单个玩家视角；每小时单视角计 1 POV-hour |
| QA | Quality Assurance | 打包前的缺帧、黑帧、重复视角、解码与对齐检查 |
| EPE | End-Point Error | 论文用光流端点误差衡量预测运动与参考的差别 |

## 为什么重要

同一状态变化应在不同摄像头中保留一致的时间关系。把多路画面按共享回合和 tick 对齐，比把不同回合的相似视频并排更有价值。作者 Anirudhh Ramesh 在 ETH Zürich 就读期间完成本研究；作者数据卡把 NeurIPS 2026 Evaluations & Datasets 记录与早期 **CounterStrike-1K** 归档关联，不能把 10K 子集或 25K 总清单自动当作同一会议版。

## 核心原理

```mermaid
flowchart LR
  A["职业比赛回放"] --> B["按比赛、回合和视角建立索引"]
  B --> C["渲染及对齐视频、音频和日志"]
  C --> D["检查缺帧、损坏、冻结及重复视角"]
  D --> E["按回合打包 WebDataset，附 Parquet 索引"]
  E --> F["按共享 tick 取窗，显式标记无效视角帧"]
```

每个纳入回合有十个玩家片段，但每个片段覆盖的时间区间可能不同。32 FPS 图像、64 Hz 原始回放日志与对齐到图像帧的数组是三种不同口径。批量读取要保留 `valid_frames`，不能把补齐的零值当真实观测，或当玩家在整个回合一直有帧。

## 工程实践

| 发布项 | 地图与规模 | 已公开的主要模态 |
|---|---|---|
| 10K | 仅 Dust II；497,500 片段、9,823.97 POV-hours、1,269.71 同步小时（至少两视角同时存在） | RGB、音频、动作、状态、事件、相机、框和掩码；没有 10K 深度或三维骨骼 |
| 0.1K / Tiny | 0.1K 为八图中的 7,580 片段；Tiny 为少量片段 | 深度只在这些小规模发布中提供 |
| 当前 1K | 八图、1,208.91 POV-hours；不同于另行归档的早期 7 图 1,490.82 POV-hours | 额外有三维骨骼；不含完整深度 |
| 25K | 八图，最终清单 7,077 场、26,972.44 POV-hours | 发布的是总清单；没有托管完整 25K 视频分片 |

数据集标注 CC BY-NC 4.0（限作者拥有的权利）；游戏资产归 Valve，第三方组件须另查许可。这里只是数字环境的数据和索引，**不能直接做机器人动作重定向**。使用同场共享视角时按比赛切分，将不同视角放在同一数据分区，避免同一事件泄漏进训练和测试。

## 源码运行时序图

按 [作者仓固定提交](https://github.com/AnirudhhRamesh/CounterStrike-Dataset/tree/e5f54a9d090665c80ad4a0d23a3b3dda34705eb8) 的 `CounterStrikeDataset.from_hub`、`read_round` 静态核对。分片在哪些子集未托管应先看数据卡；元数据索引存在不保证媒体全齐。

```mermaid
sequenceDiagram
  participant U as 数据调用方
  participant R as CounterStrikeDataset
  participant H as HF 固定数据版本
  U->>R: from_hub 选择 release 与 split
  R->>H: 读取比赛、片段、分片索引并核对模态
  U->>R: read_round 按回合与共享 tick 取窗
  R->>R: 校验十视角和时间网格，仅解码相交区间
  R-->>U: 返回对齐观测和 valid_frames
```

## 评测与对比

作者在 69 个留出回合（690 个视角）对比录制动作与换成另一回合动作，MIRA 的光流 EPE 从 0.0411 降至 0.0352（作者按未四舍五入数值报告改善 14.2%）。这是对动作条件敏感性的测试，不证明多人画面完全一致。三个配对随机种子的同步训练平均损失只降 0.482%，置信区间包含零。论文的动作模型示例没有建立可靠的任务胜任度；本次未运行模型或下载完整媒体。

## 局限与风险

公开数据卡提醒早期 2D 框存在偶发整屏错误；源码修复不代表已发布的标注已重传。不要把 10K 的所有 POV 时长当成十视角重叠时长。只核对了发布目录和源码静态调用链，不代表文件内容或基准跑过全量验证。

## 结论

它最值得借鉴的是以同一回合作为同步单位、明确缺失帧并且打包时按回合组织数据。选版本前先确认需要的是规模、地图覆盖、深度，还是十视角的同时有效窗口。

## 关联页面

- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [WebDataset](webdataset.md)

## 参考来源

- [作者项目页](https://arnieramesh.com/counterstrike/dataset/) · [CounterStrike-25K 作者论文](https://arxiv.org/abs/2612.01376v1)
- [发布清单与许可](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset) · [早期 1K 归档](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-1K)

## 继续阅读

从 [WebDataset](webdataset.md) 对比顺序读分片与基于索引抽取同步窗，先交叉检查视角有效性，再确定训练/验证的切分粒度。
