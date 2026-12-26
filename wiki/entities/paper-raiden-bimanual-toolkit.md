---
type: entity
project_id: raiden-bimanual-toolkit
tags: [paper, toyota-research, bimanual, manipulation, teleoperation, data-collection, simulation, real2sim, benchmark]
status: complete
updated: 2026-12-25
arxiv: "2612.36361"
project: https://raiden.tri.global/
code: https://github.com/TRI-ML/raiden
original:
  - ../../sources/papers/raiden_arxiv_2612_36361.md
  - ../../sources/repos/raiden.md
sources:
  - ../../sources/papers/raiden_arxiv_2612_36361.md
  - ../../sources/repos/raiden.md
related:
  - ../tasks/bimanual-manipulation.md
  - ../tasks/teleoperation.md
summary: "Raiden 2.0 将双 YAM 多模态遥操作、标定、LeRobot 转换和数字孪生闭环评测结合；九任务 1800 示范、3150真机与同初始条件模拟回合，按策略平均 rubric progress 的每任务相关 r=0.82 ID/0.86 OOD，手工拟合。"
---

# Raiden 2.0：双臂 YAM 采集与数字孪生策略评测

原文：[arXiv v1](https://arxiv.org/pdf/2612.36361v1) · [项目](https://raiden.tri.global/) · [Raiden](https://github.com/TRI-ML/raiden) · [Raiden-Sim](https://github.com/TRI-ML/raiden-sim) · [文档](https://tri-ml.github.io/raiden/)

## 一句话定义

TRI 用一个站点接口贯通 YAM 双臂标定、RGB-D/触觉采集、遥操作、策略服务和仿真验证；数字孪生的价值主要在于同任务内筛选 checkpoint，而非绝对模拟成功率直接预测真实成功率。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IC | Initial Condition | 用于复位与配对评测的初始条件 |
| ID / OOD | In-Distribution / Out-of-Distribution | 分布内和分布外的初始条件 |
| MMRV | Mean Maximum Rank Violation | 衡量模拟与真实策略排序差异，越低越好 |
| HG-DAgger | Human-Gated Dataset Aggregation | 由人接管并采集纠正示范 |

## 为什么重要

标定、同步、采集和评测常被各项目独立重做。共用 station API 和初始条件库可以预筛真实硬件测试，同时保留任务阶段 rubric，并让仿真代理成功轨迹进入后训练。

## 核心机制

1. FiDex 基座板重复标定 + 可选 ChArUco，30fps camera 与约98Hz joint log，同左臂坐标；主从、SpaceMouse、VR、可选 OpenTac。
2. 转换：近邻帧匹配≤16.7ms，drop missing slots，实测关节插值、动作 hold、动态腕外参 FK；LeRobot v3或v2.1。失败默认不转换。
3. SimBackend 替代 arm/camera 而非上层 pipeline；真实站扫描 CAD、称重、GS房间、MuJoCo 4.0；先重放/接触台架再用 dev IC 物理拟合。模拟 Gripper 柔顺视觉外观与物理刚体分离。
4. 配对 IC 上复位与 rollout，真机人工、仿真 privileged-state scorer；success 全阶段完成，progress 为 rubric 完成比例。

```mermaid
flowchart LR
  C["标定与控制"] --> H["HardwareBackend"]
  H --> R["真实 YAM"]
  H --> S["Raiden-Sim"]
  R --> D["同步记录与元数据"]
  S --> D
  D --> L["LeRobot 数据"]
  I["共享 ID / OOD IC"] --> R
  I --> S
  R --> E["人工 rubric"]
  S --> F["特权状态 rubric"]
  E --> M["按任务策略排序"]
  F --> M
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as rd 命令
  participant B as HardwareBackend
  participant R as DemonstrationRecorder
  participant C as camera / joint threads
  participant W as convert_recording
  U->>B: split / load / activate backend
  U->>R: run_recording
  R->>C: start_recording
  C-->>R: 多流时间戳与采集
  R->>R: stop, 写 metadata 和 robot_data
  U->>W: rd convert
  W->>W: 参考帧匹配 / FK / 动作 hold
  W-->>U: LeRobot dataset
```

评测专用 `raiden-sim policy` 则用 Episode.run、模型远端 server 和 Executor.step 30Hz 锁步；不是上述墙钟采集路径。

## 实验与评测

9任务×200成功演示（1800、22.4h），三站31物体；9×5×35×2=3150真机和3150对应模拟。Pearson 是每任务5个策略平均 rubric progress 的相关，再平均9任务（不是 success 或逐轨迹）。MMRV 越低越好。

## 配对初始条件下的仿真与真机对比

|指标|ID|OOD|
|---|---:|---:|
|Mean per-task r|0.82|0.86|
|90% bootstrap interval|0.72–0.85|0.78–0.88|
|MMRV|0.078|0.042|
|正确策略对|86%|88%|

按 mean progress 排序双方均 Flex-π > π0.5 > Cosmos3 > ASPIRE > Foundry；Flex-π ID real/sim success 为43/14%、progress75/60%。留出 ID（未调参 IC）r0.83、OOD从未参与调参；但只有 ASPIRE 未用于环境闭环调参。
SortUtensils 单任务，用 ASPIRE 成功模拟轨迹补充真实数据，40 OOD IC每组、控制相同更新步数：π0.5 5/40→12/40 真机 success，progress43→68%；成功回合中位32秒 vs teacher288秒（非模型推理速度）。报告不代表普遍蒸馏收益。

## 结论

Raiden 的数字孪生可在同一任务内预筛双臂策略，候选策略的真实成功率需在留出的硬件试验中验证。

- 配对仿真和真机的初始条件，使用同一分阶段判据，分别记录阶段进度和整项成功。
- 在任务内比较策略排序，并用独立于环境拟合的初始条件验收候选。
- 比较仿真轨迹对后训练的收益时固定更新步数。本文对应的真机证据来自 SortUtensils 单项任务。

## 工程实践

Raiden 和 Raiden-Sim 均 CC BY-NC 4.0；公开 1800 示范、四模型及资产；公开真实评测数据当前2327条四策略，不能等同论文3150；模拟评测3150 gated:auto。项目页的 sim distillation 仍 coming soon。固定 MuJoCo4.0.0、asset manifest及 IC、材料哈希；真实相机与模拟图像处理、夹爪/控制器时钟需按模型卡保持一致。GPU server、LFS权重和深度运行库另装。真实机器人有机械风险，soft e-stop 不能等于认证安全系统。

## 局限与风险

手工构建/拟合不是自动 Real2Sim；接触密集任务真实与模拟绝对分差距大，未验证跨实体站点排序；OpenTac 可录制但仿真未集成；agent distill 仅单任务单模型。公开 CLI 四个训练模型，无 ASPIRE 直接入口，完整 scorer/蒸馏轨迹未确认。作者结果，未独立运行 GPU/硬件。

## 关联页面

- [双臂操作](../tasks/bimanual-manipulation.md)：双臂采集与任务阶段评测。
- [遥操作](../tasks/teleoperation.md)：标定、同步、录制、人工接管。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：用配对初始条件校准仿真排序与真机结果的关系。

## 参考来源

- [论文全读](../../sources/papers/raiden_arxiv_2612_36361.md)
- [源码和发布核读](../../sources/repos/raiden.md)

## 推荐继续阅读

- [录制指南](https://tri-ml.github.io/raiden/guide/recording/)
- [仿真复现](https://tri-ml.github.io/raiden/sim/reproducibility/)
- [公开示范](https://huggingface.co/datasets/TRI-ML/raiden-multitask-teleop)
