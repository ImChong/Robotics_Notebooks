---
type: entity
project_id: dexremo-2611-15981
tags: [paper, dexterous-manipulation, tactile, force-control, hku, oxford]
status: complete
updated: 2026-12-08
arxiv: "2611.15981"
doi: "10.1109/TRO.2026.3758964"
venue: "IEEE Transactions on Robotics"
code: https://github.com/dexremo/dexremo
project: https://dexremo.github.io/
original:
  - ../../sources/papers/dexremo-2611-15981.md
sources:
  - ../../sources/papers/dexremo-2611-15981.md
  - ../../sources/sites/dexremo-2611-15981.md
  - ../../sources/repos/dexremo.md
related:
  - ../overview/embodied-frontier-29-papers-2026-11-16.md
  - ./paper-maniladder-manipulation-benchmark.md
summary: "三指力觉统一到腕部坐标系，帮助操作策略处理粘附、表面清理和埋藏物体揭除。"
---

# DexRemo: A Force-Sensing Hand Platform and Task Suite for Contact-Rich Removal Manipulation｜DexRemo：面向揭除清理操作的力觉灵巧手

## 一句话定义

**DexRemo：面向揭除清理操作的力觉灵巧手**：三指力觉统一到腕部坐标系，帮助操作策略处理粘附、表面清理和埋藏物体揭除。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ACT | Action Chunking Transformer | 动作分块 Transformer |
| DoF | Degrees of Freedom | 关节自由度 |
| RGB | Red Green Blue | 彩色成像 |

## 为什么重要

三指力觉统一到腕部坐标系，帮助操作策略处理粘附、表面清理和埋藏物体揭除。 比起单一 benchmark 排名，研究与工程落地需要分清楚是否具有动作控制闭环、是否能复现以及硬件/数据前提。

## 核心信息

| 条目 | 原始证据 |
|---|---|
| 论文 | [arXiv:2611.15981v1](https://arxiv.org/abs/2611.15981) |
| 正式出版 | IEEE Transactions on Robotics, 2026 · [10.1109/TRO.2026.3758964](https://doi.org/10.1109/TRO.2026.3758964) |
| 作者 | Liman Wang、Hanyang Zhong（等贡献）、Zhaole Sun、Wenting Cao、Babar Jamil、Andy Tyrrell、Shan Luo、Jihong Zhu（通讯） |
| 署名机构 | 正式记录：约克大学、香港大学、牛津大学、耶拿大学；arXiv v1 的对应署名是爱丁堡大学、伦敦国王学院，而不是港大、牛津。 |
| 官方项目 | [主页](https://dexremo.github.io/) · [R1/R2 仓库](https://github.com/dexremo/dexremo) |
| 本页技术口径 | 核对的是作者公开全文 v1，正式版采用出版元数据，不假设两版正文逐字一致。 |

## 核心原理

三指共 12 DoF。每个指尖从三个校准测力元件得到三轴力，再用正向运动学与安装外参将力旋转到腕系。三指各保留三维分量，拼成 9 维向量，不是三指合力，也不包含力矩。三路 RGB、关节位置与速度、21 维指尖位姿与 9 维力经独立编码后输入 ACT。以 [动作分块](../methods/action-chunking.md)和[遥操作示范](../tasks/teleoperation.md)区分训练与执行：每任务 20 条示范；论文策略单帧条件化，在 15 Hz 下预测 100 步关节增量、执行前 50 步后重规划。

### 流程总览

```mermaid
flowchart LR
  obs["三路 RGB、关节位置与速度"] --> fuse["独立编码后融合"]
  force["三指局部系三轴力"] --> align["校准与运动学：旋转到腕系"]
  kinematics["关节状态与安装外参"] --> align
  align --> fuse
  kinematics --> pose["腕系指尖位姿"]
  pose --> fuse
  fuse --> act["ACT 预测 100 步关节增量"]
  act --> execute["15 Hz 执行前 50 步后重规划"]
  execute --> obs
```

## 源码运行时序图

下面是公开 R2 的示范录制，不是论文自主策略的推理：[`57587cd6` 源码快照](https://github.com/dexremo/dexremo/tree/57587cd62ff28963241e9d0a4c8b01aab7daeb02/teleop)。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as dexremo-teleop record
  participant Loop as TeleopProcess / TeleopLoop
  participant Hand as Leader 和 follower 舵机
  participant Input as 摄像头与 BackgroundReader
  participant Rec as Recorder 与 HandKinematics
  participant Data as LeRobotDataset
  CLI->>Loop: cmd_record 启动独立主从进程
  Loop->>Hand: 读 leader 角度，限步进并写 follower
  Hand-->>Loop: 回读 follower 实测角度
  CLI->>Rec: 录制阶段按设置频率请求帧
  Loop-->>Rec: latest 返回状态和命令快照
  Input-->>Rec: 取最近图像和力，陈旧力记 NaN
  Rec->>Rec: 计算指尖位姿并将力旋转到腕系
  Rec->>Data: add_frame 写状态、图像及已发的关节命令
  CLI->>Data: save_episode 保存回合
```

## 工程实践

- R1 提供 CAD、BOM、装配、标定、URDF/MJCF；R2 提供舵机驱动、主从控制与采集。力采集仍需实际变送器适配。几何网格和机械设计采用 CC BY-NC-SA 4.0，代码与仿真文件采用 MIT，见[仓库归档](../../sources/repos/dexremo.md)。
- 录制程序保存的 action 是已发出的关节位置命令，不能直接等同于论文策略输出的关节增量。源码用最近的力与图像样本，有缺失或过期力时保存 NaN；移植时需单列时钟与缺失样本处理。
- 官方当前快照未见论文策略训练、评测实现及权重；检查了 3 项纯 CPU 力传感用例和 12 个模型 XML，未运行策略、仿真或真机。

## 实验与评测

六项匹配核心任务（A1–A4、B1、C1）中，RGB＋关节本体基线为 24%，加入指尖位姿与腕系力后为 83%。三项扩展任务分别为 8/10（指尖自清洁）、9/10（硅胶擦拭）、7/10（揭露猫砂结块），单策略各 10 回合，不并入核心消融。

## 结论

**三指力觉统一到腕部坐标系，帮助操作策略处理粘附、表面清理和埋藏物体揭除。**

1. 保留相同模型与数据预算下的可比口径，不跨基准简单求平均。
2. 优先复核最可能出现数据泄漏、接触失败或部署延迟的环节。
3. 对论文未检验的部署条件单列验证计划。

## 与其他工作对比

- **对比六组多模态输入配置（6 核心任务 × 3 种子 × 30 次真机 rollout，Fig. 8）：** 在共享多视角 RGB 与关节本体输入基础上，跨任务汇总成功率依次为：无力无指尖位姿 `∅` **24%**、指尖局部系力 `R` **38%**、指尖位姿 `P` **44%**、`R+P` **55%**、腕坐标系力 `W` **58%**、腕系力+指尖位姿 `P+W` **83%**。全部六项任务中均有 `W > R` 且 `P+W > R+P`（双侧符号检验 `p = 0.031`），说明通过正运动学把指尖力统一到公共腕系，能消除随手指姿态变化的坐标变换负担（尤其在遮挡的埋藏挖掘 C1 任务中最明显）。
- **对比策略骨干 ACT vs Diffusion Policy（Table VIII，完整 `P+W` 输入）：** 在 A2、A3、B1 三项真机任务（各 30 次试验）中，ACT 分别取得 **28/30、25/30、21/30**，高于同输入条件下的 Diffusion Policy（**6/30、9/30、7/30**）；两者预测、执行时域和训练配置不相同，不能推论 ACT 普遍更强。此外 Table I–II 亦将本平台 62.5 N 峰值拔出力与功率密度同代表性多指灵巧手（Allegro、LEAP、Shadow 等）做了结构规格对照。

## 局限与风险

固定腕姿加线性滑台，研究聚焦手已进入作业区后的局部接触，未覆盖整臂定位和移动操作。任务材料、附着与颗粒介质仍有变化；三训练种子不能替代跨平台验证。

## 关联页面

- [Action Chunking（动作块输出）](../methods/action-chunking.md) — ACT 以统一腕系力觉及视觉状态生成短动作块，需对齐力变换、块时域和执行节拍。
- [Teleoperation（遥操作）](../tasks/teleoperation.md) — 双臂 leader–follower 采集是监督来源，需保留同步、标定与任务分布，区别于部署时的自主策略。

- [本期 29 篇具身论文选型地图](../overview/embodied-frontier-29-papers-2026-11-16.md)
- [ManiLadder：任务难度分层评测](./paper-maniladder-manipulation-benchmark.md)

## 参考来源

- [原论文核对归档](../../sources/papers/dexremo-2611-15981.md)
- [项目页开放状态](../../sources/sites/dexremo-2611-15981.md)
- [官方 R2 源码及许可](../../sources/repos/dexremo.md)

## 推荐继续阅读

- [arXiv HTML](https://arxiv.org/html/2611.15981v1)
- [论文 PDF](https://arxiv.org/pdf/2611.15981)
