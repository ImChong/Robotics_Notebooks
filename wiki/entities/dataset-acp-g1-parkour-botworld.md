---
type: entity
project_id: botworld-acp-g1-parkour-dataset
status: complete
updated: 2026-12-15
tags: [dataset, humanoid, unitree-g1, contact]
summary: "BotWorld 发布的 G1 跑酷动作、地形与接触数据，133 分钟、863 条动作、815 个地形。"
sources:
  - ../../sources/sites/botworld-acp-g1-parkour-dataset.md
original:
  - ../../sources/sites/botworld-acp-g1-parkour-dataset.md
related:
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../methods/whole-body-motion-tracking.md
  - ./instinctmj-acp-supermimic.md
---

# ACP G1 跑酷动作数据集 | BotWorld Unitree G1 Parkour Dataset

## 一句话定义

面向 G1 接触条件跟踪的动作数据包，把逐帧位姿、身体接触和对应地形关联起来。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| NPZ | NumPy Zipped Archive | 存放动作数组和旁路接触标签 |
| DoF | Degrees of Freedom | 自由度 |

## 为什么重要

地形动作不只是关节轨迹：有动作对应的碰撞几何和接触段，才能检查脚、手或膝盖是否在预期地点接触地形。

## 核心原理

| 维度 | 发布页核对 |
|---|---|
| 规模 | 133 分钟、863 条动作、815 个地形、50 Hz |
| 模态 | 根位姿、23 个关节角、九个身体部位逐帧接触；地形含网格和 MuJoCo 碰撞基本体 |
| 许可证 | 平台标注 CC0-1.0，但 README 明示对外再分发许可待确认；不要仅凭标签再分发 |
| 重定向就绪度 | 已配 23 DoF G1 XML；换机体或关节顺序仍需验证映射 |

动作采用米、弧度、Z 向上和 wxyz 四元数。按发布说明拼接根位置、根四元数和关节向量可得到 30 列 qpos；九个部位的接触点和法向只在接触标志为真时有效。

```mermaid
flowchart LR
  M["动作索引与 terrain_id"] --> T["地形网格与碰撞体"]
  M --> Q["动作 NPZ 与接触旁文件"]
  T --> V["按同一坐标系核对回放"]
  Q --> V
```

## 工程实践

接入前先检查一条动作的帧数、关节顺序和接触掩码，再核对其地形对应关系。README 列出的来源包括 AME2、PartyMimic、RoboParty、BONES-SEED 和 Motion Decode；这不是全量独立采集，也不是 ACP 原论文的 13.2 分钟示范。

## 局限与风险

只核对了发布页，未下载或运行；未确认逐帧深度图是否随包提供。网页许可与说明有冲突，商用或对外再分发前先核实上游授权。

## 关联页面

- [ACP + SuperMimic 社区实现](instinctmj-acp-supermimic.md)
- [楼梯与障碍感知运动](../tasks/stair-obstacle-perceptive-locomotion.md)
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)

## 参考来源

- [发布记录](../../sources/sites/botworld-acp-g1-parkour-dataset.md)

## 推荐继续阅读

- [BotWorld 数据详情](https://botworld.enkeebot.com/asset/94201b8e-0cba-4bfb-86d0-95f1a5c3f291)
