---
type: entity
project_id: neoworld-10k
project: https://huggingface.co/datasets/Doxi-AI/NeoWorld-10K
tags: [dataset, simulation, 3d, robotics]
status: complete
updated: 2026-11-30
summary: "Doxi AI 的关节化仿真资产库；公开 v0.1 清单有 1,324 个实例和 632 个叶类，物性为估计，采用 CC BY 4.0。"
original: ../../sources/datasets/neoworld-10k.md
sources:
  - ../../sources/datasets/neoworld-10k.md
  - ../../sources/papers/neoworld_3_arxiv_2610_27690.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ./paper-neoworld-3.md
  - ../tasks/manipulation.md
---

# NeoWorld-10K：可编辑关节化仿真资产 | Simulation-Ready Articulated Assets

## 一句话定义

NeoWorld-10K 以物体为单位分发几何、外观、关节和估计物性，帮助把虚拟物体用于碰撞、关节驱动和操作场景。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| USD | Universal Scene Description | 场景及物理数据的交换表示 |
| URDF | Unified Robot Description Format | 刚体、碰撞和关节描述 |
| CEM | Cross-Entropy Method | 从较好候选更新采样分布 |
| RGB-D | Red, Green, Blue and Depth | 颜色与深度的观测 |

## 为什么重要

让[仿真场景生成](../methods/robot-simulation-scene-generation.md)和[机器人操作](../tasks/manipulation.md)共享可编辑、有部件结构的资产，比单个静态展示网格更容易检查和替换参数。

## 核心原理

由分类规范生成参考图加三张互补视图，经 [NeoWorld-3](./paper-neoworld-3.md) 重建及几何、人审和仿真质检；包括关节范围检查、跌落、斜面和摇晃试验。

```mermaid
flowchart LR
  A["分类和多视角参考"] --> B["程序与关节化重建"]
  B --> C["几何、人审与试验"]
  C --> D["清单与可移植资产"]
```

## 源码运行时序图

**不适用**：本节点记录数据集本体规格、采集传感器配置、标注格式与使用许可，未伴随需独立编排的官方可运行策略/仿真源码实现（若含第三方引用工具链亦不冒充数据集本体源码）。

## 工程实践

| 维度 | 实测或发行说明 |
|---|---|
| 规模 | 设计规模 10,000；v0.1 清单实数 1,324 个独立实例，632 叶类、19 领域，无官方 train/test 划分 |
| 模态与格式 | GLB、USDZ、URDF 1.2、Blender 与 Python 源，JSON 标注和物性、PNG 预览、凸碰撞网格 |
| 许可证 | 数据卡标注 CC BY 4.0；使用时保留归属，不据此外推到 Studio 或 Pro |
| 重定向就绪度 | 提供物体 link/joint，不是人或机器人轨迹；不能直接用于动作重定向，应单独配机器人控制与碰撞模型 |

先核对注释 Z-up、GLB Y-up 与 URDF 参考零位，保留 URDF 的相对资源目录。驱动、mimic 和接触参数需读入器支持；个别资产无关节，且 `joint_count` 含固定关节。

## 局限

`physics.json` 的质量、惯量、摩擦等不是实物测量；仿真质检不背书真实动力学。仅核对清单与两站发行元数据，未逐一下载或运行 1,324 个资产。划分评测时按对象族或设计来源控制泄漏。

## 关联页面

- [仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [NeoWorld-3](./paper-neoworld-3.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [一手资料：neoworld-10k](../../sources/datasets/neoworld-10k.md)
- [一手资料：neoworld_3_arxiv_2610_27690](../../sources/papers/neoworld_3_arxiv_2610_27690.md)

## 推荐继续阅读

先看 [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)，再按任务检查比例、关节、接触和仿真器的可移植性。
