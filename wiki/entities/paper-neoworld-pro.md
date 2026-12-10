---
type: entity
project_id: neoworld-pro
arxiv: "2608.24212"
project: https://neoworldproject.github.io/neoworld-pro-website/
code: https://github.com/NeoWorldProject/NeoWorld-Pro
tags: [paper, sjtu, hust, simulation]
status: complete
updated: 2026-11-30
summary: "单张 RGB 生成可执行的 Blender、URDF 和 USD 场景；对单体关节与场景布局分层做 Isaac Sim 物理反馈。"
original:
  - ../../sources/papers/neoworld_pro_arxiv_2608_24212.md
sources:
  - ../../sources/papers/neoworld_pro_arxiv_2608_24212.md
  - ../../sources/repos/neoworld-pro.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ./paper-neoworld-3.md
  - ../tasks/manipulation.md
  - ./dataset-neoworld-10k.md
---

# NeoWorld-Pro：单图构建可交互仿真场景 | Programming Interactive Scenes from Monocular Images

## 一句话定义

NeoWorld-Pro 把单张 RGB 的场景理解写成 Blender 几何和关节程序，用 Isaac Sim 反馈修复单体物理参数及场景相对布局。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| USD | Universal Scene Description | 场景及物理数据的交换表示 |
| URDF | Unified Robot Description Format | 刚体、碰撞和关节描述 |
| CEM | Cross-Entropy Method | 从较好候选更新采样分布 |
| RGB-D | Red, Green, Blue and Depth | 颜色与深度的观测 |

## 为什么重要

[仿真场景生成](../methods/robot-simulation-scene-generation.md)不仅要像照片，还要能在[操作任务](../tasks/manipulation.md)里承重、有正确的支撑关系并允许预期关节动作。单图看不到的内部结构是生成假设，不是已测得的几何。

## 核心原理与方法

1. 解析图像，产出物体裁剪、包围框与支撑树，生成可执行 Blender 和 URDF。
2. 单体在 Isaac Sim 做静置及关节驱动试验；用碰撞、轨迹和图像反馈修订摩擦、阻尼、拓扑或关节设置。
3. 把独立对象装进 USD，针对有限组对象采样平移、偏航和比例；CEM 结合穿透、稳定度及图像关系选布局。

```mermaid
flowchart LR
  A["单张 RGB"] --> B["场景解析与支撑树"]
  B --> C["Blender 程序与 URDF"]
  C --> D["单物体物理核验"]
  D -->|反馈| C
  D --> E["USD 组装"]
  E --> F["CEM 布局细化"]
```

## 工程实践

作者测试环境为 Linux、Python 3.13、Blender 4.1.1、Isaac Sim 5.1.0；需另配模型 API、GPU、编译器与媒体工具。先检查各阶段交接产物，再检查终态测量与接受状态，不以“能交付文件”替代通过物理检查。

## 源码运行时序图

以下时序核对固定提交 [`NeoWorldProject/NeoWorld-Pro`](https://github.com/NeoWorldProject/NeoWorld-Pro)（`990e8b10`）的入口与主调度，未运行：

```mermaid
sequenceDiagram
  participant U as run_scene.py
  participant P as scene_pipeline.py
  participant L as generate_scene_layout
  participant O as generate_urdf_batch
  participant C as scene_refinement.cli
  U->>P: run 或 resume
  P->>L: 输出布局和对象裁剪
  P->>O: 单体生成和仿真细化
  O-->>P: 返回资产清单与验收记录
  P->>C: 场景合成和 CEM
  C-->>P: 返回场景交付记录
```

## 实验与评测

论文 v3 表 1 匹配 216/245 个参考关节（漏检率 11.83%），Articraft 为 190/245。表 2 的所建仿真场景协议中，报告场景/部件穿透率 0%、场景/物体稳定率 100%。表 3 消融的 success 由开放环 44.05% 到完整 92.85%，按文中设定理解。试管放置在 Isaac Sim 展示，不是真机迁移。

## 对比

[NeoWorld-3](./paper-neoworld-3.md) 强调多视角、共享参数、场景程序树和另行验证的双臂真机；Pro 的单图假设与 Isaac 仿真反馈不能替代该验证链。

## 局限

刚体与关节化、准静态场景较适合；布料、流体和密集布局不属于已验证范围。固定版本可读实现未见根许可证；未运行源码或推断复现结果。

## 结论

- 导出的 URDF 与 USD 是对重建假设的可执行表示。
- 单体能动和场景布局稳定是两层不同验收。
- 仿真插管和真机任务不可混算。

## 关联页面

- [仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [NeoWorld-3](./paper-neoworld-3.md)
- [机器人操作](../tasks/manipulation.md)
- [NeoWorld-10K](./dataset-neoworld-10k.md)

## 参考来源

- [一手资料：neoworld_pro_arxiv_2608_24212](../../sources/papers/neoworld_pro_arxiv_2608_24212.md)
- [一手资料：neoworld-pro](../../sources/repos/neoworld-pro.md)

## 推荐继续阅读

先看 [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)，再按任务检查比例、关节、接触和仿真器的可移植性。
