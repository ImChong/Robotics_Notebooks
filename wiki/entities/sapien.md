---

type: entity
status: complete
title: SAPIEN (仿真引擎)
tags: [simulation, physics-engine, manipulation, sapien, ucsd]
original:
  - ../../sources/repos/sapien.md
sources:
  - ../../sources/repos/sapien.md
summary: "SAPIEN 是针对关节体交互与机器人操作设计的高性能仿真引擎，支持大规模 PartNet-Mobility 数据集，适用于细粒度操作任务。"
updated: 2026-11-18
related:
  - ./maniskill2.md
  - ./robogen.md
  - ../overview/sim-platforms-decade-technology-map.md
  - ./physx-omni.md
  - ./paper-physforge-physics-grounded-3d-assets.md
  - ./robotwin.md
---

# SAPIEN (仿真引擎)

**SAPIEN** 是 UCSD Su Lab 与合作团队维护的物理富足交互仿真引擎（专注于 PartNet-Mobility / URDF 等关节体仿真与视觉渲染），是目前具身智能研究中处理物体细粒度交互（如开门、拉抽屉）的主流选择。

## 一句话定义

**面向关节体物理交互与多机渲染的高性能仿真引擎，提供 Python/C++ 场景图、URDF 加载与 GPU 并行渲染接口，是 ManiSkill 与 RoboTwin 的底层仿真底座。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| API | Application Programming Interface | 应用程序编程接口 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| AI | Artificial Intelligence | 人工智能 |
| VLM | Vision-Language Model | 视觉-语言多模态理解模型，VLA 的上游 |

## 为什么重要？

在具身智能中，机器人需要学习如何与人类环境中的复杂物体交互。SAPIEN 的优势在于：
- **PartNet-Mobility 支持**：它是第一个大规模支持 PartNet-Mobility 数据集的引擎，该数据集包含了数千个具有真实物理关节的 3D 模型。
- **物理真实感**：相比传统的机器人仿真器，SAPIEN 在处理多体动力学和接触力学方面做了深度优化，特别适合操作（Manipulation）任务。
- **渲染与感知**：支持多机渲染，能够为训练提供高质量的视觉输入。

## 核心原理

- **场景与物理配置**：通过 `sapien.physx.set_scene_config(...)` 与 `sapien.Scene()` 构建统一场景，配置时间步长及 PhysX GPU/CPU 求解器。
- **资产与传感加载**：经 `scene.create_urdf_loader().load(...)` 导入机器人与 PartNet-Mobility 关节物体，挂载相机与光线条件。
- **渲染与上层扩展**：主循环以 `scene.step()` 与 `scene.update_render()` 推进物理与可视化，支撑 [ManiSkill2](./maniskill2.md) 与 [RoboTwin](./robotwin.md) 等上层基准。

## 工程实践

- 参考官方仓库示例 `python/py_package/example/load_urdf.py`，先初始化 `sapien.Scene()` 并设置 `set_timestep(1 / 125)` 与光照，再使用 `create_urdf_loader()` 载入机器人/物体。
- 需要大规模并行视觉训练时配合 Vulkan / SAPIEN GPU 并行接口与 `ManiSkill` 封装，注意校验关节限位及碰撞网格一致性。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant App as 应用脚本 (load_urdf.py)
  participant PhysX as sapien.physx
  participant Scene as sapien.Scene
  participant Loader as URDFLoader
  participant Viewer as sapien.utils.Viewer

  App->>PhysX: set_scene_config(gravity=[0,0,0])
  App->>Scene: sapien.Scene() + set_timestep(1/125)
  App->>Scene: 设置环境光、方向光与点光源并 create_viewer()
  App->>Loader: scene.create_urdf_loader() 设置 fix_root_link
  Loader->>Scene: load(filename, package_dir) 生成 Articulation 实体
  loop 仿真与渲染循环
    App->>Scene: scene.step() 推进 PhysX 物理步
    App->>Scene: scene.update_render() 同步渲染场景
    App->>Viewer: viewer.render() 输出相机/窗口帧
  end
```

> 源码依据：[`haosulab/SAPIEN@788fd0af`](https://github.com/haosulab/SAPIEN/tree/788fd0af) `readme.md`、`python/py_package/core/__init__.py` 与 `python/py_package/example/load_urdf.py`（来源归档见 [`sources/repos/sapien.md`](../../sources/repos/sapien.md)）。

## 局限与风险

- **渲染与碰撞调参成本：** 大规模并行相机渲染依赖 Vulkan 驱动栈；导入第三方生成网格时须单独检查碰撞凸分解与关节摩擦阻尼。
- **非纯真机中间件：** 本身侧重仿真与感知生成，部署真机控制时需配合硬件驱动及控制器栈。

## 关联页面

- [ManiSkill2](./maniskill2.md) — 基于 SAPIEN 构建的代表性操作基准与并行训练环境
- [RoboTwin](./robotwin.md) — 基于 SAPIEN 开展双臂数据合成的仿真基准
- [PhysX-Omni](./physx-omni.md) · [PhysForge](./paper-physforge-physics-grounded-3d-assets.md) — 关节/可变形仿真资产生成与 PartNet-Mobility / SAPIEN 对齐
- [MuJoCo](./mujoco.md) · [Isaac Gym / Isaac Lab](./isaac-gym-isaac-lab.md) · [Genesis](./genesis-sim.md) — 主流物理仿真引擎对比
- [近十年仿真平台技术地图](../overview/sim-platforms-decade-technology-map.md) · [Manipulation](../tasks/manipulation.md) · [Grasp Pose Estimation](../methods/grasp-pose-estimation.md)

## 参考来源
- [SAPIEN 官方仓库归档](../../sources/repos/sapien.md)
- [Embodied-AI-Guide](../../sources/repos/embodied-ai-guide.md)
- [SAPIEN Project Page](https://sapien.ucsd.edu/)
- [sources/papers/physforge_arxiv_2605_05163.md](../../sources/papers/physforge_arxiv_2605_05163.md) — PhysForge：VLM 物理蓝图 + KineVoxel 扩散合成关节资产，PhysDB 物理标注与 SAPIEN 等仿真平台互链
- [sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md](../../sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md) — PhysX-Omni：统一 sim-ready 物理 3D 生成；代码致谢 PartNet-mobility / SAPIEN 生态

## 推荐继续阅读

- [haosulab/SAPIEN（GitHub）](https://github.com/haosulab/SAPIEN)
- [SAPIEN 官网](https://sapien.ucsd.edu/)
