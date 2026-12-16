---
type: entity
project_id: esenv-2k-dataset
title_en: "ESEnv-2k: Scaling Room-level Simulated Environments via Text-to-Simulation"
project: https://embodiedsmith.github.io/esenv-2k/
tags: [dataset, simulation, scene-generation, isaac-sim, usd]
status: complete
updated: 2026-12-17
original:
  - ../../sources/datasets/esenv-2k.md
sources:
  - ../../sources/datasets/esenv-2k.md
related:
  - ./paper-agentic-2610-07969.md
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/robot-learning-data-pipelines.md
  - ../../roadmap/depth-embodied-data.md
summary: "EmbodiedSmith 的房间级 Text-to-Sim 场景发布；固定版本首批 20 类、200 个 USDZ，浏览器 GLB 预览与 Isaac Sim 物理环境不是同一个产物。"
---

# ESEnv-2k：机器人用房间级文本生成仿真环境集

*ESEnv-2k: Scaling Room-level Simulated Environments via Text-to-Simulation*

## 一句话定义

ESEnv-2k 是 EmbodiedSmith 从文本生成的房间环境集，**首批实际发布 200 个 USDZ 场景，不是完整 2,000 个**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| USDZ | Universal Scene Description ZIP archive | 可用于 Isaac Sim 的场景包 |
| GLB | Binary glTF | 网页几何预览，不包含 Isaac Sim 的可执行物理场景 |
| IK | Inverse Kinematics | 检查目标构型能否到达任务物体 |
| MDL | Material Definition Language | 数据卡注明的 Isaac Sim 材质依赖 |

## 为什么重要

目标是让同一种房间有多种布置和资产变体，支持在固定任务下单独检查场景泛化。它从文本合成，不是现实房间的重建；有可加载的场景，也不代表有完整的机器人轨迹、任务奖励或现成评测协议。

## 核心信息

| 维度 | 核查结果 |
|---|---|
| 发布规模 | 总规划 200 类 × 10；2026-12-15 首发 20 类 × 10。固定版索引 200 行与仓库的 200 个 USDZ 文件路径完全对应 |
| 模态 | 房间 USDZ、图像、4 段走查视频、CSV 索引；项目页另有 GLB 预览 |
| 许可证 | 发布 Hub 标注待公布，数据卡未核实明确许可；可访问不等于获准商用、再分发 |
| 重定向就绪度 | 场景资产不是成套动作示范；机器人适配、任务与控制需要单独配置 |
| 入口 | [交互 Demo](https://embodiedsmith.github.io/esenv-2k/) · [数据集](https://huggingface.co/datasets/ES-Lab/ESEnv-2k) · [发布 Hub](https://github.com/EmbodiedSmith/embodiedsmith-project) |

## 核心原理

依官方项目页，先按文本与目标机器人规划房间功能区域，再检索或生成对象资产，给刚体与铰接部件构建碰撞结构，经 CuRobo 可达性检查及 Isaac Sim/PhysX 稳定性步骤后打包。官方页面所述重力稳定性检查为 120 Hz、360 步，这是生成侧物理验收设置，不是控制器频率。

```mermaid
flowchart LR
  T["房间描述与目标机器人"] --> L["布局搜索和物体选型"]
  L --> C["碰撞体、关节与候选抓取"]
  C --> Q["可达性与物理稳定性核验"]
  Q --> U["USDZ 场景包和索引"]
  U --> S["Isaac Sim 加载后验证任务"]
  Q --> P["网页 GLB 与视频预览"]
```

## 源码运行时序图

依据作者项目页内联查看器源码核对的是**网页预览**，不是未发布的场景生成器：

```mermaid
sequenceDiagram
  autonumber
  participant B as 房间选择按钮
  participant V as pick 与房间缓存
  participant A as 静态 GLB
  participant G as GLTFLoader 与 MeshoptDecoder
  participant R as Three.js 场景
  B->>V: 选择房间
  V->>A: 从缓存或请求低分辨率 GLB
  A-->>G: 解析几何与纹理
  G-->>R: 确认仍选中后显示房间
  opt 设备支持且仍停留本房间
    V->>A: 请求高分辨率 GLB
    G-->>R: 用高分辨率模型替换预览
  end
```

## 工程实践

- 首次只取一个房间变体。索引示例 `envs/01_kitchen_dining/01_kitchen_dining_v01.usdz` 标记 266,923,806 字节，全部 USDZ 据索引约 40.65 GB。固定数据 revision 并以该文件的 SHA-256 校验。
- 数据卡引导在 Isaac Sim 打开 USDZ 后进入 Play；先验收尺度、碰撞与铰接，再加机器人、控制接口和任务成功判据。跨布局泛化按环境类型或组拆分，别把同一房间的近重复变体随机分到训练和测试。
- 本次比对索引与远端清单，未下载场景包、运行 Isaac Sim 或验证真机迁移。

## 局限与风险

- 项目名中的 2k 是总体目标规模。发布 Hub 仍将余下环境和数据生成代码列为待发布。
- 官网可旋转 GLB 与预录视频能查布局和外观，不证明当前下载包能执行任意机器人任务。
- 发布页称做过物理和可达性验证，但需按自己所选机器人、任务、控制栈重新验收。

## 关联页面

- [EmbodiedSmith 原论文与生成框架](./paper-agentic-2610-07969.md)
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)
- [具身数据纵深路线](../../roadmap/depth-embodied-data.md)

## 参考来源

- [官网、数据卡、索引与源码核对归档](../../sources/datasets/esenv-2k.md)

## 推荐继续阅读

- [作者发布 Hub](https://github.com/EmbodiedSmith/embodiedsmith-project)
- [EmbodiedSmith arXiv v1](https://arxiv.org/abs/2610.07969v1)
