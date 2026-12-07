---

type: entity
tags: [platform, assets, urdf, simulation, embodied-ai, web, nvidia]
status: complete
updated: 2026-12-07
related:
  - ./urdf-studio.md
  - ./botlab-motioncanvas.md
  - ./step2urdf.md
  - ./motrix.md
  - ./robot-viewer.md
  - ../concepts/sim2real.md
  - ../overview/robot-training-stack-layers-technology-map.md
sources:
  - ../../sources/sites/botworld.md
  - ../../sources/repos/agibotworldchallengeicra2026-worldmodelbaseline.md
  - ../../sources/repos/lingbot-world.md
  - ../../sources/repos/abot-world.md
  - ../../sources/repos/botworld.md
  - ../../sources/repos/botworld_lingbotworld20.md
  - ../../sources/repos/botworld_lingbotworld10.md
  - ../../sources/repos/botworld_abotworld.md
summary: "BotWorld 是 EnkeeBot 运营的具身智能资产社区：在广场发现、审核发布与下载机器人模型与数据资产，并聚合 URDF Studio、Motion Studio、BotLab 及 step2urdf、Motrix 等生态工具。"
original:
  - ../../sources/sites/botworld.md
---

# BotWorld（机器人资产平台）

## 一句话定义

**BotWorld**（<https://botworld.enkeebot.com/>）是 **EnkeeBot** 运营的 **机器人资产社区与分发平台**：把 **URDF/MJCF/SDF 等模型**、**动捕/遥操/VLA/RL 轨迹等数据资产** 以及 **技能、场景、案例** 组织成可检索广场，支持 **上传—审核—发布—下载—导入工作区** 闭环；并作为 **URDF Studio、Motion Studio、BotLab** 的统一 Web 入口，串联 [step2urdf](./step2urdf.md)、[Motrix](./motrix.md) Viewer、[BridgeDP Engine](https://engine.bridgedp.com/) 等周边工具。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| URDF | Unified Robot Description Format | ROS 生态统一的机器人连杆/关节描述格式 |
| MJCF | MuJoCo XML Format | MuJoCo 模型与场景描述格式 |
| SDF | Simulation Description Format | Gazebo/仿真器常用场景描述格式 |
| VLA | Vision-Language-Action | 视觉–语言–动作多模态策略/数据范式 |
| RL | Reinforcement Learning | 通过与环境交互学习控制策略的范式 |
| SSO | Single Sign-On | 单点登录；平台支持 D-Robotics 账号体系 |

## 为什么重要

- **资产层缺口：** 机器人研究与工程长期缺的不是「又一个仿真器」，而是 **可发现、可版本化、可复用的模型与数据包**。BotWorld 把 GitHub 式分散仓库压缩成 **带 README、缩略图、分类标签与审核状态** 的广场形态。
- **工具链聚合：** 同一域名下挂 **建模（URDF Studio）→ 动作编辑（Motion Studio）→ 轻量仿真（BotLab）→ 真机 OMO（开发中）**，降低「找工具比找资产还难」的摩擦。
- **中英双语与本土生态：** 广场分类覆盖 **宇树、智元、云深处、傅里叶** 等国内整机/零部件品牌合集，并内置 **URDF Studio 中文教程** 与 **BotPilot** 审核助手，面向国内具身智能开发者社区。

## 核心原理

### 1. 资产广场（Asset / Data Gallery）

| 资产大类 | 典型内容 |
|----------|----------|
| 机器人本体 / 末端 / 传感器 / 执行器 / 环境物体 | URDF、MJCF、SDF、XACRO、USD 包 |
| 数据资产 | 动捕、重定向、遥操、VLA、RL 轨迹（BVH、CSV、NPZ、JSON 等） |

用户可 **收藏、点赞、下载 Asset Bundle**；详情页提供 **规格摘要、推荐用法、关联合集** 与 **Import to Workspace**（一键打开对应 Studio）。

### 2. 工作区应用

| 应用 | 定位 |
|------|------|
| **[URDF Studio](./urdf-studio.md)** | Web 机器人设计/组装/BOM；内置 AI 审阅、AI 对话、碰撞体优化 |
| **Motion Studio** | 动作预览、编辑、调试与复用；挂载轨迹跟踪、轨迹编辑、BridgeDP 等插件 |
| **[BotLab / MotionCanvas](./botlab-motioncanvas.md)** | 浏览器内资产加载、轻量仿真与策略调试 Runtime |
| **OMO（Onboard Magic OS）** | 真机固件烧录、遥测与调试（前端标注开发中） |

### 3. 上传与治理

- 登录（含 **D-Robotics SSO**）后可上传；生命周期：**草稿 → 待审核 → 已发布**。
- **BotPilot** AI 辅助审核；人工审核未通过可退回草稿。
- 单用户 **草稿 + 待审 + 下架** 资产数上限 **5**（平台前端配额文案）。

### 流程总览

```mermaid
flowchart LR
  subgraph DISCOVER["发现"]
    G[Asset / Data Gallery]
  end
  subgraph CONSUME["消费"]
    D[下载 Asset Bundle]
    I[Import to Workspace]
  end
  subgraph PRODUCE["生产"]
    U[URDF Studio 建模]
    M[Motion Studio 编辑]
    B[BotLab 仿真验证]
  end
  subgraph PUBLISH["发布"]
    UP[上传 + README]
    BP[BotPilot / 人工审核]
    PUB[广场发布]
  end
  G --> D
  G --> I
  I --> U
  I --> M
  I --> B
  U --> UP
  M --> UP
  UP --> BP --> PUB --> G
```

## 插件中心（生态外延）

广场 **Plugin Center** 把常用工具挂到对应 Studio，避免用户在各子域名间跳转：

- **建模侧（URDF Studio 内置）：** AI Inspection、AI Conversation、Collision Optimizer
- **动作侧（Motion Studio）：** [Motion Tracking](https://motion-tracking.axell.top/)、[Trajectory Editing](https://motion-editor.cyoahs.dev/)、[BridgeDP Engine](https://engine.bridgedp.com/)
- **仿真/云开发侧（BotLab）：** [RoboGo](https://robogo.d-robotics.cc/)、[Motrix Viewer](https://motrix.motphys.com/)
- **CAD 导入：** [step2urdf.top](./step2urdf.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as infer.sh
  participant B as 输入与模型参数
  participant C as EVAC infer_all
  participant D as 输出目录
  A->>B: 指定视频输入、模型权重与配置
  A->>C: 传入配置及预测帧数
  C->>D: 按参数指定的目录输出结果
```

以 BotWorld 关联的具身挑战赛公开基线为例，当前主仓以 EVAC 子模块链接外部模型。图止于脚本的输入输出约定，当前脚本 n_pred 与 n_pre 的拼写需在复现时核对。

> 核对依据（2026-12-07）：[`AgibotTech/AgiBotWorldChallengeICRA2026-WorldModelBaseline@04da022d`](https://github.com/AgibotTech/AgiBotWorldChallengeICRA2026-WorldModelBaseline/tree/04da022d5a20340461571deb9daee3dd3366c4ac) 的 [`README.md`](https://github.com/AgibotTech/AgiBotWorldChallengeICRA2026-WorldModelBaseline/blob/04da022d5a20340461571deb9daee3dd3366c4ac/README.md)、[`scripts/infer.sh`](https://github.com/AgibotTech/AgiBotWorldChallengeICRA2026-WorldModelBaseline/blob/04da022d5a20340461571deb9daee3dd3366c4ac/scripts/infer.sh)。

## 常见误区或局限

- **不是训练框架替代品：** BotLab 分区侧重 **已有资产 + 轻量仿真/调试**；大规模 RL 仍应回到 [Isaac Lab](./isaac-gym-isaac-lab.md)、[mjlab](./mjlab.md) 等训练栈。
- **与 Qwen-RobotWorld 无关：** 检索「RobotWorld」时需区分 **本资产平台** 与通义 **[Qwen-RobotWorld](./qwen-robot-world.md)** 具身世界模型。
- **审核与配额：** 公开发布需过审；免费档资产槽位有限，重度贡献者应预期 **草稿管理成本**。
- **OMO 仍在建设：** 真机固件链路前端标注 **Under Development**，不宜当作成熟 Fleet 平台引用。

## 工程实践

运行基线前核对数据格式、检查点和世界模型配置，隔离训练数据与评估视频。

## 关联页面

- [URDF-Studio](./urdf-studio.md) — BotWorld 内置核心建模工作站
- [BotLab / MotionCanvas](./botlab-motioncanvas.md) — 浏览器策略–仿真编排，对应 BotWorld BotLab 分区
- [step2urdf](./step2urdf.md) — 插件中心 STEP→URDF 工具
- [Motrix](./motrix.md) — 插件中心 Web 仿真 Viewer
- [Robot Viewer](./robot-viewer.md) — 另一类多格式 Web 检视器，可与广场资产下载后对照使用
- [Sim2Real](../concepts/sim2real.md) — 标准化资产包是 sim2real 数据与模型治理的上游
- [训练栈分层地图](../overview/robot-training-stack-layers-technology-map.md) — 资产平台在「数据/模型层」的定位
- [Robot Model Description and Asset Integration · 机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：对照平台托管的 URDF、MJCF 与 SDF 机器人模型描述及仿真接入规范。
- [机器人学习数据管线 · Robot Learning Data Pipelines](../methods/robot-learning-data-pipelines.md)：参考广场中动捕、遥操作与 VLA/RL 数据资产的标准化整理及复用管线。

## 推荐继续阅读

- [URDF Studio GitHub](https://github.com/OpenLegged/URDF-Studio) — 建模工作站源码与 `@urdf-studio/react-robot-canvas`
- [地瓜机器人开发者社区](https://www.d-robotics.cc/) — BotWorld 登录与 RoboGo 云开发同一品牌脉络
- [URDD（Beyond URDF）](./paper-urdd-universal-robot-description-directory.md) — URDF 派生模块目录化思路，与广场「可复用资产包」互补

## 参考来源

- [ABot-World 源码归档](../../sources/repos/botworld_abotworld.md)（<https://github.com/amap-cvlab/ABot-World>）

- [LingBot-World 1.0 源码归档](../../sources/repos/botworld_lingbotworld10.md)（<https://github.com/Robbyant/LingBot-World>）

- [LingBot-World 2.0 源码归档](../../sources/repos/botworld_lingbotworld20.md)（<https://github.com/Robbyant/LingBot-World>）

- [AgiBotWorldChallengeICRA2026-WorldModelBaseline 源码归档](../../sources/repos/botworld.md)（<https://github.com/AgibotTech/AgiBotWorldChallengeICRA2026-WorldModelBaseline>）

- [ABot-World 源码归档](../../sources/repos/abot-world.md)（<https://github.com/amap-cvlab/ABot-World>）

- [LingBot-World 2.0 源码归档](../../sources/repos/lingbot-world.md)（<https://github.com/Robbyant/LingBot-World>）

- [AgiBotWorldChallengeICRA2026-WorldModelBaseline 源码归档](../../sources/repos/agibotworldchallengeicra2026-worldmodelbaseline.md)（<https://github.com/AgibotTech/AgiBotWorldChallengeICRA2026-WorldModelBaseline>）

- [BotWorld 站点归档](../../sources/sites/botworld.md)
- [BotWorld 平台](https://botworld.enkeebot.com/)
- [URDF Studio GitHub](https://github.com/OpenLegged/URDF-Studio)
