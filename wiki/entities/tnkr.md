---

type: entity
status: complete
title: Tnkr
tags: [platform, open-source, collaboration, documentation, hardware-software-codata, linux-foundation]
summary: "Tnkr 是面向开源机器人项目的协作平台：把硬件 CAD、电气布线、软件版本、部署与数据/模型收进同一项目仓库，并内置 AI 工程助手 Leonardo。"
updated: 2026-12-07
related:
  - ./lerobot.md
  - ./urdf-studio.md
  - ./open-duck-mini.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/tnkr.md
  - ../../sources/sites/tnkr-open-duck-mini-v2.md
original:
  - ../../sources/repos/tnkr.md
---

# Tnkr

## 一句话定义

**Tnkr**（[tnkr.ai](https://tnkr.ai/)）公开定位为 **「robotics 的 GitHub」**：把机器人项目里长期分散的 **机械设计、电气接线、控制软件、现场部署与运行数据** 放进**可分享、可 fork、可贡献**的单一项目空间，而不是让知识碎在 CAD 云盘、代码仓、网盘和聊天里。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CAD | Computer-Aided Design | 计算机辅助设计，硬件结构建模 |
| AI | Artificial Intelligence | 人工智能 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| BOM | Bill of Materials | 物料清单，硬件零部件列表 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| MJCF | MuJoCo XML Format | MuJoCo 的模型与场景描述格式 |
| API | Application Programming Interface | 应用程序编程接口 |

## 为什么重要？

机器人研发是**跨学科流水线**，但工具链默认按学科切开：

- 机械在 **Onshape / SolidWorks**；
- 控制在 **GitHub**；
- 实验记录与 BOM 在 **Notion / 表格 / 邮件**；
- 数据集与模型又在 **独立训练栈**（如 [LeRobot](./lerobot.md) Hub）。

结果是：**复现成本高**、接线与装配细节难传承、fork 后难以把「改硬件」和「改策略」绑在同一条版本线上。Tnkr 试图用 **项目级仓库 + 贡献指南 + 数据回传** 把「造整机 → 跑起来 → 改进模型」收成闭环，服务开源人形、四足等项目的 **rebuild / remix** 社区。

## 核心机制

| 模块 | 作用 |
|------|------|
| **工具接入** | 连接既有 **GitHub**、**Onshape**（叙事亦提及 SolidWorks 等 CAD 生态） |
| **装配与电气文档** | 从 CAD 生成分步装配；在说明/模型上标注 **线束与元件** |
| **软件溯源** | 跟踪提交、在平台内浏览关联代码 |
| **仿真与部署** | 生成/关联仿真资产，连接 **在线部署** 做采集与分析（具体后端以官方为准） |
| **Leonardo** | 结合 **POV 视频、CAD、代码** 生成文档、建议改进、辅助排障 |
| **社区数据飞轮** | 发布贡献规范，允许他人重建项目并 **回传运行数据** 改进策略/模型 |

## 流程总览

以下主干对应官方 launch 叙事（[发布视频摘录](../../sources/blogs/tnkr_launch_youtube_nlv.md)），细节以产品文档为准：

```mermaid
flowchart LR
  subgraph ingest_tools["已有工具"]
    GH[GitHub 代码]
    CAD[Onshape / CAD]
  end
  subgraph tnkr_repo["Tnkr 项目仓库"]
    ASM[装配说明 + 标注]
    WIR[电气 / 线束文档]
    SW[软件版本与浏览]
    SIM[仿真资产]
    DEP[在线部署]
    DATA[运行数据回传]
  end
  subgraph ai["Leonardo"]
    DOC[文档生成 / 排障]
  end
  GH --> tnkr_repo
  CAD --> ASM
  ASM --> WIR
  GH --> SW
  ASM --> SIM
  SW --> DEP
  DEP --> DATA
  DATA --> SW
  POV[POV 装配视频] --> DOC
  CAD --> DOC
  GH --> DOC
  DOC --> ASM
```

## 源码运行时序图

**不适用（平台自身的源码运行图）**。已重新访问平台文档、Studio 0.5.3 安装/采集说明以及 Open Duck Mini V2 开放项目指南。Studio 有安装和运行入口，但未找到平台与 Leonardo 的公开实现；Open Duck Mini Runtime 属于示例项目，见 [独立源码节点](./open-duck-mini-runtime.md)，不能拿它替代平台运行图。

**采集前先查可见性：** 官方 0.5.3 说明写明当前录制流程会自动上传公开视频，设备验证会公开 Agent 资料。本机启动浏览器界面不等于离线存储。

> 核对依据（2026-12-07）：<https://tnkr.ai/>、<https://tnkr.ai/open-duck-mini/open-duck-mini-v2>。

## 常见误区或局限

- **不是 LeRobot 替代品：** [LeRobot](./lerobot.md) 强在 **策略库、数据集格式与 Hugging Face 生态**；Tnkr 强在 **整机项目文档与多学科版本化**。二者可并存（代码仍在 GitHub，训练数据仍可导出到常见格式）。
- **不是 URDF 专业编辑器：** [URDF-Studio](./urdf-studio.md) 面向 **URDF/MJCF/USD 编辑与 BOM**；Tnkr 更偏 **CAD 驱动的装配/协作叙事**，仿真描述文件如何导出需查官方能力。
- **公开信息仍在快速迭代：** 仿真后端、支持机种、模型部署 API 等应以 [官网](https://tnkr.ai/) 与频道更新为准；第三方科技媒体报道可能存在营销夸大，本站仅作线索。

## 与其他页面的关系

- **数据与训练栈：** [LeRobot](./lerobot.md)、[imitation-learning](../methods/imitation-learning.md)、[sim2real](../concepts/sim2real.md) — 策略与 Sim2Real 方法论；Tnkr 侧重 **项目级复现与贡献闭环**。
- **设计与分析工具：** [URDF-Studio](./urdf-studio.md)、[robot-explorer](./robot-explorer.md)、[robot-viewer](./robot-viewer.md) — 描述文件编辑与运动学分析；可与 Tnkr 的 CAD/装配流上下游配合。
- **开源整机索引：** [humanoid-robot](./humanoid-robot.md)、[机器人开源宝库（微信策展第01期）](../overview/robot-open-source-wechat-issue01-curator.md) — 发现可 fork 的开源平台后，可用 Tnkr 类工具降低「只拿到 CAD 却装不起来」的摩擦（需项目方主动发布）。
- [Robot Model Description and Asset Integration · 机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：了解 Tnkr 如何把 CAD 装配、电气线束文档与仿真模型资产纳入同一项目空间，降低机器人硬件与模型复现门槛。

## 范例项目：Open Duck Mini V2

[Tnkr Open Duck Mini V2](https://tnkr.ai/open-duck-mini/open-duck-mini-v2) 是当前库内**文档最完整**的 Tnkr 整机范例：把 v2 复现拆成 **Hardware（Print → BOM → Assembly → Wiring）** 与 **Software（Runtime → Deploy → Train）**，并开放 **Files（STL）** 与 **Pull Requests**。

| Tnkr 能力 | 在 Open Duck v2 上的体现 |
|-----------|---------------------------|
| 分步装配 | 交互式 Assembly Instructions（Configure Motors 前置） |
| 电气文档 | Electronics & Wiring + Servo Connection Map |
| 软件溯源 | 链到 GitHub Runtime / Playground；部署与训练分节 |
| 社区协作 | 项目页 Pull Requests；与 Discord 社区并行 |

详情见 [Open Duck Mini](./open-duck-mini.md) 与 [Tnkr 文档归档](../../sources/sites/tnkr-open-duck-mini-v2.md)。

## 推荐继续阅读

- [Tnkr 官方站点](https://tnkr.ai/)
- [Launch 视频：We built the GitHub for robotics](https://www.youtube.com/watch?v=nLVeWpSb38U)（@TnkrdotAI）
- [Open Duck Mini V2 on Tnkr](https://tnkr.ai/open-duck-mini/open-duck-mini-v2) — 平台能力落地范例

## 工程实践

以平台公开项目能提供的 BOM、文件及版本说明为入口，分别回查硬件、运行配置和部署说明。

## 关联页面

可结合 [MicroDuck](./pollen-microduck.md) 对照机器人项目从机械资产到可执行控制栈的层次。

## 参考来源

- [Tnkr 平台归档](../../sources/repos/tnkr.md)
- [Tnkr 发布视频摘录](../../sources/blogs/tnkr_launch_youtube_nlv.md)
- [Tnkr Open Duck Mini V2 项目文档](../../sources/sites/tnkr-open-duck-mini-v2.md)
