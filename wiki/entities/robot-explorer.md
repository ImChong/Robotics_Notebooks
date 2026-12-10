---
type: entity
status: complete
title: Robot Explorer
tags: [utility, kinematics, visualization, education]
summary: "Robot Explorer 是基于 Web 的交互式 3D 机器人探索工具，支持运动学可视化、可操纵性分析及力多胞体展示。"
updated: 2026-12-10
original:
  - ../../sources/repos/robot-explorer.md
code: https://github.com/ferrolho/robot-explorer
---

# Robot Explorer

## 一句话定义

**Robot Explorer 是基于 TypeScript + Three.js 的浏览器端交互式 3D 机器人运动学工具，支持 81+ URDF 模型的实时 FK/IK、可操纵性椭球、工作空间点云与力多胞体分析。**

**Robot Explorer** 是一个基于 Web 的交互式 3D 机器人探索工具，专注于机器人运动学可视化、可操纵性分析与教育演示。它由开发者 `ferrolho` 维护，支持在浏览器中直接操控 81+ 个 URDF 机器人模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IK | Inverse Kinematics | 满足末端/姿态约束求解关节角的运动学逆解 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |

## 核心功能

- **交互式运动学**：支持实时正向 (FK) 和逆向运动学 (IK)。其 IK 支持转动与移动关节、多末端全身 IK，并通过零空间关节限位规避与关节限位锁定保证边界处的稳定表现。
- **可操纵性分析**：可视化机器人在当前位姿下的**可操纵性椭球 (Manipulability Ellipsoids)**，包括速度、加速度和力三类椭球，由雅可比矩阵与关节空间惯性矩阵计算。
- **工作空间评估**：通过随机采样关节构型生成机器人的**可达性点云**，帮助工程师评估任务可行性。
- **力多胞体可视化**：基于 URDF 中定义的关节力矩限制（effort limits），计算并展示末端执行器可达的输出力集合。
- **质心可视化**：根据 URDF 惯性参数显示机器人质心。

## 为什么重要

- **零安装教学与直观诊断**：直接在浏览器加载 URDF，无需配置 ROS / C++ 后端即可观察雅可比退化与力传递特性。
- **数学 background 说明**：工具内置了详细的数学面板，解释了 IK 求解、雅可比矩阵以及椭球体计算的底层逻辑。
- **广泛的模型支持**：从独立的模型仓库 [robot-explorer-models](https://github.com/ferrolho/robot-explorer-models) 加载来自 35+ 品牌的 81+ 机器人 URDF 模型（README 截图示例含 Franka Panda、ABB IRB 1200、NASA Valkyrie、Unitree Go2）。
- **运动录制**：支持记录与回放运动关键点，并将其凸包导出为 STL，适合快速原型设计和教学演示。
- **多语言界面**：支持英文、日文与简体中文。

## 核心机制

- **前端**：TypeScript, Vite, **Three.js**, `@tweenjs/tween.js`。
- **URDF 解析**：使用 `urdf-loader` 加载模型。
- **公式渲染**：集成 KaTeX 提供高质量数学符号展示。

## 机制与架构图

```mermaid
flowchart LR
    M["robot-explorer-models (81+ URDF)"] --> P["urdf-loader 解析与前端加载 (Three.js / Vite)"]
    P --> K["交互式 FK 与多末端零空间 IK"]
    P --> A["可操纵性椭球 / 可达性点云 / 力多胞体 / 质心"]
    K --> E["KaTeX 数学面板与 STL 凸包导出"]
    A --> E
```

## 源码运行时序图

对齐 [`ferrolho/robot-explorer`](https://github.com/ferrolho/robot-explorer)（`830403da`）前端模块 `src/app.ts`、`src/ModelLoader.ts`、`src/robotics/IkSolver.ts` 与 `src/scene.ts`：

```mermaid
sequenceDiagram
  autonumber
  actor User as 用户浏览器
  participant App as src/app.ts<br/>& gallery.ts
  participant ML as ModelLoader.ts<br/>(urdf-loader)
  participant Rob as robotics/Robot.ts<br/>& IkSolver.ts
  participant Scene as Three.js scene.ts

  User->>App: 从品牌网格选择 URDF 模型
  App->>ML: 拉取 robot-explorer-models 资产并解析 URDF
  ML-->>App: Robot 实例 + 关节限位/惯性参数
  loop 交互帧
    User->>Scene: 拖动 TransformControls 末端目标
    App->>Rob: solve IK（零空间限位规避）/ 算雅可比椭球
    Rob-->>Scene: 更新关节角、质心与力多胞体网格
  end
  User->>App: 导出 STL 凸包 (STLExporter)
```

## 工程实践

- 通过 `npm install && npm run dev` 在本地 Vite 服务启动，模型资产来自伴生仓库 `ferrolho/robot-explorer-models`。

## 局限与风险

- 运行在纯前端浏览器的自研 `src/robotics/` 数值库上，不替代真机高频动力学/MPC 控制器（如 Pinocchio/MuJoCo 后端）。

## 关联页面

- [urdf-studio](urdf-studio.md) (专业设计工作站)
- [robot-viewer](robot-viewer.md) (多格式仿真预览)
- [pinocchio](pinocchio.md) (后端动力学计算库)
- [Robot Model Description and Asset Integration · 机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：Robot Explorer 直接解析 URDF 中的运动学链、关节限位、惯性参数与力矩限制并可视化质心与工作空间，辅助模型资产检查。
- [Robotic Manipulation Systems · 机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：提供多末端逆运动学、可操纵性椭球与力多胞体分析功能，可用于评估机械臂及操作系统的工作空间可达性与末端施力能力。

## 参考来源
- [Robot Explorer 原始资料](../../sources/repos/robot-explorer.md)
- [Robot Explorer GitHub](https://github.com/ferrolho/robot-explorer)

## 推荐继续阅读

- [ferrolho/robot-explorer](https://github.com/ferrolho/robot-explorer)
- [ferrolho/robot-explorer-models](https://github.com/ferrolho/robot-explorer-models)
