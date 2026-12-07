---
type: entity
title: Robot Viewer
tags: [utility, simulation, mujoco, xacro]
summary: "Robot Viewer 是支持多格式（URDF/MJCF/USD/Xacro）的 Web 机器人模型查看器，集成 MuJoCo WASM 支持浏览器内物理仿真。"
updated: 2026-12-07
status: complete
sources:
  - ../../sources/repos/robot-viewer.md
original: ../../sources/repos/robot-viewer.md
related:
  - ./mujoco-wasm.md
  - ./mujoco.md
  - ./robot-descriptions-py.md
  - ../comparisons/robot-description-catalogs.md
  - ./paper-apollo-blender.md
  - ./open-duck-mini-viewer.md
---

# Robot Viewer

## 一句话定义

**Robot Viewer** 是由开发者 `fan-ziqi` 开发的一个全功能 Web 机器人模型查看与仿真平台，支持 URDF/MJCF/USD/Xacro 多格式并在浏览器中运行 MuJoCo WASM 物理仿真。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| MJCF | MuJoCo XML Format | MuJoCo 的模型与场景描述格式 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |

## 为什么重要

- **零本地环境门槛**：无需安装 ROS、C++ 编译链或 Python 依赖，打开浏览器即可预览 URDF/Xacro/MJCF/USD 模型并运行动力学仿真。
- **调试效率高**：集成实时代码编辑与测距工具，适合快速排查连杆尺寸、碰撞体定义与惯性参数问题。

## 核心机制：核心功能

- **多格式支持**：
    - **URDF**: 标准机器人描述。
    - **Xacro**: 支持原生 Xacro 宏展开，无需 ROS 环境即可解析复杂的参数化模型。
    - **MJCF**: 支持 MuJoCo 模型文件。
    - **USD**: 支持 NVIDIA Omniverse 的标准格式。
- **集成 MuJoCo 仿真**：利用 [MuJoCo WASM](./mujoco-wasm.md)（`mujoco_wasm` / 官方 `@mujoco/mujoco` 绑定），支持一键将 MJCF 模型转换为可交互的动力学仿真环境。
- **实时代码编辑**：集成 CodeMirror 编辑器，允许用户实时修改模型源码并立即查看 3D 渲染效果。
- **测量工具**：提供精确的测距仪，用于测量关节中心距离、链接长度以及相对于地面的高度。

## 独特优势

- **轻量级 Xacro 处理**：它是目前少数几个能够在 Web 端独立完成 Xacro 逻辑（宏、条件判断、数学运算）解析的工具。
- **调试利器**：非常适合算法工程师快速检查模型结构、碰撞体定义以及惯性参数是否正确。

## 源码运行时序图

入口命令：`pnpm install && pnpm run dev`（Vite 开发服务器，浏览器打开 `index.html` 后由 `src/main.js` 启动），随后在页面中拖入模型文件夹并点击 Simulate。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户浏览器
    participant M as main.js App
    participant FH as FileHandler
    participant MLF as ModelLoaderFactory
    participant AD as MJCFAdapter
    participant SM as SceneManager
    participant SIM as MujocoSimulationManager
    participant RT as MujocoRuntime WASM
    U->>M: 加载 index.html 后 app.init 创建 SceneManager 与 FileHandler 等
    U->>FH: 拖入模型文件夹 handleDrop 填充 fileMap
    FH->>MLF: loadFile 后 detectFileType 与 loadModel
    MLF->>AD: loadMJCF 调用 MJCFAdapter.parse 展开 include 与 default
    AD-->>FH: 返回 UnifiedRobotModel 含关节与 Three 对象
    FH->>M: onModelLoaded 回调 handleModelLoaded 加入场景并显示 Simulate 按钮
    M->>SM: addModel 后由 animate 循环 renderIfNeeded 渲染
    U->>M: 点击 Simulate 触发 handleMujocoToggleSimulate
    M->>SIM: loadScene 传入 xml 文本与 fileMap
    SIM->>RT: getMujocoRuntime 动态加载 mujoco_wasm 并写入 /working 虚拟文件系统
    SIM->>RT: Model.load_from_xml 后创建 State 与 Simulation 并 forward
    loop 每个 requestAnimationFrame
        M->>SIM: update 按时间差循环 simulation.step
        SIM->>SM: 读取 xpos 与 xquat 写回 Three body 变换
        M->>SM: redraw 后 renderIfNeeded
    end
```

图依据：`fan-ziqi/robot_viewer@80047f4`（2026-12-07 核对），通读了 `README.md`、`package.json`、`src/main.js`、`src/controllers/FileHandler.js`、`src/utils/MujocoRuntime.js` 与 `src/renderer/MujocoSimulationManager.js` 的 `loadScene` / `update`，并浏览了 `ModelLoaderFactory.js` 与 `MJCFAdapter.js` 的入口方法；本图以 MJCF 路径为例（URDF / Xacro / USD 分别走 URDFAdapter / XacroAdapter / USDAdapter），未在浏览器中实际运行。

## 工程实践：技术架构

- **核心引擎**：Three.js (渲染), MuJoCo WASM (物理)。
- **工具链**：Vite, JavaScript, `xacro-parser`。

## 机制与架构图

```mermaid
flowchart LR
    I["多格式模型输入 (URDF / Xacro / MJCF / USD)"] --> P["前端解析与宏展开 (xacro-parser)"]
    E["CodeMirror 实时代码编辑"] --> P
    P --> R["Three.js 3D 渲染"]
    P --> W["MuJoCo WASM 物理仿真"]
    R --> T["测距与碰撞/惯性参数检查"]
    W --> T
```

## 局限

- 受限于浏览器 WASM 内存与单线程性能，不适合大规模并行仿真或高复杂度多机接触场景。
- 偏重模型检视与单机交互调试，不提供完整的强化学习训练管线。

## 关联页面

- [robot-explorer](robot-explorer.md) (动力学分析工具)
- [urdf-studio](urdf-studio.md) (机器人组装工作站)
- [mujoco](mujoco.md) (底层仿真引擎)
- [mujoco-wasm](mujoco-wasm.md) (浏览器 WASM 绑定与生态)
- [URDD（Beyond URDF）](./paper-urdd-universal-robot-description-directory.md)（URDF 派生数据模块化目录与浏览器检视；与本工具的「在线看模型」互补）
- [APOLLO Blender](./paper-apollo-blender.md) — 同一 URDD 资产的离线出版渲染，不是浏览器检视
- [robot_descriptions.py](./robot-descriptions-py.md) — 先下载再在 Viewer 里打开
- [机器人描述目录选型](../comparisons/robot-description-catalogs.md)
- [Open Duck Mini Viewer](./open-duck-mini-viewer.md) — 单机型产品 GUI（脚本步态，无 MuJoCo WASM）
- [Robot Model Description and Asset Integration · 机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：Robot Viewer 可在浏览器中直接解析 URDF、Xacro、MJCF 与 USD 等模型描述文件并实时检查连杆尺寸、碰撞体和惯性参数。
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)：该工具集成 MuJoCo WASM 物理引擎与交互式视口，支持零本地环境门槛的浏览器内单机动力学仿真调试。

## 参考来源
- [Robot Viewer 原始资料](../../sources/repos/robot-viewer.md)
- [Robot Viewer GitHub](https://github.com/fan-ziqi/robot_viewer)

## 推荐继续阅读

- [Robot Viewer GitHub 仓库](https://github.com/fan-ziqi/robot_viewer)
- [MuJoCo WASM](./mujoco-wasm.md)
- [robot_descriptions.py](./robot-descriptions-py.md)
