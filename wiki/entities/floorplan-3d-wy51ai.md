---
type: entity
project_id: floorplan-3d-wy51ai
tags: [floorplan, interior-design, 2d-editor, threejs, svg, browser-app, visualization]
status: complete
updated: 2026-12-10
original: ../../sources/repos/wy51ai-floorplan-3d.md
related:
  - ./sc-datav.md
  - ./threejs-game-skills.md
sources:
  - ../../sources/repos/wy51ai-floorplan-3d.md
code: https://github.com/wy51ai/floorplan-3d
project: https://wy51ai.github.io/floorplan-3d/
summary: "纯前端户型装修设计工具：在 2D 平面图中布置家具、测量与拆改墙体，实时同步到 Three.js 3D 场景；含漫游、面积/材料估算、PNG 与 JSON 导出，可在线直接体验。"
---

# floorplan-3d：浏览器里的 2D/3D 户型装修设计器

## 一句话定义

**floorplan-3d** 是无需构建步骤的纯前端户型设计器：用户在 2D 平面图里布置家具、测量或拆改墙体，并在同步的 Three.js 场景中查看与漫游；它不是自动识别任意上传户型图的 AI 建模工具。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HTML | HyperText Markup Language | 项目以单个 HTML 文件直接运行 |
| CSS | Cascading Style Sheets | 页面与编辑器样式 |
| SVG | Scalable Vector Graphics | 2D 户型平面图的绘制格式 |
| CDN | Content Delivery Network | Three.js 首次加载所需的外部资源分发方式 |
| JSON | JavaScript Object Notation | 方案导入/导出格式 |
| Three.js | — | 浏览器中的 3D 图形库 |

## 为什么重要

- **即时试用：** 在线打开即可编辑，无需先安装前端框架或构建环境。
- **同一方案双视图：** 2D 布置与 3D 场景同步，便于从平面布局和空间效果两侧检查方案。
- **边界明确：** 内置户型可直接体验；自定义几何需编辑源码数据，不应误认为图像识别/AI 自动建模。

## 核心原理与项目信息

| 项目 | 内容 |
|---|---|
| 在线体验 | [打开即用](https://wy51ai.github.io/floorplan-3d/) |
| 源码 | [wy51ai/floorplan-3d](https://github.com/wy51ai/floorplan-3d) |
| 许可 | [MIT](https://github.com/wy51ai/floorplan-3d/blob/master/LICENSE) |
| 技术栈 | 原生 HTML/CSS/JavaScript、SVG、Three.js r160 |
| 数据保存 | 浏览器 localStorage；方案可导入/导出 JSON |
| 部署形态 | 单个 `index.html`，无需框架、安装或构建 |

## 交互流程

```mermaid
flowchart TB
  A["打开在线 Demo"] --> B["在 2D 户型中编辑"]
  B --> C["放置家具、测量或拆改墙体"]
  C --> D["共享方案状态"]
  D --> E["同步查看 3D 场景"]
  E --> F["漫游、估算材料或导出"]
```

## 源码运行时序图

依据 `wy51ai/floorplan-3d` 单文件源码 `index.html`（`load` / `fixState` / `commit` / `renderWalls` / `startLoop` / `stepWalk`），展示纯前端 2D SVG 编辑与 Three.js 3D 漫游状态同步链路。

```mermaid
sequenceDiagram
  autonumber
  participant User as "浏览器交互 (2D/3D UI)"
  participant Init as "load() & fixState() & bindUI()"
  participant State as "mutate() / commit() & undo/redo"
  participant SVG as "2D SVG (renderWalls/renderFurn/renderRooms)"
  participant Three as "3D 渲染循环 (startLoop / loop / stepWalk)"
  User->>Init: 打开 index.html，初始化状态与多语言文案 (applyStaticLang)
  User->>State: 拖拽家具、拆改墙体或测量 (commit 并持久化本地)
  State->>SVG: 触发 2D 户型平面与尺寸标注重绘
  State->>Three: 同步更新 3D 场景模型与材质状态
  loop Three.js requestAnimationFrame
    Three->>Three: loop() 处理 WASD/摇杆步进 stepWalk 与视野更新
  end
```

## 工程实践与局限

### 功能特性与工程实践

- **2D 布局：** 按 1:60 或 1:100 比例展示，单位为毫米；从 60 余种家具/家电中拖放、移动、旋转或改尺寸，支持贴墙吸附。
- **墙体和测量：** 可测量距离、切换标注图层，并拆改非承重墙；承重墙单独标示。
- **3D 查看与联动编辑：** 鸟瞰、斜视、俯视与房间定位；桌面端支持 WASD + 鼠标漫游，触屏提供虚拟摇杆；在 3D 中选中或拖动家具可同步回 2D 方案。
- **材料统计与保存：** 自动统计面积与材料成本（含 5% 损耗），支持撤销/重做、浏览器 `localStorage` 自动保存、PNG 与 JSON 导入/导出。

### 局限与风险

- **自定义户型：** README 指出户型几何、家具清单和材料配置定义在 `index.html` 的 `ROOMS`、`WALLS`、`WINS`、`MATS`、`LIB` 等数据中；要换成自己的户型，需要修改这些数据，并非通过上传平面图自动识别。
- **网络依赖：** 3D 使用 Three.js CDN，首次进入 3D 场景需要网络连接；其他核心交互在浏览器端运行。

## 快速体验

访问 [在线 Demo](https://wy51ai.github.io/floorplan-3d/) 即可开始使用。也可以克隆 [GitHub 仓库](https://github.com/wy51ai/floorplan-3d)，直接用浏览器打开 `index.html`，或运行 `python3 -m http.server 8000` 后访问本地静态服务。

## 常用快捷键

| 按键 | 作用 |
|---|---|
| `T` | 切换 2D / 3D |
| `V` / `M` / `X` | 选择 / 测量 / 拆改墙体 |
| `R` / `Shift+R` | 旋转选中家具 |
| `Ctrl/⌘ + Z`、`Ctrl/⌘ + Shift + Z` | 撤销 / 重做 |
| `F` | 适应窗口 |
| `Shift + F` | 全屏 |
| `Esc` | 取消当前操作 |
| 漫游：`WASD` / 方向键、`Shift`、`E` | 移动 / 快走 / 开关门 |

## 关联页面

- [sc-datav](./sc-datav.md) — 同属浏览器 Three.js 可视化项目；它做数据大屏，本项目侧重户型编辑与空间漫游。
- [Three.js Game Skills](./threejs-game-skills.md) — Three.js/WebGL 浏览器交互应用的开发与验证技能参考。
- [Robot Simulation Scene Generation · 机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：参考其二维平面图与三维室内布局联动编辑的表达方式，以对比交互式户型展示与仿真场景生成的差异。
- [Visual 3D Reconstruction · 视觉三维重建流程](../methods/visual-3d-reconstruction.md)：区分手工交互式二维/三维户型布置与基于视觉观测恢复三维空间结构的两条技术路径。

## 参考来源

- [floorplan-3d 仓库归档](../../sources/repos/wy51ai-floorplan-3d.md)
- [项目 README](https://github.com/wy51ai/floorplan-3d/blob/master/README.md)
- [源码入口 `index.html`](https://github.com/wy51ai/floorplan-3d/blob/master/index.html)
- [MIT License](https://github.com/wy51ai/floorplan-3d/blob/master/LICENSE)
- [在线体验](https://wy51ai.github.io/floorplan-3d/)

## 推荐继续阅读

- [wy51ai/floorplan-3d 仓库主页](https://github.com/wy51ai/floorplan-3d)
- [在线 Demo 入口](https://wy51ai.github.io/floorplan-3d/)
