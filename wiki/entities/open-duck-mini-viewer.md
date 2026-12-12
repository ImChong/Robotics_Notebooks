---
type: entity
tags: [software, web, visualization, urdf, open-source, open-duck, biped]
status: complete
updated: 2026-09-07
related:
  - ./open-duck-mini.md
  - ./open-duck-playground.md
  - ./open-duck-mini-runtime.md
  - ./robot-viewer.md
  - ./urdf-studio.md
  - ../tasks/locomotion.md
  - ../methods/disney-olaf-character-robot.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/open_duck_mini_viewer.md
  - ../../sources/sites/open-duck-mini-viewer-github-io.md
summary: "Open Duck Mini Viewer 是面向 Open Duck Mini V2 的浏览器界面：动画模式按曲线播放关节姿态，物理模式由 Worker 运行 MuJoCo WASM 与 ONNX 策略；两种模式都不是实机遥控。"
original:
  - ../../sources/repos/open_duck_mini_viewer.md
---

# Open Duck Mini Viewer

**Open Duck Mini Viewer**（[mertcookimg/Open_Duck_Mini_Viewer](https://github.com/mertcookimg/Open_Duck_Mini_Viewer)）是面向 [Open Duck Mini](./open-duck-mini.md) **V2** 的 **纯浏览器产品 GUI**：在网页里走路、摆姿态、喷漆和拆开 CAD。动画模式无需物理引擎；物理模式在浏览器内使用 MuJoCo WASM，不需要本地 Python 仿真环境或真机。

## 一句话定义

同一浏览器界面下的动画查看器与独立物理模拟后端，共用控制命令和展示组件，但不共用物理状态。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| URDF | Unified Robot Description Format | 本页加载的官方 v2 网格与关节树 |
| GUI | Graphical User Interface | 摇杆、动作库、滑条与 3D 视口组成的操作面 |
| IMU | Inertial Measurement Unit | 动画模式为合成读数；物理模式为模拟遥测，均不是实机 BNO055 |
| CAD | Computer-Aided Design | 爆炸图 / 线框 / X-ray 检查的打印件网格 |
| ONNX | Open Neural Network Exchange | 物理模式的模型资产；动画模式不加载 |
| WASM | WebAssembly | 物理模式中 MuJoCo 的浏览器执行格式 |

## 为什么重要

- **零安装看整机：** 官方四仓（Hub / Playground / 参考运动 / Runtime）都要求打印、训练或 Pi；本工具把「这只鸭长什么样、关节怎么动」降到打开 [GitHub Pages](https://mertcookimg.github.io/Open_Duck_Mini_Viewer/)。
- **社区传播锚点：** 2026-05-09 [IEEE Spectrum Video Friday](https://spectrum.ieee.org/video-friday-robotic-hand-dexterity) 写明「you can play with it in your browser」，是 Open Duck 对外演示的轻入口。
- **对照通用查看器：** 与 [Robot Viewer](./robot-viewer.md)（多格式 + MuJoCo WASM）分工不同——这里是 **单机型操作台**（摇杆、动作、喷漆、E-stop），不是通用模型调试器。

## 开源状态

**已开源（Apache-2.0）。** 项目页即静态部署的 Viewer；源码、`public/assets/open_duck_mini_v2/`（官方 URDF + STL 再分发）与 `scripts/start-all.sh` 均可运行。物理模式按运行资产清单加载策略与 WASM；动画模式不加载这些资源。官方 Pages 开了 GA4；本地与 fork 不向该属性送数。

## 核心原理

源码基准：[上游架构文档 fdabb50](https://github.com/mertcookimg/Open_Duck_Mini_Viewer/blob/fdabb505302c97a56efdb947b383dbfce5c7bec9/docs/architecture.md)。

- **Animation：** 遥测循环显式调用 `Robot.advance()`，通过记录步态曲线与共享关键帧计算关节姿态；`readTelemetry()` 仅取缓存状态，不再推进时间。
- **Physics Simulation：** `SimulationRobot` 创建 Worker；Worker 每 20 ms 控制周期推进十个 2 ms 物理步，命令在控制边界生效。动作/姿态模式暂停策略推理，不等于所有 UI 操作都改变物理控制。
- 可视化设置只影响渲染。物理后端上报基座姿态并做坐标变换，不能套用动画模式专用的地板对齐偏置。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant UI as App 与 useRobotControls
    participant B as robot/backend.ts
    participant A as Robot 与 gaitSampler
    participant W as SimulationRobot 与 Worker
    participant E as simulation/engine.ts
    UI->>B: 选择后端并提交控制指令
    alt Animation
        B->>A: advance 推进曲线与关键帧
        A-->>UI: readTelemetry 返回缓存姿态
    else Physics Simulation
        B->>W: 发送命令
        W->>E: 控制边界应用命令并推进物理
        E-->>W: 模拟状态与传感器
        W-->>UI: 发布遥测姿态
    end
```

## 工程实践

| 目标 | 入口 |
|------|------|
| 本地跑 | Node LTS；`./scripts/start-all.sh`（Windows 用 `start-all.ps1`） |
| 加动作 | `MOTIONS` 里加 `Motion`（关键帧 + `blend_in_s`） |
| 改 home / 限位 | `src/robot/joints.ts` |
| 改步态手感 | 动画看 `gaitSampler.ts`；物理策略输入与关节映射看 `simulation/policy.ts` / `modelMap.ts` |
| 加面板 | 新组件 → `PanelVisibilityPicker` 注册 → `App.tsx` 渲染 |
| 上线 | 合入 `main` 触发 Pages；PR 不自动部署 |
| 门禁 | `npm run typecheck && npm run format:check && npm run build` |

**机构：** 社区工具，作者 Masato Kobayashi；生态标签走 [开源鸭子机器人（Open Duck Mini）](./open-duck-mini.md)，不是 Disney 或 apirrone 官方仓。

## 局限与风险

- **不是实机验证：** 浏览器物理模拟不能代替 [Runtime](./open-duck-mini-runtime.md) 上机评估。
- **动画不是物理：** 动画姿态、脚接触提示及合成遥测不是动力学模拟；物理后端另有传感器数据。
- **不是通用模型检查器：** 此仓物理后端只面向特定机型；自定义 MJCF 仍应走 [Robot Viewer](./robot-viewer.md) 或 [MuJoCo WASM](./mujoco-wasm.md)。
- **URDF 覆盖不全：** `in_urdf: false` 的头颈天线在 3D 里可能「滑条动了、网格没轴」。
- **官方 demo 有分析脚本：** 若在意遥测，用本地或自己的 Pages。

## 关联页面

- [Open Duck Mini](./open-duck-mini.md)
- [Open Duck Playground](./open-duck-playground.md)
- [Open Duck Mini Runtime](./open-duck-mini-runtime.md)
- [Robot Viewer](./robot-viewer.md)
- [URDF Studio](./urdf-studio.md)
- [Locomotion](../tasks/locomotion.md)
- [Disney Olaf 角色机器人](../methods/disney-olaf-character-robot.md)
- [Sim2Real](../concepts/sim2real.md)

## 参考来源

- [Open Duck Mini Viewer 仓库归档](../../sources/repos/open_duck_mini_viewer.md)
- [GitHub Pages 项目页归档](../../sources/sites/open-duck-mini-viewer-github-io.md)

## 推荐继续阅读

- [在线 demo](https://mertcookimg.github.io/Open_Duck_Mini_Viewer/)
- [GitHub：mertcookimg/Open_Duck_Mini_Viewer](https://github.com/mertcookimg/Open_Duck_Mini_Viewer)
- [IEEE Spectrum Video Friday（2026-05-09）](https://spectrum.ieee.org/video-friday-robotic-hand-dexterity)
- [apirrone/Open_Duck_Mini](https://github.com/apirrone/Open_Duck_Mini)（官方 CAD / BOM 入口）
