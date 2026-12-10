---
type: entity
project_id: datawhale-dive-into-embodied-ai
project: https://datawhalechina.github.io/dive-into-embodied-ai/
code: https://github.com/datawhalechina/dive-into-embodied-ai
tags: [course, datawhale, simulation, robot-learning]
status: complete
updated: 2026-12-01
summary: "Datawhale 的具身智能开放课程，把导论、理论基础、浏览器 Sim2Sim 演示和仿真／真机项目接成一条学习路径。"
original:
  - ../../sources/courses/datawhale-dive-into-embodied-ai.md
sources:
  - ../../sources/courses/datawhale-dive-into-embodied-ai.md
  - ../../sources/sites/datawhale-dive-into-embodied-ai.md
  - ../../sources/repos/datawhale-dive-into-embodied-ai.md
related:
  - ./mujoco-wasm.md
  - ../methods/ppo.md
  - ../tasks/locomotion.md
  - ../overview/embodied-ai-beginners-guide-2026.md
---
# Dive into Embodied AI / Datawhale 动手学具身智能

## 一句话定义

**Dive into Embodied AI** 是 Datawhale 的开放课程，由导论、理论基础、网页仿真和可按条件选择的实战项目组成，帮助学习者把感知、决策与运动控制串起来。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WASM | WebAssembly | 让物理引擎和部分策略推理在浏览器本地运行 |
| ONNX | Open Neural Network Exchange | 网页仿真使用的部分控制策略交换格式 |
| PPO | Proximal Policy Optimization | 部分腿足实战中的强化学习算法 |
| PD | Proportional–Derivative | 从误差和误差变化构造关节控制的基础方法 |
| VLA | Vision–Language–Action | 课程理论基础中的视觉、语言、动作模型 |

## 核心信息

| 条目 | 内容 |
|---|---|
| 机构 | 开源学习社区（Datawhale） |
| 在线阅读 | [课程主页](https://datawhalechina.github.io/dive-into-embodied-ai/) |
| 在线仿真 | [Simulation Lab](https://datawhalechina.github.io/dive-into-embodied-ai/simulation) |
| 项目实战 | [实践项目总览](https://datawhalechina.github.io/dive-into-embodied-ai/practices) |

## 为什么重要

入门时应区分三个目标：在网页内观察策略行为、在本地复现实验、部署到真机。课程提供对应入口，避免把能控制网页机器人误认为已经完成训练或实机部署。

## 核心原理

- **先看闭环**：在仿真页面观察命令、控制和状态更新，再用比例与微分增益实验理解响应、振荡与稳态表现。
- **再做完整项目**：四足项目把执行器、运动学、建模、步态及策略训练串起来；双臂 ACT 项目则从示范数据和动作分块入手，练习闭环评估。
- **按硬件分层**：网页用于观察既有场景和策略；本地训练依复现项目准备计算资源；SO-101 路线另需机械臂、通信连接、校准与安全检查。

```mermaid
flowchart TD
    A["阅读导论，建立感知到控制的闭环概念"] --> B["网页仿真，观察指令和状态"]
    B --> C["回读运动学与 PD 控制"]
    C --> D{"按目标选择实战"}
    D --> E["四足或双足，训练与仿真评估"]
    D --> F["双臂操作，示范数据与闭环评估"]
    D --> G["SO-101，连接校准后回放"]
```

## 工程实践

课程提供网页端仿真预览与模块化案例，复现前应先核对具体示例的依赖与浏览器 WebGPU / WASM 运行时支持。

## 源码运行时序图

仿真的页面入口是 `src/pages/simulation.tsx`；以 Go2 路径为例，`useSimulation.ts` 启动 Worker，Worker 初始化 MuJoCo 模型与 WASM ONNX 推理会话，按仿真节奏调用控制器并回传状态。不是每台展示机器都使用同一策略实现。

```mermaid
sequenceDiagram
    participant P as SimulationLab 页面
    participant H as useSimulation
    participant W as worker.mjs
    participant C as Go2 控制器
    participant M as MuJoCo 与 ONNX Runtime WASM
    P->>H: 选择机器人并给出运动命令
    H->>W: 创建 Worker 并发送 init
    W->>M: 加载模型与 ONNX 会话
    W-->>H: ready 与场景几何
    H->>W: 发送后续命令
    loop 仿真步进
        W->>C: 运行控制器
        C->>M: 构造观测、计算动作并推进物理
        W-->>H: 返回状态与位姿
        H-->>P: 更新可视化
    end
```

源码回归入口是 `npm run check:simulation`；其中 Go2 检查观测向量、动作推理次数、稳定性和指令方向。网页试用无需自己训练策略；本地站点预览的媒体资源需按仓库说明获取 Git LFS 对象。

### 巡检与故障恢复实战

- [Pupper 巡检练习](https://github.com/datawhalechina/dive-into-embodied-ai/tree/df90034981c9e1d3c35b922f67fe2cfcab89e979/codes/practices/quadruped/cs123/exercises/inspection_harness) 把已有步态与机载相机接成导航、取证与回放链路；用带时间戳的观测区分过期图像和真到站，注入里程计漂移比较停步、定位恢复与继续执行。
- [Quaddle Robot Harness](https://datawhalechina.github.io/dive-into-embodied-ai/docs/practices/quadruped/quaddle-mujoco/robot-harness) 把同一类验收思想移到四舵机平台。现有结果是指定工况的 MuJoCo 试验；文档另列真机适配、校准和验收方案，不能当成已完成的 Sim2Real 实测。

## 局限

课程 README 标明仍处于 Alpha 迁移阶段，有些章节是占位或施工中；可用页面不等于提供通用训练方案、所有模型权重或安全的实机参数。项目声明 CC BY-NC-SA 4.0，复用第三方依赖、模型或素材时应另核查各自许可。

## 关联页面

- [MuJoCo WASM](./mujoco-wasm.md)：浏览器中运行物理仿真的底层工具。
- [PPO](../methods/ppo.md)：对应课程中部分腿足策略训练。
- [移动能力](../tasks/locomotion.md)：对照步态、指令跟踪与稳定性。
- [具身智能入门路线](../overview/embodied-ai-beginners-guide-2026.md)：从背景能力选择学习分支。

## 参考来源

- [课程资料归档](../../sources/courses/datawhale-dive-into-embodied-ai.md)、[官方站点归档](../../sources/sites/datawhale-dive-into-embodied-ai.md)、[源码归档](../../sources/repos/datawhale-dive-into-embodied-ai.md)。

## 推荐继续阅读

先用 [Simulation Lab](https://datawhalechina.github.io/dive-into-embodied-ai/simulation) 做一轮试验，再从 [项目实战](https://datawhalechina.github.io/dive-into-embodied-ai/practices) 选与你的算力和硬件匹配的完整项目。
