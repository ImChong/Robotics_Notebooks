---
type: entity
tags: [software, simulation, web, onnx, mujoco, unitree, embodied-ai]
status: complete
updated: 2026-12-09
related:
  - ./tidewater.md
  - ./mujoco.md
  - ./unitree-g1.md
  - ./quadruped-robot.md
  - ../concepts/sim2real.md
  - ./isaac-gym-isaac-lab.md
  - ../concepts/character-animation-vs-robotics.md
  - ./botworld.md
sources:
  - ../../sources/sites/botlab_motioncanvas.md
original: ../../sources/sites/botlab_motioncanvas.md
summary: "BotLab（站点内产品名 MotionCanvas）是地瓜机器人提供的浏览器端节点图工具：在网页里编排观测、历史堆叠、ONNX 策略与 MuJoCo 步进，早期资源含 MSCP 图与 Netron 预览；新版公开说明以三入口文件和 .botlab.zip 打包为主，面向 Unitree G1 / Go2 等策略的快速试验与教学演示。"
---

# BotLab / MotionCanvas（浏览器内策略–仿真编排）

**BotLab** 是 [地瓜机器人（D-Robotics）](https://www.d-robotics.cc/) 提供的 **Web 端机器人学习与控制实验台**；应用壳层标题为 **MotionCanvas**（与学术界的「MotionCanvas」视频生成项目同名但主体不同）。它在浏览器中把 **观测构造 → 张量处理 → ONNX 推理 → 低层控制/力矩 → MuJoCo 物理步进** 连成可编辑的 **有向节点图**，适合作为 Isaac / RL 训练管线之外的 **轻量对照与可视化沙盒**。

## 一句话定义

将机器人状态、已有 ONNX 策略和 MuJoCo 步进接成可保存的浏览器节点图，定位推理输入输出与仿真调度问题。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| ONNX | Open Neural Network Exchange | 跨框架神经网络模型交换格式 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |
| SDK | Software Development Kit | 软件开发工具包 |
| Isaac Gym | NVIDIA Isaac Gym | GPU 并行刚体仿真训练环境 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |

## 为什么重要

- **对齐训练侧 obs 语义**：历史缓冲节点显式支持 **IsaacGym** 与 **IsaacLab** 两种堆叠约定，减少「仿真里能跑、图上维度对不上」的低级错误。
- **推理–物理同步可配置**：**Strict** 与 **Pipelined（Fast）** 两种模式对应「每步必等推理完成」与「仿真不阻塞、始终施加最新可用动作」，是端侧 sim 与异步推理讨论里的常见分歧点。
- **端云协同入口**：与地瓜 **RDK** 硬件/社区同一品牌脉络，可作为具身智能教学中「从策略文件到可交互仿真」的零安装跳板（仍受浏览器 WebGL2 / WebGPU 能力约束）。
- **资产广场集成**：[BotWorld](./botworld.md) 将 BotLab 作为独立分区展示，并与 **RoboGo、Motrix Viewer** 等同列于插件中心，形成「下载资产 → 导入 BotLab 调试」的短链路。

## 核心机制：观测、策略与物理步进

以下节点分区与旧格式来自 2026-05 公开前端资源，不等同于新站点的保证。

1. **五类侧边栏分区**：Observation、Processing、Inference、Control、Visualization（另有 Templates、Scene Settings）。
2. **ONNX Runtime 在浏览器**：通过 **WASM** 与 **WebGPU** 执行提供方；WebGPU 不可用时自动回退 WASM。模型节点可打开 **Netron** 风格图预览。
3. **MuJoCo 在 WebGL2 中运行**：支持跟随/锁定相机、视觉/碰撞几何体图层切换；画布规则限制 **仅一个** MuJoCo 仿真节点。
4. **MSCP**：节点图可 **导出 / 导入 MSCP**（文档化格式名以前端文案为准），用于保存可复现的管线拓扑。
5. **面向 Unitree 的内置示例链**：公开资源中出现 **G1** 相关 WBC / AMP / MJAMP 与 **Go2** policy 的 ONNX 文件名与 obs 维度标签（如 `G1 WBC obs[439]`、`Go2 obs+history[270]` 等），用于一键模板而非保证与官方 SDK 版本逐字节一致。

### 流程总览（主干数据流）

```mermaid
flowchart LR
  O[Observation 源] --> P[Processing 张量处理]
  P --> N[ONNX 推理]
  N --> C[Control 输出]
  C --> M[MuJoCo 步进]
  M --> O
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

从已归档的示例拓扑起步，对照训练端记录的关节顺序、历史帧布局和输入归一化；调整图前保存原有拓扑。比较两种步进模式时同时记仿真步长、动作更新频率和推理等待时间，不以画面流畅度判断控制回路已经对齐。

旧地址跳转至 [botlab.enkeebot.com](https://botlab.enkeebot.com/)。[新版官方技术说明](https://botlab.enkeebot.com/en/) 以 `botlab.yaml` 声明资源和频率、`main.py` 编排实验、`controller.py` 构造控制器；ONNX 后端回退为 WebGPU → WebNN → WASM，独立项目可打包为 `.botlab.zip`。上图是典型功能拓扑，不是平台内部源码时序。未找到可复核的独立源码仓；HIL 和部分 Agent 功能是官方注明的预览，未测试。

## 常见误区或局限

- **不是训练框架**：它侧重 **已有 ONNX（及浏览器内 MuJoCo 场景）** 的编排与调试，大规模分布式 RL 仍应回到 [Isaac Gym / Isaac Lab](./isaac-gym-isaac-lab.md)、[mjlab](./mjlab.md)、[robot_lab](./robot-lab.md) 等训练栈。
- **浏览器能力边界**：WebGL2 / WebGPU、WASM 内存与实时性都会限制可承载的模型规模与并行度；复杂场景仍建议原生或云端仿真。
- **名称碰撞**：检索「MotionCanvas」时需区分 **本站点产品** 与 **图像/视频生成** 方向的同名研究项目。

## 关联页面

- 物理步进核心依赖 [MuJoCo](./mujoco.md) 与 Web 仿真栈。
- 与 [Isaac Gym / Isaac Lab](./isaac-gym-isaac-lab.md) 通过 **history stack 语义** 与常见 RL obs 设计形成互证。
- 与 [Unitree G1](./unitree-g1.md)、[四足机器人](./quadruped-robot.md)（Go2）策略文件名与 obs 维度在模板中强相关。
- [Sim2Real](../concepts/sim2real.md) 讨论中，可把本工具视为 **策略侧快速可视化** 的一环，而非系统辨识或域随机化的主战场。
- 「节点图/动画语言进入策略调试」的工具层定位，见 [Character Animation vs Robotics](../concepts/character-animation-vs-robotics.md) — 解释为何同一张画布既能服务角色化人形又能服务通用机器人控制。
- [BotWorld](./botworld.md) — 资产广场与 BotLab 项目展示入口（`botlab.d-robotics.cc` 亦可从广场跳转）。
- [Tidewater](./tidewater.md) — 同为浏览器 **WebGPU** 重场景 Demo，但偏实时海洋/大气渲染而非策略–MuJoCo 编排。
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)：对照节点图中 MuJoCo 物理步进、机器人模型与控制接口的仿真环境集成流程。
- [AI Model Inference and Serving · AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：参考浏览器端 ONNX Runtime（WASM/WebGPU）推理与同步或异步步进调度设计。

## 推荐继续阅读

- [Unitree RL × mjlab](./unitree-rl-mjlab.md) — 官方 GPU RL + MuJoCo 训练主线，可与浏览器沙盒对照。
- [wbc_fsm](./wbc-fsm.md) — G1 上 C++ FSM + ONNX 部署参考，理解从图编排到真机周期的 gap。

## 参考来源

- [sources/sites/botlab_motioncanvas.md](../../sources/sites/botlab_motioncanvas.md)
- [BotLab 新版官方技术说明](https://botlab.enkeebot.com/en/) · [官方产品页](https://www.enkeebot.com/en/products/botlab)
- [地瓜机器人开发者社区](https://www.d-robotics.cc/)
