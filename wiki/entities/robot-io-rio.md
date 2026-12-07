---

type: entity
tags: [framework, robot-learning, vla, teleoperation, real-time, open-source, cross-embodiment, nvidia, cmu]
status: complete
updated: 2026-12-07
related:
  - ../methods/vla.md
  - ../tasks/teleoperation.md
  - ./lerobot.md
  - ./unitree-g1.md
  - ../methods/imitation-learning.md
  - ../methods/action-chunking.md
sources:
  - ../../sources/repos/robot-io-rio.md
original:
  - ../../sources/repos/robot-io-rio.md
summary: "RIO（Robot I/O）是 CMU 等团队开源的跨形态实时机器人 I/O 框架：统一 Node 与可切换中间件，把遥操作、传感、控制、RLDS 风格数据与异步 VLA 推理接到同一套 station 配置上。"
---

# RIO（Robot I/O）

**RIO（Robot I/O）** 是一套面向**真实机器人**的 **Python 实时 I/O** 与编排框架，目标是把「换一套机械臂 / 人形 / 相机 / 遥操作设备就要重写控制栈」的摩擦降下来：各层组件可替换，**主循环逻辑尽量与具体硬件解耦**，从而服务 **VLA 微调与闭环部署**、模仿学习数据采集、以及 DP / RL 等策略在同一栈上的落地。

会议与论文信息以官方为准：项目页标注 **RSS 2026 接收**，全文见 arXiv:2605.11564。

## 一句话定义

用 **同一套 Node 抽象 + 可插拔中间件 + station 拓扑配置**，把多路传感、遥操作输入、本体命令与 **异步策略推理** 串成可复用的实时管线，使跨形态（单臂 / 双臂 / 人形）部署主要变成**改配置**而不是** fork 一套新代码**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| DP | Diffusion Policy | 用扩散模型生成动作序列的模仿学习方法 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| API | Application Programming Interface | 应用程序编程接口 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |

## 为什么重要

- **痛点对准「基础设施碎片化」**：与单纯扩大数据集并列，论文强调跨数据集、跨实验室复现时**驱动与控制栈高度绑定单台套机**带来的工程税。
- **与「训练侧框架」互补**：文档侧叙述可与 **LeRobot / DROID 格式导出**衔接训练；RIO 更突出 **本机实时闭环**、中间件选择与 **异步推理** 的一体化（参见 [LeRobot](./lerobot.md) 实体页对照）。
- **覆盖面广**：公开硬件表涵盖 **Unitree G1、Booster T1**、Franka / UR / UFactory xArm、SO-100/101 等，以及多种夹爪、RealSense / ZED / UVC、VR 与 GELLO 等遥操作入口（细节以官方 Table 为准）。

## 核心结构

| 模块 | 作用 |
|------|------|
| **Node** | 遥操作、相机、机器人、策略等节点的统一模板；**pub / req / pubreq** 循环语义；**ring buffer** 固定频率状态流，**request queue** 承载异步命令。 |
| **Middleware** | 隐藏传输：本机 **Shared Memory**、调试友好的 **Thread**、以及 **Zenoh / ZeroRpc / Portal** 等网络路径可切换。 |
| **Robot station** | 单一 dataclass 描述站点拓扑（设备名、相机、臂与夹爪组合）；上下文管理器拉起 server/client，业务代码面向 **proxy API**。 |
| **观测与数据** | RLDS 风格 **Step**；**morphology** 为不同形态定义 state key；米 / 弧度等单位约定；记录管线文档侧提到 **RoboDM** 压缩与导出到各训练 dataloader 的 converter 思路。 |
| **Policy** | 轻量 policy 包装与 **异步推理** 节点，主循环非阻塞拉取观测、提交 chunk 动作；论文与项目页给出多种策略族与 profiling 叙事。 |

## 流程总览（数据与控制）

```mermaid
flowchart LR
  subgraph inputs [人机接口与传感]
    T[遥操作 Node]
    C[相机 / 深度 Node]
    R[机器人状态 Node]
  end
  subgraph core [中间件与编排]
    MW[Middleware\nShm / Zenoh / ...]
    ST[Station 配置\n dataclass 拓扑]
  end
  subgraph policy [策略]
    PW[Policy wrapper\n异步推理]
  end
  subgraph data [数据]
    REC[Recorder\nRLDS-style steps]
    EXP[导出 Converter\nLeRobot / DROID / ...]
  end
  T --> MW
  C --> MW
  R --> MW
  ST --> MW
  MW --> PW
  MW --> REC
  REC --> EXP
  PW --> MW
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as policy_inference.py
  participant B as RIO 环境
  participant C as PolicyInterface
  participant D as 策略后端
  A->>B: 初始化或重置交互环境
  B->>A: 返回观测
  A->>C: 按接口请求动作
  C->>D: 将观测交给配置中的策略
  C->>A: 返回动作结果
  A->>B: 应用本次动作
```

以 RIO 的策略推断样例为例，策略实现可通过配置替换。

> 核对依据（2026-12-07）：[`robot-i-o/rio@7c60b690`](https://github.com/robot-i-o/rio/tree/7c60b69065d0c226be55cf91770e0b5c34964bc3) 的 [`README.md`](https://github.com/robot-i-o/rio/blob/7c60b69065d0c226be55cf91770e0b5c34964bc3/README.md)、[`examples/policy_inference.py`](https://github.com/robot-i-o/rio/blob/7c60b69065d0c226be55cf91770e0b5c34964bc3/examples/policy_inference.py)、[`rio/policies/policy_interface.py`](https://github.com/robot-i-o/rio/blob/7c60b69065d0c226be55cf91770e0b5c34964bc3/rio/policies/policy_interface.py)。

## 工程实践
- **按 station 配置落地**：用单一 dataclass 描述设备、相机与臂/夹爪组合，业务代码只面向 proxy API；换硬件优先改配置而非主循环。
- **中间件按阶段切换**：调试用 Thread，本机闭环用 Shared Memory，多机再用 Zenoh / ZeroRpc / Portal。
- **VLA 部署**：训练在外部栈完成，导出后用异步推理节点拉观测、提交动作 chunk，保持主循环非阻塞。
- **环境**：README 示例环境为 Ubuntu 22.04、Python 3.10，另需克隆 `third_party/openpi` 并用 uv 同步依赖；硬件驱动与延迟需自测。

## 常见误区或局限

- **2026-11-13 维护复核：** [官方 README（7c60b69）](https://github.com/robot-i-o/rio/blob/7c60b69065d0c226be55cf91770e0b5c34964bc3/README.md) 仍定位为机器人、相机与遥操作 I/O 及 VLA 部署接口；安装示例测试环境为 Ubuntu 22.04、Python 3.10，另克隆 `third_party/openpi` 后以 uv 同步依赖，文档可用 `uv run mkdocs serve` 本地构建。本次核对 README，未验证各硬件驱动、外部分仓或性能数据。
- **不是「又一个 VLA 训练框架」**：论文定位是 **I/O 与部署编排**；训练仍多为 **bring your own stack**（导出后在外部 fine-tune，再载入权重闭环）。
- **延迟与 profiling 数字依赖具体中间件、相机路数、GPU 与策略**：项目页给出的与 **LeRobot** 的端到端延迟对比应视为**同配置下的一个数据点**，换硬件需自测。
- **许可与维护**：以 GitHub 仓库 LICENSE 与发布说明为准；**rio** 与 **rio-hw** 分仓，部署前需同时对照文档的版本矩阵。

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md) — 跨形态 VLA 适配与动作 chunk 语境
- [Teleoperation（遥操作）](../tasks/teleoperation.md) — 多设备采集与工程注意点
- [LeRobot](./lerobot.md) — 数据集与训练侧常用栈；与 RIO 导出/对照
- [Imitation Learning](../methods/imitation-learning.md) — 示范数据 → 策略的学习路径
- [Action Chunking](../methods/action-chunking.md) — 异步 chunk 推理与平滑控制
- [Unitree G1](./unitree-g1.md) — 论文表中人形平台之一

## 参考来源

- [RIO 仓库与论文归档](../../sources/repos/robot-io-rio.md)
- Ortega-Kral et al., *RIO: Flexible Real-Time Robot I/O for Cross-Embodiment Robot Learning*, [arXiv:2605.11564](https://arxiv.org/abs/2605.11564)
- [RIO 项目主页](https://robot-i-o.github.io/)
- [robot-i-o/rio（GitHub）](https://github.com/robot-i-o/rio)
- [RIO 文档站](https://robotio-docs.netlify.app/)（含 Station 配置、安装与 Ubuntu RT 参考）

## 推荐继续阅读

- Padalkar et al., *Open X-Embodiment: Robotic Learning Datasets and RT-X Models*, [arXiv:2310.08864](https://arxiv.org/abs/2310.08864) — 大规模跨本体数据聚合背景（与 RIO 动机中的「碎片化采集栈」对照阅读）
- [Physical Intelligence openpi](https://github.com/Physical-Intelligence/openpi) — 文档示例中与 π₀ 系训练管线对接的第三方栈（以各项目 README 为准）
