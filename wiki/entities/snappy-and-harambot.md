---
type: entity
project_id: snappy-and-harambot
code: https://github.com/visnia-ai/snappy-and-harambot
repository_owner: visnia-ai
tags: [repo, robot-design, mujoco, robot-learning, simulation]
status: complete
updated: 2026-12-28
summary: "用机器人清单、CAD、BOM、设计检查、MuJoCo 训练、策略回放与硬件接口组织两款小型机器人。"
original: ../../sources/repos/snappy-and-harambot.md
sources:
  - ../../sources/repos/snappy-and-harambot.md
related:
  - ../methods/robot-model-description-workflow.md
  - ../methods/robot-simulation-integration.md
---

# Snappy & Harambot：可打印舵机机器人与 Robot Studio

## 一句话定义

把小型机器人从 CAD 零件和装配、物料、布线、物理模型到训练策略和实时仿真预览组织成可迭代的工程仓库。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CAD | Computer-Aided Design | 结构及几何 |
| BOM | Bill of Materials | 物料清单 |
| MJCF | MuJoCo XML Format | 仿真模型 |
| ONNX | Open Neural Network Exchange | 策略推理格式 |

## 为什么重要

将制造、模型和运行版本联系起来，而不是把好看的动画当成可制造、可控的机器人。两款机器人的任务和适配器不同，不应共享不匹配的权重。

## 核心机制

- Snappy v1 22 自由度：四条三关节腿、两条五关节爪臂；12/16 CAD BOM 1.18 kg。Harambot v1.1 19 个 HD-1910 舵机，BOM 模型 1.2115 kg、实称 1.200 kg（README 粗略写 1.3 kg），Pi 3 A+。
- `robot.toml` 注册模型、部件、检查报告、训练 adapter。Snappy 使用 `robogym`，Harambot 使用 `mico.studio_adapter:MicoRobot`，两者坐标轴约定也不同。
- Studio 由 FastAPI 和 React 前端支撑，训练和策略页使用真实仿真接口；Build/Checks 可以在未载入重型 adapter 时直接查看。PolicyStore 拒绝观测维度不兼容的 checkpoint。训练可本地或用户明确配置远程 GPU；后者冻结模型 bundle 以复核训练版本。
- 某些 skill handover 有姿态桥接，RobogymLiveSession 检测终止后可切到 get-up 并在稳定 0.5 s 后返回。该路径是仿真演示，不能外推真机安全。

```mermaid
flowchart LR
  A["CAD / BOM / 布线"] --> B["robot.toml 与 MJCF"]
  B --> C["设计检查"]
  B --> D["Robogym 或 Mico 训练"]
  D --> E["版本化 checkpoint"]
  E --> F["Robot Studio 仿真预览"]
  B --> F
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as Web 客户端
  participant S as studio.server
  participant R as Registry
  participant L as LiveSession
  participant P as PolicyStore
  participant E as Adapter 仿真环境
  U->>S: WS /ws/r/robot/live
  S->>R: 获取 RobotContext
  R->>L: 构造适配器会话
  U->>S: policy 与 command
  S->>L: set_policy / handle
  L->>P: load 对应 run / checkpoint
  loop 每个 env.dt
    S->>L: step
    L->>E: act(obs) 后 env.step
    E-->>L: 新 obs 与状态
    L-->>U: frame qpos / task
  end
```

## 工程实践

Python 3.12、MuJoCo、build123d，Studio 前端需先构建；`python -m studio --robot crab-hd1910-hang --no-services` 可作为本地仿真入口（默认回环）。远程训练、实际硬件操作另行授权与检查。首次接入先比对 MJCF、观测排序、权重训练版本及真实舵机编号。已核对 registry 发现 4 个可见项，其中两款目标机器人均通过实际函数断言；未进行全量仿真/训练/实机。

## 局限与风险

源码 MIT；Microduck、BAM 等第三方文件保留各自许可。作者设计文档中的 walk-v4 147M 步/20 分钟为特定旧结构和一次 GPU 训练，且最差舵机 RMS 达额定的 80%，不能表示新版结构或实机能持续承力。没有统一独立的全任务真机成功率；硬件 WebSocket 及远程服务与仿真模式需区分。

## 关联页面

- [机器人描述资产流程](../methods/robot-model-description-workflow.md)
- [仿真系统集成](../methods/robot-simulation-integration.md)
- [纵深路线](../../roadmap/depth-robot-modeling-digital-twin.md)：用实际机器人注册清单关联 CAD、MJCF、版本化策略和预览

## 参考来源

- [官方固定提交原文与源码索引](../../sources/repos/snappy-and-harambot.md)

## 推荐继续阅读

- [官方仓库](https://github.com/visnia-ai/snappy-and-harambot)
