---
type: entity
project_id: eai-lab
code: https://github.com/8cheh/EAI-Lab
repository_owner: 8cheh
tags: [repo, simulation, mujoco, behavior-cloning, ppo, robotics-education]
status: complete
updated: 2026-12-28
summary: "用 Godot 桌面前端连接 FastAPI/MuJoCo 后端，集成运动学、规划、RGB-D、示教、行为克隆、PPO 与实验回放。"
original: ../../sources/repos/eai-lab.md
sources:
  - ../../sources/repos/eai-lab.md
related:
  - ../methods/robot-simulation-integration.md
  - ../methods/robot-policy-learning.md
---

# EAI-Lab：具身智能教学仿真实验室

## 一句话定义

面向教学的单机桌面环境，用一个 MuJoCo 物理后端贯通示教采集、基于状态的策略训练、闭环仿真及数据验收。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| BC | Behavior Cloning | 行为克隆 |
| PPO | Proximal Policy Optimization | 强化学习训练 |
| TCP | Tool Center Point | 工具中心点 |
| RGB-D | RGB and Depth | 彩色与深度图像 |

## 为什么重要

把物理世界状态、模型训练及渲染的责任拆开。能生成示教文件、降低损失、载入模型，不代表策略实际成功搬动物体。

## 核心机制

- Godot 前端经 REST/WS 与 FastAPI 通信，MuJoCo 唯一物理状态；物理 dt=2 ms（500 Hz），默认控制 100 Hz（每控制 5 物理步），状态推送目标 30 Hz。源码 round(100/30)=3 个控制 tick 发布一次，预期约 33.3 Hz，非实际测量。
- 独立渲染线程使用快照化的 MjData，复制状态后锁外渲染。颜色/轮廓/深度目标识别为教学算法，非开放词汇通用视觉。
- BC 数据模式：13 维 q6+TCP位置3/欧拉角3+夹爪1，或加 qd6 为 19；task_state 32/38 维追加六维旋转表达、接触标记、物体与目标位置、相对特征等。任务态直接读取仿真物体位置，不是仅靠 RGB-D 的实机观测。输出 7 维关节/夹爪，支持 raw、前瞻 delta_q、next_q；默认兼容 proprio/raw，`Laboratory.training_start` 使用新版推荐 task_state/delta_q/10Hz、80 epochs，缺任务上下文时回退。
- 推理时暂停自动引擎推进，`model_infer` 读取 snapshot、runner.build_obs/act/decode_action，按控制频率插值推进物理；有任务时 TaskEvaluator 判定最终成功，5 次持续满足可提前结束，回合记录动作和观测。
- 自实现 PPO 用 RLEnv 直接步进 Simulator（reach/push 等任务），不依赖桌面实时渲染。

```mermaid
flowchart LR
  A["Godot 客户端"] <--> B["FastAPI HTTP / WebSocket"]
  B <--> C["Laboratory 门面"]
  C --> D["MuJoCo 物理 / 控制"]
  D --> E["RGB-D 与示教记录"]
  E --> F["BC / PPO 训练与模型"]
  F --> C
  D --> G["任务评估与回放"]
  G --> A
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as Godot / REST 用户
  participant M as main.py / create_app
  participant L as Laboratory
  participant P as BCTrainer / PolicyRunner
  participant S as Simulator
  U->>M: 请求 training/start
  M->>L: training_start
  L->>P: BCTrainer(demos,cfg).start
  P-->>L: 训练进度与 checkpoint
  U->>M: model inference
  M->>L: model_infer
  loop 策略步
    L->>S: snapshot
    L->>P: build_obs / act / decode_action
    P-->>L: 关节及夹爪目标
    L->>S: 插值步进物理
    S-->>L: 状态与任务评估
  end
  L-->>U: 回合结果及回放
```

## 工程实践

官方 Windows 10/11、Python 3.12、Godot 4.7.2，后端默认 127.0.0.1:8765，`Scripts/start_project.bat` 管理启动。后端真实代码的 4 个观测维度模式断言已通过。历史 11/20 E2E 验收 9/9 而 60 步 BC 推理物体位移 0、任务失败；演示采集 2689 帧并不意味着模型掌握完整任务。当前代码已使用 TaskEvaluator 的结果，不能套用旧的 >3 cm 位移标准。当前最终完整训练效果尚未复测。

## 局限与风险

MITNC-1.0 是自定义授权，排除特定主体并保留权利，非 OSI 开源；README 提示商用联系，具体授权需核对 LICENSE。仅教学仿真、未验证真实硬件与非 Windows 桌面；IDE 子进程以用户权限执行、无沙箱，API 无鉴权，不应对不可信网络暴露。历史验证报告不能当作当前提交的独立复测；当前任务态 BC 依赖仿真真值语义。

## 关联页面

- [机器人仿真集成](../methods/robot-simulation-integration.md)
- [机器人策略学习](../methods/robot-policy-learning.md)
- [纵深路线](../../roadmap/depth-robot-modeling-digital-twin.md)：教学仿真的物理权威、渲染线程、状态推送和学习闭环验收

## 参考来源

- [官方固定提交原文与源码索引](../../sources/repos/eai-lab.md)

## 推荐继续阅读

- [官方仓库](https://github.com/8cheh/EAI-Lab)
