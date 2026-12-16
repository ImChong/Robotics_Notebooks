---
type: entity
project_id: linker-lerobot
project: https://github.com/linkerbot-org/linker-lerobot
code: https://github.com/linkerbot-org/linker-lerobot
repository_owner: linkerbot-org
tags: [robot-learning, teleoperation, dexterous-hand, dataset]
status: complete
updated: 2026-12-16
summary: "在 LeRobot 0.6.1 上加入灵巧手与机械臂采集工作台、人工接管和携带硬件契约的训练部署流程。"
original: ../../sources/repos/linker-lerobot.md
sources:
  - ../../sources/repos/linker-lerobot.md
related:
  - ../tasks/teleoperation.md
  - ../methods/imitation-learning.md
  - ./lerobot.md
---

# Linker LeRobot：机械臂与灵巧手的采集、训练和部署 | Linker LeRobot

## 一句话定义

在 LeRobot 之上加入机械臂、灵巧手和遥操作适配，以及从浏览器采集、审阅到同工位部署的流程。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RTC | Real-Time Chunking | 处理异步推理时动作块前缀与执行衔接 |
| DAgger | Dataset Aggregation | 在策略遇到的状态采集人工纠正 |
| SLA | Spatial-Language-Action | 此仓库基于 π0.5 增加空间监督的策略 |
| RPC | Remote Procedure Call | 将推理服务与工位控制进程分开 |

## 为什么重要

采集时用手势原语可以减轻同时操作多指的负担，但导出的仍是关节级观测与动作，不是只存「捏合」标签。硬件契约把关节定义、手型、数据维度和预处理检查带到训练和部署，避免同维度却不同顺序的模型直接上机。

## 核心机制

Pico 或手柄控制机械臂，内置或自定义手势控制多指。收录流程含配置、录制、审阅、处理和导出。策略运行中可人工接管，完整回合导出带任务结果与逐帧干预标记；这些数据可用于 π0.5 RECAP 的价值估计与优势条件训练，和普通成功示范筛选不是同一路径。

```mermaid
flowchart LR
    A["遥操作或策略运行中接管"] --> B["记录图像、状态、动作及结果"]
    B --> C["审阅与数据导出"]
    C --> D["训练并保存预处理和硬件契约"]
    D --> E["核对目标工位后部署"]
    E --> A
```

### 源码运行时序图

固定提交中的控制与录制主路径，省略初始化和非控制线程。

```mermaid
sequenceDiagram
    participant L as ControlLoop
    participant R as Robot
    participant A as ControlArbiter
    participant E as 记录与诊断
    L->>R: get_observation 读反馈
    R-->>L: 返回状态及有效标记
    L->>A: observe 更新观测标识
    L->>A: resolve 按控制组仲裁
    A-->>L: 人工、策略或保持的目标与来源
    L->>R: send_action 下发（有效反馈且允许时）
    R-->>L: 返回实际下发信息
    L->>E: 保留目标、已发动作和来源
```

## 工程实践

- 手型号表包含 O6、L6、O20、L25 等条目，预设和接口需按工位核对；这不等于各型号都有相同驱动、手势或已完成真机验证。ETG 手套入口的文档只声明 O6 重定向，且厂商 SDK 不随仓分发。
- 人工接管会锁定对应控制组。松开 Grip 不是自动归还控制权；显式归还后，还要有满足时效的新策略命令。部署验收应分别记录动作来源、超时和是否实际下发。
- README 报告在较早的 LeRobot 0.4.2 环境，用 32 个固定案例、每案 10 步去噪，BF16 最终动作逐位一致；这是与 OpenPI JAX 的数值对齐，不是机器人任务成功率。
- 建议先用 mock 验证数据字段与关节映射，再独立验证实机反馈、限值和停止行为。此次只做静态核对。

## 局限

这是下游集成，不是 Hugging Face 上游发行版，也不是无条件兼容各类手臂或触觉设备的通用接口。仿真平台标为待发布；厂商 SDK 和实机验证另需准备。软件仲裁不等价于经过认证的硬件安全停机。

## 关联页面

- [LeRobot 上游](./lerobot.md) · [遥操作](../tasks/teleoperation.md) · [模仿学习](../methods/imitation-learning.md)

## 参考来源

- [一手资料与版本](../../sources/repos/linker-lerobot.md)
- [控制循环](https://github.com/linkerbot-org/linker-lerobot/blob/3380af27097d3d869d44bd1ac2e2343cf511eaa1/src/linker_lerobot/recording/control_loop.py) · [控制权仲裁](https://github.com/linkerbot-org/linker-lerobot/blob/3380af27097d3d869d44bd1ac2e2343cf511eaa1/src/linker_lerobot/recording/arbitration.py)

## 推荐继续阅读

先看[采集指南](https://github.com/linkerbot-org/linker-lerobot/blob/3380af27097d3d869d44bd1ac2e2343cf511eaa1/docs/tutorials/02-web-data-collection.md)，再看[硬件契约实现](https://github.com/linkerbot-org/linker-lerobot/blob/3380af27097d3d869d44bd1ac2e2343cf511eaa1/src/linker_lerobot/hardware_contract.py)。
