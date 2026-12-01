---
type: entity
project_id: dobot-nexus
repo: https://github.com/dobotwam/dobot-nexus
code: https://github.com/dobotwam/dobot-nexus
tags: [dobot, vla, imitation-learning, offline-rl, robot-learning, deployment]
status: complete
updated: 2026-12-01
summary: "Dobot Nexus 用统一 Artifact 串联 π0/π0.5 训练、离线评估、策略服务与机器人桥接，已实现 BC、Memory 和 RECAP；Wan2.2 世界模型仍是设计。"
original:
  - ../../sources/repos/dobot-nexus.md
sources:
  - ../../sources/repos/dobot-nexus.md
related:
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ./lerobot.md
  - ./paper-pi05-open-world-vla.md
---

# Dobot Nexus：契约化的 VLA 训练和真机部署 / Modular VLA Training and Robot Deployment

## 一句话定义

越疆开源的 PyTorch 框架，用同一策略产物保存模型类型、输入输出规格和数据资产，再接到离线推理、服务或机器人执行链路。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 根据图像、指令和机器人状态生成动作 |
| BC | Behavior Cloning | 从记录的示范学习动作 |
| ACP | Advantage-Conditioned Policy | 以优势标签为动作提供条件 |
| DCP | Distributed Checkpoint | 用于训练恢复的 PyTorch 分布式检查点 |
| FSDP | Fully Sharded Data Parallel | 多 GPU 训练的分片机制 |

## 为什么重要

在训练目录里能预测动作，不等于在机器人端能执行。Dobot Nexus 的重点不是发明一个基础模型，而是让相机槽位、状态维度、动作维度和训练资产沿同一产物流转，并让模型、部署协议与硬件各自可替换。接入新模型无需中央注册表，YAML 的 `model.target` 指向符合框架接口的类或工厂。

## 核心原理

- **数据与策略分层。** 常规读入 LeRobot v2.1，v3 视频读取委托上游；发布版 14D 转换脚本可整理三相机和关节字段。离线 RECAP 需要 v2.1 元数据，不能把普通加载器能读的格式当成 RECAP 都支持。
- **三种策略训练路径。** BC 学示范动作块；Memory 使用冻结视觉编码器的特征与会话历史；RECAP 先训练独立 value、给回放打优势标签，再训练优势条件策略。不同路径不一定共用服务，例如 π0.5 Memory 走专用 WebSocket 会话。
- **产物分离。** Schema v2 Artifact 包括清单、配置快照、部署权重与声明资产（如归一化统计或 tokenizer）；可选的分布式训练恢复状态另存。外部模型仍需要对应 Python 包。

## 流程总览

```mermaid
flowchart LR
  DATA["LeRobot 图像、状态、指令和动作"] --> MODE["BC、Memory 或 RECAP"]
  MODE --> TRAIN["模型适配器和训练器"]
  TRAIN --> ART["Schema v2 Artifact：规格、权重及声明资产"]
  ART --> INFER["离线推理或策略服务"]
  INFER --> BRIDGE["适配相机、状态及动作规格的部署桥"]
  BRIDGE --> HW["本体接口：受控执行或 dry-run"]
  HW --> BRIDGE
```

## 源码运行时序图

以下展开官方 14D 双臂普通模式。GPU 端运行策略服务与桥接客户端，机器人主机的服务才持有硬件接口。

```mermaid
sequenceDiagram
  autonumber
  actor O as 操作员
  participant P as π0.5 WebSocket 策略服务
  participant C as run_openpi_client
  participant R as Dobot 双臂机器人服务
  O->>P: 指定已验证 Artifact，启动并预热
  O->>R: 准备本体并人工交接到模型模式
  C->>P: get_server_metadata 读状态和动作维度
  C->>R: 认证并校验本体握手规格
  loop 动作块闭环
    R-->>C: 相机和状态观测
    C->>P: build_openpi_obs 后调用 policy.infer
    P-->>C: 预测动作块
    C->>R: validate_actions 后发送配置的动作前缀
    R->>R: 开启执行才下发，dry-run 仅记录预测
  end
```

## 工程实践

[v1.0.0 发布说明](https://github.com/dobotwam/dobot-nexus/releases/tag/v1.0.0) 明确了新增的 ATOM D/W、XTrainer 配置与推理示例；多机型支持应按各自配置与硬件接口分别核对，不把双臂示例的动作维度套给其他机型。发布包不随附训练数据或预训练权重。

先用离线 Artifact 检查相机槽位、裁剪、色彩顺序、归一化、姿态起点和动作字段。官方样例分别覆盖 14D 双臂、18D ATOM 部署，以及独立的 24D ATOM DH 字段规范；策略内部向量宽度不是硬件动作规格，不能用填零或截断替代控制适配。先做离线检查和人工监护下的 dry-run，并保留急停和模式交接；dry-run 仍会初始化设备、读取状态。本次实测通过 18 个配置和本地协议测试，不构成实机验证。

## 局限与风险

- v1.0 实现 π0/π0.5 VLA 路径；Wan2.2 世界模型仍为设计和伪代码，动作条件 WAM 是后续方向。
- 机器人 TCP v2 的消息认证不等于链路加密。源码许可不自动覆盖上游权重、数据及硬件 SDK。
- 本次未训练模型、运行有权重的服务或连接真机；示例控制参数不能当作通用闭环频率或推理性能。

## 关联页面

- [视觉语言动作模型](../methods/vla.md) · [模仿学习与行为克隆](../methods/imitation-learning.md)
- [LeRobot](./lerobot.md) · [π0.5](./paper-pi05-open-world-vla.md)
- [VLA 纵深路线：部署与系统整合](../../roadmap/depth-vla.md)

## 参考来源

- [官方仓库与源码核对归档](../../sources/repos/dobot-nexus.md)

## 推荐继续阅读

- [官方架构与集成指南](https://github.com/dobotwam/dobot-nexus/blob/a45fa2cb9aa5b8e0ab97d3383b06147549f09d47/docs/nexus_architecture_and_integration_guide.md)
- [双臂部署指南](https://github.com/dobotwam/dobot-nexus/blob/a45fa2cb9aa5b8e0ab97d3383b06147549f09d47/docs/getting_started/05_deployment.md)
