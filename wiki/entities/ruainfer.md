---
type: entity
project_id: ruainfer
project: https://github.com/RLinf/RUAInfer
code: https://github.com/RLinf/RUAInfer
tags: [robotics, infrastructure, inference]
status: complete
updated: 2026-12-14
original:
  - ../../sources/repos/ruainfer.md
sources:
  - ../../sources/repos/ruainfer.md
related:
  - ../methods/robot-software-integration.md
  - ../methods/vla.md
  - ./paper-lento-1.md
summary: "配置化启动并监督分角色的机器人推理服务，通过统一角色接口划分策略推理、定位和辅助模型。"
---

# RUAInfer：机器人使用智能体的多模型推理服务 | Multi-Model Serving for Robot-Use Agents

## 一句话定义

RLinf 的 RUAInfer 把推理按角色分成服务，配置后由进程监督器启动，再由客户端按角色调用；它不是机器人任务规划器、机械臂实时伺服或跨集群调度平台。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| RPC | Remote Procedure Call | 客户端调用角色服务的接口 |
| SDK | Software Development Kit | 客户端封装角色连接和请求 |
| VLM | Vision-Language Model | 可由推理后端承载的策略或辅助模型 |

## 为什么重要

多个角色有不同的峰值延迟、显存压力和可见信息。分开测量能判断瓶颈出在定位、策略解码还是服务间传输，而不是把所有等待都算到模型上。

## 核心机制

仓库提供 Lento 的 A800、H100、B300 配置，以及可插拔的后端和角色协议。策略、定位或分割等角色按实际配置启用；列出后端不意味着每个硬件存在可复现的闭环成绩。

## 源码运行时序图

[固定版本](../../sources/repos/ruainfer.md)静态核对 `cli/serve.py`、`orchestrator/launcher.py`、`supervisor.py` 和客户端角色模块。

```mermaid
sequenceDiagram
    autonumber
    participant S as ruainfer serve
    participant L as Launcher
    participant P as ProcessSupervisor
    participant R as 角色服务
    participant C as 客户端
    S->>L: 解析参数并转交配置
    L->>P: 注册并启动配置中的进程
    P->>R: 启动并等待就绪
    C->>R: 发现端点后发起角色请求
    R-->>C: 返回推理结果
```

## 工程实践与局限

README 的单卡 B300 闭环报告限定在 LIBERO-Dynamic、0.03 m/s、L1、3 种子共 120 回合：Lento-Async 59/120，Native PEAR 44/120。这个结果属于 RPent、RUAInfer、模型与配置的组合，不是服务库本身的任务成功率，也不等同于 Lento 报告的 Franka 延迟。应单独记载后端、模型、量化、观测和整回合口径；未在本库运行。

## 结论

RUAInfer 是可拆分和测量的模型服务层；机器人动作编排和跨集群传输由其他组件承担。

## 关联页面

- [机器人软件系统集成](../methods/robot-software-integration.md) · [视觉语言动作模型](../methods/vla.md)
- [Lento 1.0](./paper-lento-1.md)

## 参考来源

- [官方源码与核对记录](../../sources/repos/ruainfer.md)

## 推荐继续阅读

- [上游仓库及基准](https://github.com/RLinf/RUAInfer)
