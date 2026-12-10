---
type: entity
tags: [tool, benchmark, llm-agents, hku]
status: complete
updated: 2026-12-08
project_id: pi-rua
project: https://hku-sail.github.io/Pi-RUA/
code: https://github.com/hku-sail/Pi-RUA
summary: "Pi-RUA 将基准、任务、观测及动作协议和模型配置组合成可追溯的机器人智能体评测，支持互换执行环境。"
original:
  - ../../sources/repos/pi-rua.md
  - ../../sources/sites/pi-rua.md
sources:
  - ../../sources/repos/pi-rua.md
  - ../../sources/sites/pi-rua.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ./paper-uni-robot-agent.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# Pi-RUA: One Config, One Harness｜用同一套配置评测机器人使用智能体

## 一句话定义

Pi-RUA 是香港大学 SAIL 的机器人使用智能体（Robot-Use Agent，RUA）评测框架。它固定任务、观测、动作接口和提示配置，记录 Codex、Claude Code 或 Pi Agent 等运行时如何调用机器人工具。它不是 VLA 权重，也不是原始 Uni-Robot-Agent 论文的另一个名称：官方仓库注明继承该项目的基础架构和环境集成。

## 英文缩写速查

| 缩写 | 英文全称 | 在项目中的含义 |
|---|---|---|
| RUA | Robot-Use Agent | 调用工具控制机器人完成任务的智能体 |
| MCP | Model Context Protocol | 向运行时暴露机器人动作和观察接口 |
| SPL | Success weighted by Path Length | Habitat 导航中兼顾成功与路径效率的分数 |

## 为什么重要

比较模型、运行时和动作接口时，容易同时更改多个变量。Pi-RUA 把这些设置拆开记账，便于定位变化来自哪一层。

## 核心机制与流程总览

四类配置分别定义基准及其环境、任务与固定种子或初态、工具与观测协议、模型提供方；运行时、提示、技能和工具还可以按实验覆盖。预览先解析配置，不启动试验；正式运行冻结提示和技能，写出 `resolved_harness.json` 和 `harness_sha256`，启动后另存 `effective_harness.json`，记录实际能力。**同一个哈希只说明解析后的 harness 配置与所选素材一致，不锁定模型版本、任务、调度、仿真器或代码构建。**

```mermaid
flowchart TD
    A["基准 / 任务集 / 协议 / 模型"] --> B["解析 YAML，校验配置"]
    B --> C["冻结提示与技能，记录 harness 指纹"]
    C --> D["实验调度逐回合执行"]
    D --> E["运行时通过工具与仿真适配器交互"]
    E --> F["按有效、计划和无效回合分开汇报"]
```

## 源码运行时序图

`exp_runner` 生成冻结配置并生成 episode 输入；`pi_rua.run --episode-spec` 校验规格后，`interfaces.session` 调用 `assemble_session` 组装会话，`runtime.runner._run_agent` 运行后端并清理资源。有模型端点配置时经 ProviderGateway；下面省略部署监督和超时分支。

```mermaid
sequenceDiagram
    participant O as 实验调度
    participant E as Episode 入口
    participant S as Session 与后端
    participant T as 机器人工具及环境
    O->>E: 提交 EpisodeRunSpec 和冻结配置
    E->>E: 校验 JSON 和解析配置
    E->>S: 装配会话并启动选定运行时
    loop 机器人操作或导航
        S->>T: 调用可用工具
        T-->>S: RGB、本体反馈与动作结果
    end
    S-->>O: 写入回合产物和结构化结果
```

## 工程实践与评测

- 框架列出 10 项仿真集成，**标准结果只覆盖 5 项**：LIBERO 40、LIBERO-PRO 80、RoboTwin 2.0 50、RoboCasa 24、Habitat R2R-CE 100，共 294 回合；每任务固定一个种子或初态。主协议使用 RGB、本体感知与指令，不将仿真真值深度、物体姿态或任务判定器反馈提供给智能体。
- 作者报告 DeepSeek Flash 在 Codex 和 Pi Agent 下分别成功 135/294（45.9%）与 134/294（45.6%）；GPT-6.1sol 使用 Codex 成功 203/294（69.0%）。基准等权则为 47.7%、46.8%、70.2%。不同聚合不能混用；同一组固定试验也不能代表初态变化后的稳健性。
- 公开真机示例为 DeepSeek 控制双臂抓放，使用头部和双腕相机，视频为 8 倍速。它不是 294 回合统计的一部分，也不是实测时延或吞吐证明。

## 局限与风险

- `mcp_only` 限制框架暴露的工具，不代替机器人的限位、急停、工作区隔离和现场安全规程。复现比较时固定模型修订、任务初态和仿真版本，分别报告无效重试、成功率分母、动作工具调用、模型费用与耗时。
- 本次阅读固定提交并通过 19 项上游 CPU 测试，**没有**跑 GPU 仿真、调用模型或连接真机。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md)：将 runtime、工具和技能从某一具体模型拆开。
- [具身智能体基准评测](../methods/embodied-agent-benchmarking.md)：固定初态与观测契约，区分有效回合率和计划回合率。
- [Uni-Robot-Agent](./paper-uni-robot-agent.md)：上游基础执行框架，和 Pi-RUA 固定设置的多基准评测分别索引。
- [Agentic Robotics 路线](../../roadmap/depth-agentic-robotics.md)：用于 Stage 1 框架接口与 Stage 5 的协议对照。
- [仿真评测与基准路线](../../roadmap/depth-embodied-eval.md)：用相同任务和种子比较不同模型或执行框架，分别报告真机演示和仿真统计。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：以固定观测与动作工具契约支撑第三层仿真基准横向对照，分离模型、运行时与仿真器变量。

## 参考来源

- [官方文档核对记录](../../sources/sites/pi-rua.md) · [官方代码](https://github.com/hku-sail/Pi-RUA) · [原文版本和验证记录](../../sources/repos/pi-rua.md)

## 推荐继续阅读

先看[评测设置](https://hku-sail.github.io/Pi-RUA/dev/guides/evaluation-setting/)，确认数据分母和特权信息，再看[复现指南](https://hku-sail.github.io/Pi-RUA/dev/guides/reproducibility/)，补齐指纹覆盖范围外的环境、初态和模型证据。
