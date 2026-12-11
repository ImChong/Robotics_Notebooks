---
type: entity
project_id: neso
tags: [paper, robot-use-agent, reinforcement-learning, sim2real, manipulation]
status: complete
updated: 2026-12-10
arxiv: "2612.02557"
project: "https://molinx.com/research/neso/"
code: "https://github.com/molinx-ai/Neso"
summary: "以仿真中可验证的任务进展强化学习 27B 闭环机器人操作模型，并将成功轨迹蒸馏给 4B。"
original: ../../sources/papers/neso_arxiv_2612_02557.md
sources:
  - ../../sources/papers/neso_arxiv_2612_02557.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/robot-policy-learning.md
  - ../methods/sim2real-transfer-workflow.md
---

# Neso：以强化学习训练闭环机器人操作智能体 | Neso: Unlocking Robot-Use Capability in LLMs Efficiently via Reinforcement Learning

## 一句话定义

Neso 从图像、任务指令和本体状态直接调用末端操作工具，以仿真交互训练 27B 模型，再把成功经验迁移到 4B。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RUA | Robot-Use Agent | 通过具身工具观察和操作的智能体 |
| RL | Reinforcement Learning | 根据任务进展与结果更新策略 |
| SFT | Supervised Fine-Tuning | 用筛选后的轨迹监督微调 |
| MCP | Model Context Protocol | 公开运行框架的机器人工具连接 |

## 为什么重要

验证一个通用语言模型能否作为动作生成者直接操作，与让它只负责分解任务、再交给独立视觉运动策略是不同的范式。模型仍依赖回合框架和底层控制接口，并非直接发关节电流。

## 核心机制与流程

Neso-RL 用可验证进展缓解稀疏奖励，用抓取和放置等前置子任务组成树状课程，根据表现推进到完整任务。分阶段改变上下文使用和奖励粒度：后期由回合内步级信号更多转向完整轨迹反馈，结合停滞判定控制开销。27B 的约 18K 条成功多轮轨迹供 4B 监督蒸馏，随后再执行在线策略更新。

```mermaid
flowchart LR
    A["LIBERO-Spatial 交互与进展验证"] --> B["树状课程与分阶段训练"]
    B --> C["Neso 27B"]
    C --> D["筛选成功多轮轨迹"]
    D --> E["蒸馏至 4B 再做在线强化学习"]
    C --> F["观测、工具动作、反馈的闭环"]
    E --> F
```

## 工程实践

先核对仿真侧坐标系、末端动作接口与终止规则，再从小规模离线示范或回放检查观测顺序。将 LIBERO 原始及扰动套件、RoboDojo 和真机分开记录，并用逐动作推理延迟而非只报成功率评估频率上限。

### 源码运行时序图

官方仓库 `molinx-ai/Neso` 提供基准运行与评测脚本 `tools/run_mcp_server.py`、`neso/agent/harness/pipelines.py` 与 `neso/environments/mcp/server.py`（检出入口符号 `MCPLaunchConfig, _HTTPServer, MCPServer`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as tools/run_mcp_server.py
    participant HARN as neso/agent/harness/pipelines.py
    participant AGT as neso/environments/mcp/server.py
    participant MET as neso
    RUN->>HARN: Load benchmark manifest and task suite via main
    HARN->>AGT: Dispatch task observation and query MCPLaunchConfig
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 公开代码运行时序

```mermaid
sequenceDiagram
    participant R as 批量 rollout
    participant A as Codex 智能体框架
    participant M as Neso adapter 与 SGLang
    participant T as Robot MCP
    participant S as LIBERO 或 RoboDojo
    R->>T: 创建本回合工具服务和仿真环境
    R->>A: 启动隔离的回合配置
    loop 每轮观测与动作
        A->>T: 请求观测
        T->>S: 获取画面和本体状态
        T-->>A: 返回观测
        A->>M: 请求模型输出
        M-->>A: 返回末端工具调用
        A->>T: 执行工具
        T->>S: 推进环境
    end
    R->>R: 按任务指标写回合结果
```

## 实验与评测

- 27B 在同一训练任务套件 LIBERO-Spatial 从 0.2% 到 **70.6%**，4B 达 **71.6%**；同表 π₀.₅ 为 98.2%，并非原套件全面领先。27B 的 Plus/PRO Spatial 子集为 67.8% / 68.2%。
- RoboDojo 的双臂 ARX-X5 零样本 60.0% 是仿真中 General Pick-up 单任务，三任务平均 25.1%。OpenARM 真机 27B 是四项未见任务 **12/40**，不能混用分母。
- 数据集发布包含成功轨迹而非全部训练过程；“无需专家示范”指 27B 的机器人后训练，4B 仍有来自 27B 的轨迹监督。

- 4B 在原套件略高于 27B，但扰动套件不占优：LIBERO-Plus Spatial 为 **63.6% / 67.8%**，LIBERO-PRO Spatial 为 **59.2% / 68.2%**（顺序均为 4B / 27B）。在 RoboDojo 的 General Pick-up 上是 **8.7% / 60.0%**，三任务平均为 **2.9% / 25.1%**。这些数字不是两版的真机对照。 [官方评测表](https://github.com/molinx-ai/Neso#results)
- 已完成的 LIBERO-Spatial 回合中，4B 平均使用 21,564 token、交互 25 步，27B 则为 42,001 token、42 步。该结果描述的是成功完成回合的推理负担，不等于实际控制频率、端到端延迟或跨任务泛化。 [官方技术报告 §3.6](https://arxiv.org/html/2612.02557v1#S3.SS6)

## 与其他工作对比

对 [智能体操作策略](../methods/agentic-manipulation-policies.md) 而言，此工作把操作指令本身交给语言模型；与行为克隆策略按固定控制频率持续发动作的机制不同。公平比较应同时报告完成率、扰动降幅和每轮交互开销。

## 结论

同一动作接口上，可验证进展和课程训练能让通用语言模型学会部分闭环操作；评估的关键是区分套件内成绩、换环境表现和真机成功率。

## 局限与风险

训练仅覆盖一个仿真任务套件。接触密集任务需要单独核对逐动作等待时间和控制周期；当前少量真机迁移不足以证明普适性。公开仓库提供交互推理与批量评测入口，不等于完整 Neso-RL 训练流水线。两版模型卡均标 Apache-2.0，Neso-18K 数据卡标 MIT；不要将权重许可套用到代码仓库。

## 关联页面

- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [机器人策略学习](../methods/robot-policy-learning.md)
- [仿真到真机流程](../methods/sim2real-transfer-workflow.md)

## 参考来源

- [论文、代码与检查点归档](../../sources/papers/neso_arxiv_2612_02557.md)
- [官方项目页](https://molinx.com/research/neso/) · [4B](https://huggingface.co/molinx-ai/Neso-4B) · [27B](https://huggingface.co/molinx-ai/Neso-27B)

## 推荐继续阅读

- [Neso-18K 公开成功轨迹](https://huggingface.co/datasets/molinx-ai/Neso-18K)
