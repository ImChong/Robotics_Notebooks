---
type: entity
project_id: heron-worldrua
code: https://github.com/Noetix-Robotics/HERON-WorldRUA
repository_owner: Noetix-Robotics
tags: [repo, robot-use-agent, manipulation, benchmark]
status: complete
updated: 2026-12-25
original:
  - ../../sources/repos/heron-worldrua.md
sources:
  - ../../sources/repos/heron-worldrua.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./robodojo.md
  - ./xpolicylab.md
  - ./paper-worldrua.md
summary: "HERON-WorldRUA 是 RoboDojo Agent Track 榜单条目，配套公开适配器为 InnerLoop。Noetix 命名仓仍空，成绩来自仿真而非真机。"
---

# HERON-WorldRUA：RoboDojo 仿真操作智能体 | HERON-WorldRUA: RoboDojo Agent-Track Entry

## 一句话定义

RoboDojo 将 HERON-WorldRUA 映射到 InnerLoop：托管语言模型做规划，cuRobo 将末端运动目标转成 ARX X5 仿真的关节动作。

## 英文缩写速查

- **RUA**：Robot-Use Agent，机器人使用智能体。
- **IK**：逆运动学，根据末端目标求关节姿态。

## 为什么重要

同一榜单里的智能体与直接预测动作的策略，可能采用不同的规划等待、采样和评测时钟。不能从成功率推断实时性。

## 核心机制

按公开的 InnerLoop v1.5 适配器，评测指令、三路 RGB、关节状态和末端位姿进入策略服务；托管模型基于观测和本回合工作区生成运动请求；cuRobo 求解并检查轨迹，评测器按关节动作推进仿真。规划等待期间适配器返回 `wait`，不会推进物理时间。回合结束不向策略传回分数。

```mermaid
flowchart LR
  A["RoboDojo 指令与本体观测"] --> B["InnerLoop 策略服务"]
  B --> C["托管模型规划与本回合工作区"]
  C --> D["cuRobo 逆解与路径检查"]
  D --> E["ARX X5 仿真关节动作"]
  E --> A
```

## 实验与评测

[RoboDojo 官方榜单](https://robodojo-benchmark.com/leaderboard?bench=sim) 在 2026-12-15 记录 SCALABOT 的仿真 Agent Track 条目。排除 Open 的均值为 **85.87 分／82.81% 成功率**。官方页面列出普通泛化 73.00%、随机泛化 74.00%、精细 79.25%、长程 80.50%、记忆 98.00% 的成功率；泛化类别汇总为 73.50%，不用重复加权。未见可用于核验的真机成绩。

## 源码运行时序图

以公开 [InnerLoop 适配器提交](https://github.com/Akina2001/XPolicyLab/tree/fbaf8671551506010f1ded4585237f88f589273a/policy/InnerLoop) 为例；不是 Noetix 空仓里的运行路径。

```mermaid
sequenceDiagram
  participant R as eval.sh 与 deploy.py
  participant P as model.py 策略服务
  participant A as 本回合规划进程
  participant M as cuRobo 与仿真
  R->>P: get_action 提交已解码观测
  P->>A: 在回合内计划动作
  alt 规划中
    P-->>R: wait
    R->>P: 重问而不推进仿真
  else 有动作
    A->>M: 校核并生成关节轨迹
    P-->>R: 返回关节动作
    R->>M: take_action 消耗仿真步
  end
  R->>P: trial_end 不附结果
```

## 工程实践

把公开适配器版本、API 模型标识、可见输入、控制节拍和带等待的墙钟耗时分别记入复现实验。适配器 README 列的是 `arx_x5 / joint`、每服务一个环境；无可下载策略 checkpoint。

## 局限与风险

[Noetix 命名仓](https://github.com/Noetix-Robotics/HERON-WorldRUA) 核对时没有内容；[适配器 PR](https://github.com/XPolicyLab/XPolicyLab/pull/273) 与榜单可查，不等于指定仓已开源、评测快照一一对应，或完整系统可以离线复现。本次只静态核对，未调用 API 或运行仿真。

## 关联页面

- [WorldRUA](./paper-worldrua.md)：WURO-AI 的几何世界模型预演框架，独立于本 RoboDojo 榜单条目。

- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 纳入 RoboDojo Agent Track 榜单条目与规划等待口径对照
- [RoboDojo](robodojo.md) · [XPolicyLab](xpolicylab.md)
- [具身评测纵深](../../roadmap/depth-embodied-eval.md)

## 参考来源

- [官方榜单、命名仓和适配器核对记录](../../sources/repos/heron-worldrua.md)

## 推荐继续阅读

对照 [提交说明](https://github.com/XPolicyLab/XPolicyLab/pull/273) 中初版与 v1.5 的接口变化，以固定提交而非 PR 初始正文核对是否读取步数限制。
