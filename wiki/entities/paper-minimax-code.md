---
type: entity
project_id: minimax-code
venue: "MiniMax Technical Report"
status: complete
updated: 2026-12-10
tags: [paper, minimax, coding-agents, harness, agent-infrastructure]
code: https://github.com/MiniMax-AI/minimax-code
project: https://code.minimax.io/about
summary: "MiniMax Code 将编码智能体的效率拆成 token 消耗、人类注意力和能力复用三个层面，在固定模型的评测中比较可验收工作量与成本。"
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agent-skill-packaging.md
sources:
  - ../../sources/papers/minimax-code-technical-report.md
  - ../../sources/repos/minimax-code.md
  - ../../sources/sites/minimax-code.md
original:
  - ../../sources/papers/minimax-code-technical-report.md
---

# MiniMax Code：面向智能体效率的执行框架工程 | MiniMax Code: Harness Engineering for Agent Efficiency

## 一句话定义

MiniMax Code 是编码智能体执行框架；技术报告把模型生成能力和框架的交付效率分开，在质量可比时衡量每单位 token、人工注意力或复用投入能交付多少工作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PTC | Programmatic Tool Calling | 在程序侧组织多次工具调用，只把需要的结果送回模型 |
| MCP | Model Context Protocol | 外部工具接入协议，工具定义可按需加载 |
| CLI | Command-Line Interface | 终端交互和无界面执行入口 |
| ACP | Agent Client Protocol | 代理与编辑器等客户端对接的协议 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 稀宇科技（MiniMax） |
| 资料 | MiniMax Code 团队技术报告，非同行评审论文 |
| 核对版本 | 报告评测使用 0.8.0；公开源码核对固定快照 0.8.5 |
| 代码许可 | 第一方默认 MIT；第三方组件保留各自许可 |

## 为什么重要

同一模型用不同工具表、缓存和验收流程完成任务时，评分相近不代表成本相近。机器人研发中，这套方法适合离线代码、日志和仿真产物的研发工作流；它不是机器人策略或真机安全控制器。

## 核心原理

1. **Token 层。** 延迟加载工具定义，只给模型当前所需的接口；让一轮压缩周期内的静态前缀保持稳定；通过 PTC 避免把整段中间结果反复送回模型。原始 token、缓存读取和计价加权量分别统计。
2. **注意力层。** Bunny 由一个协调器汇集工作线，把决策与主要结果交给人，而非让人频繁切换终端。作者以文本与会话切换估计注意力，不是录制真实用户办公时间。
3. **复用层。** 用[技能封装](../methods/agent-skill-packaging.md)、插件和 Mini Apps 固化已验证的流程。复用价值必须扣除编写、维护和每轮上下文开销；报告对该层主要提供分析模型与案例。
4. **质量门槛。** 将失败一并纳入开销统计，并用[编码智能体验证闭环](../methods/coding-agent-verification-loops.md)中的独立验收思路理解门槛；置信区间跨零不自动证明等效或非劣效。

```mermaid
flowchart LR
  A["任务、预算与独立验收器"] --> B["工具按需加载与缓存复用"]
  B --> C["协调器汇集中间工作与关键决策"]
  C --> D["以冻结验收器计量交付质量"]
  D --> E["质量合格后比较消耗"]
  D --> F["将已验证流程封装为可复用能力"]
  F --> B
```

## 评测与对比

| 设置 | 作者报告 | 读数边界 |
|---|---|---|
| 同一个 M4 检查点，8 个执行框架，230 项任务（表 15） | MiniMax Code 57.59%，Claude Code 58.18%；每分配任务的原始候选 token 为 20.68M 对 48.23M，少 57.1% | MiniMax Code 快照仅完结 229 项；token 分母仍是分配的 230 项。不含裁判或非 M4 辅助模型；不是实际账单或速度。 |
| 追加完整回合（附录 D.2） | MiniMax Code 完结 230 项后为 57.75%，比 Claude Code 低 0.43 个百分点，配对 95% bootstrap 区间为 −3.47 至 +2.61 | 区间允许一定幅度的下降；不能据此宣称无条件质量等同。 |
| 协调器/执行者（§4.4、附录 F.2） | 111 项任务、每项计划四轮；用 M4 协调器配两种 Flash 执行者，API 价格情景下较 M4 High + M4 Medium 加权成本低 55%–77% | 价格情景估算不是付款账单；平台故障排除，不同组有效任务轮数略有差异。 |

## 结论

同模型比较首先要复核验收质量，再决定哪种资源值得优化。

- 原始 token 降幅并不直接等于费用或延迟降幅。
- 协调器把人的决策集中到一个入口，但注意力节约仍需真实用户研究。
- 对成功工作流做复用时，把维护与上下文成本一并计入。

## 源码运行时序图

固定源码快照 [328e8f7](https://github.com/MiniMax-AI/minimax-code/tree/328e8f73de9aa993a94533d7f387b953cd0d0456)。核对的是普通 `mcode exec` 单会话路径，不把 Bunny 或桌面产品服务混进来。

```mermaid
sequenceDiagram
  participant User as 开发者
  participant Entry as cli/run-exec-command.ts
  participant Runner as headless/runner.ts
  participant Runtime as 本地 runtime adapter
  User->>Entry: 提交普通 exec 任务
  Entry->>Entry: 解析调用、工作区、配置与取消信号
  Entry->>Runtime: createTuiRuntime 初始化 headless 运行时
  Entry->>Runner: runTuiExec
  Runner->>Runtime: 检查访问、解析会话与模型
  Runner->>Runtime: 通过 coordinator.execute 运行会话轮次
  Runtime-->>Runner: 事件与终止状态
  Runner-->>User: 投影并编码结果，返回退出状态
```

## 工程实践

比较两套研发型智能体时，固定模型检查点、任务、输入、截止条件及独立测试，分开记录验收率、全部尝试的 token、人工审批与返工时间。先在隔离 worktree 和只读日志任务中验证，不给开发代理真机权限。

## 局限与风险

开放的是本地客户端及运行时（含 CLI、ACP、SDK 等），不代表模型权重、内部云执行器、桌面服务或评测全套已经开放。0.8.5 的静态源码核查不是对 0.8.0 评测的独立复现；本次未安装或调用远端模型。

## 关联页面

- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)：如何把真正通过测试的交付与模型自报成功分开。
- [技能封装](../methods/agent-skill-packaging.md)：如何按需提供可重用的任务说明和执行约束。

## 参考来源

- [技术报告原文核对](../../sources/papers/minimax-code-technical-report.md)
- [官方源码与发布边界](../../sources/repos/minimax-code.md)
- [官方产品页](../../sources/sites/minimax-code.md)

## 推荐继续阅读

- [官方架构说明](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/docs/architecture.md)：区分 CLI 中的本地运行时与未分发的产品服务。
