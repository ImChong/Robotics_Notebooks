---
type: entity
project_id: boris-cherny-claude-code-workflow-2026-12
original_url: https://x.com/bcherny/status/2135821781680509089
tags: [anthropic, blog, coding-agents, software-engineering, agent-harness, verification]
status: complete
updated: 2026-12-25
summary: "Boris Cherny 2026 年 12 月分享 Projects 和云端代理编排、Auto Mode、验证技能、定时维护、目标导向提示、上下文工具、原则文档及自动评审，强调从人工会话管理过渡到持续工程委托。"
original:
  - ../../sources/blogs/boris-cherny-claude-code-workflow-2026-12-23.md
sources:
  - ../../sources/blogs/boris-cherny-claude-code-workflow-2026-12-23.md
related:
  - ./article-boris-cherny-claude-code-workflow-2026-01.md
  - ../methods/coding-agent-verification-loops.md
  - ../methods/claude-code-dynamic-workflows.md
  - ../concepts/software-singularity.md
  - ../concepts/agentic-software-factory-harness.md
---

# Claude Code 年末工作流：Boris Cherny 的 12 条实践（2026-12）

[X 原帖](https://x.com/bcherny/status/2135821781680509089) · [全文存档](https://threadnavigator.com/thread/2135821781680509089/)

## 一句话定义

2026 年 12 月 23 日（UTC），Claude Code 创建者 Boris Cherny 描述以**云端项目级委托、自动编排和可验证的持续改进**代替人工轮换终端会话的个人工作方式。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| CLI | Command-Line Interface | 作者在年末已较少使用的终端入口 |
| MCP | Model Context Protocol | 工具、数据与上下文接入协议 |
| CI | Continuous Integration | 定时优化、回归测试及代码评审的载体 |
| PR | Pull Request | 代码改动及其审查、跟进、审批的单位 |
| P90 | 90th Percentile | 文中 CI 优化目标使用的百分位时延 |

## 为什么重要

| 核心信息 | 内容 |
| --- | --- |
| 作者 | Boris Cherny |
| 机构 | 人类智能（Anthropic），个人工程经验 |
| 日期 | 2026-12-23 UTC |
| 证据性质 | 本人和团队自述，不是对照实验 |

核心变化不是多启几个模型，而是把分工与协调转移给项目级编排层，人保留目标、风险边界和关键架构判断。

## 核心原理

| 原帖序号 | 实践 | 工程价值 |
| --- | --- | --- |
| 1–2 | Projects / Slack Tag；除本机特有任务外用云端 | 从人工切换终端到代理协调多个子任务 |
| 3 | Auto Mode | 通过第二个模型处理工具权限判断，减少机械性确认 |
| 4 | 在项目中建立 verify skill | 让代理真实启动、测试和修复应用 |
| 5 | Routines 周期执行维护 | 清理废弃代码、模糊测试、处理 flaky tests、优化 CI 等 |
| 6 | 明确目标，不过度规定步骤 | 让代理自行选择执行路径 |
| 7–8 | 工作工具与 MCP；产品、设计、安全原则 | 提供必要上下文，使执行符合团队约定 |
| 9 | 评审、PR 跟进与审批自动化 | 减少交付积压，仍需定义审批责任 |
| 10 | 按可测指标优化 | 用真实测量驱动迭代 |
| 11 | 交互 Artifact、讲解视频 | 理解复杂系统及讨论设计取舍 |
| 12 | 委托更完整、更难的任务 | 从单一修复到持续处理某类问题 |

### 与 1 月工作流对照

| 维度 | 年初 | 年末 |
| --- | --- | --- |
| 多任务 | 人管理本地及网页会话 | Projects 编排子代理、需要人时升级 |
| 环境 | 本地与云端混合 | 云端为主，本机特有任务仍本地 |
| 权限 | 常用命令白名单 | 增加模型辅助分类，不等于无限授权 |
| 验收 | 真实环境验证、后台检查 | 可复用的分模块 verify 技能，配合 CI 和例行维护 |
| 任务粒度 | 明确方案、封装反复操作 | 面向验收目标、长期维护整个任务类别 |
| 人的角色 | 关注会话、方案和检查反馈 | 聚焦目标、架构、风险及例外 |

**数字口径：** 95% Projects 与 5% Slack Tag 是作者自述的个人使用分布，不是生产率，也不是所有用户分布。CI P90 小于 5 分钟、交互小于 500 ms 是原帖中的任务目标示例，并非测得的达标结果。

### 流程总览

```mermaid
flowchart TD
    U["人定义目标、约束和关键决策"] --> P["Projects 或 Tag"]
    P --> O["云端协调子代理"]
    R["定时维护 Routines"] --> O
    K["项目原则、工具和上下文"] --> O
    O --> G["受权限约束的实现"]
    G --> V["verify：实际运行和测量"]
    V -->|不达标| G
    V -->|证据充分| C["代码评审、PR 跟进"]
    C -->|需要人工判断| U
    C -->|满足交付规则| D["交付结果及后续维护"]
    D --> R
```

这是原帖做法的综合示意；不是内部软件源码调用链，也不表明每项工作都自动批准或发布。

## 工程实践

本库建议将训练与部署代码的验证职责区分开：云端任务可固定仿真版本、输入输出契约、模型检查点和测试种子，按计划重跑回归并记录结果；真实机器人测试要由明确授权的设备操作者和独立安全约束保障，不能用软件 CI 绿灯替代实机验收。产品、安全、设计原则应具体到允许操作范围、停止条件、回滚和证据要求。

## 局限与风险

- 95/5、内部评审自动化和效率提升均属于作者自述；未提供独立复测、错误率及成本数据。
- Auto Mode 是权限辅助机制，不是隔离证明；MCP 秘钥、私有数据以及审批须受权限和组织政策约束。
- 云端并不自动拥有本地 GPU、机器人及安全台架；按测量和资源条件选择执行环境。
- 原帖没有独立可运行项目源码或作者全套内部配置；源码运行时序图不适用。
- 持续软件维护与模型权重级 RSI 不同，不能据此推断策略训练或物理系统自主改进能力。

## 关联页面

- [年初 Claude Code 工作流](article-boris-cherny-claude-code-workflow-2026-01.md) — 人工协调并行会话的历史对照。
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md) — 验收仍是两版共同核心。
- [Claude Code 动态多 Agent 工作流](../methods/claude-code-dynamic-workflows.md) — 子代理编排及独立验证机制。
- [软件奇点](../concepts/software-singularity.md) — 同作者对产品开发和规划瓶颈的论述。
- [Agent-first 软件工厂与 Harness Engineering](../concepts/agentic-software-factory-harness.md) — 长期工作流的治理与质量门禁。
- [RSI 纵深路线 Stage 4](../../roadmap/depth-rsi.md) — harness 工程对照，不当作权重级 RSI。

## 参考来源

- [原帖 14 帖文字核对归档](../../sources/blogs/boris-cherny-claude-code-workflow-2026-12-23.md)

## 推荐继续阅读

- [Claude Code 官方 Skills 文档](https://code.claude.com/docs/en/skills)
- [Claude Code 官方 Routines 文档](https://code.claude.com/docs/en/routines)
