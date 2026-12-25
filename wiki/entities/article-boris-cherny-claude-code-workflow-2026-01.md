---
type: entity
project_id: boris-cherny-claude-code-workflow-2026-01
original_url: https://x.com/bcherny/status/2007179832300581177
tags: [anthropic, blog, coding-agents, software-engineering, agent-harness, verification]
status: complete
updated: 2026-12-25
summary: "Boris Cherny 2026 年 1 月分享本地与云端多会话并行、团队规则、计划模式、重复流程自动化、权限白名单以及端到端验证的十三项 Claude Code 实践。"
original:
  - ../../sources/blogs/boris-cherny-claude-code-workflow-2026-01-02.md
sources:
  - ../../sources/blogs/boris-cherny-claude-code-workflow-2026-01-02.md
related:
  - ./article-boris-cherny-claude-code-workflow-2026-12.md
  - ../methods/coding-agent-verification-loops.md
  - ../methods/claude-code-dynamic-workflows.md
  - ../concepts/coding-agent-orchestration-and-cognitive-oversight.md
---

# Claude Code 年初工作流：Boris Cherny 的 13 条实践（2026-01）

[X 原帖](https://x.com/bcherny/status/2007179832300581177) · [全文存档](https://threadreaderapp.com/thread/2007179832300581177.html)

## 一句话定义

Claude Code 创建者 Boris Cherny 在 2026 年 1 月 2 日（UTC）的个人工作流分享以**人工协调并行会话、规则复用和自动反馈**为核心，目的是减少反复切换、重复输入和手动测试的时间。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| CLI | Command-Line Interface | 本地终端操作入口 |
| MCP | Model Context Protocol | 接入外部工具和工作上下文 |
| PR | Pull Request | 变更、评审与合并的载体 |
| CI | Continuous Integration | 提交后的自动化构建与测试 |
| E2E | End-to-End | 从实际运行入口检验行为 |

## 为什么重要

| 核心信息 | 内容 |
| --- | --- |
| 作者 | Boris Cherny |
| 机构 | 人类智能（Anthropic），Claude Code 创建者的个人经验 |
| 日期 | 2026-01-02 UTC |
| 证据性质 | 自述工作流，无独立对照测评 |

代理生成代码只是交付的一环；规则积累、独立测试和权限明确能够帮助控制并行工作造成的遗漏与质量风险。

## 核心原理

| 原帖序号 | 实践 | 解决的问题 |
| --- | --- | --- |
| 1–2 | 本地五会话与云端五至十会话并行，手机可启动任务 | 多个事项同时推进，但仍由人协调会话 |
| 3 | 选用 Opus 4.5 推理模式 | 减少反复纠正，速度需合并看模型时间和干预时间 |
| 4–5 | 共享 CLAUDE.md，评审过程中补充团队规则 | 把一次犯错转化为后续约束 |
| 6 | 计划模式确认方案，再自动接受编辑 | 先收敛目标和实现方向 |
| 7–8 | 高频命令与专职子代理 | 复用操作流程及测试职责 |
| 9–10 | 工具后 hook 格式化、常见安全命令白名单 | 降低机械错误及频繁提示 |
| 11 | MCP 与 CLI 访问日常工程工具 | 补充代码之外的真实上下文 |
| 12–13 | 长任务后台验收、持续端到端测试 | 由实际结果决定修正或结束 |

### 流程总览

下图为作者描述的个人工作流，不是 Claude Code 内部运行时拓扑。

```mermaid
flowchart TD
    U["人分配任务与确认方案"] --> S["多个本地和云端会话"]
    C["版本化规则、命令和工具"] --> S
    S --> I["实现改动、Hook 格式化"]
    I --> V["独立测试代理或真实环境验证"]
    V -->|失败| I
    V -->|证据充分| P["交付 PR 供评审"]
    P --> R["把有价值的纠错沉淀回团队规则"]
    R --> C
```

## 工程实践

机器人学习代码的可迁移示例（本库建议，非作者实测）：将训练配置检查、观察向量和动作接口核对等高频工作做成可重复的命令或技能；并行子任务按独立目录或分支隔离，保留测试命令、策略版本和测试日志；验证者实际执行仿真入口，而非仅阅读实现。真实设备的上电、测试范围和发布审批另设边界。

## 局限与风险

- 多会话数是个人选择，并非最佳并发数或性能基准。
- 作者对验证提升质量的说法没有明确测量方法，不宜直接解释为机器人成功率提高。
- 个人设置与内部仓库的完整实现未公开，也没有该帖子专属源码；源码运行时序图不适用。
- 历史权限模式和模型版本不代表当前产品能力；权限白名单不等于所有操作自动授权。

## 关联页面

- [年末 Claude Code 工作流](article-boris-cherny-claude-code-workflow-2026-12.md) — 从会话管理过渡到持续项目编排的第二次分享。
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md) — 端到端独立验收。
- [Claude Code 动态工作流](../methods/claude-code-dynamic-workflows.md) — 任务专用的子代理编排。
- [多 Agent 编码管理与认知把关](../concepts/coding-agent-orchestration-and-cognitive-oversight.md) — 协调、分工和审查边界。
- [RSI 纵深路线 Stage 4](../../roadmap/depth-rsi.md) — harness 工程的历史对照，不是递归模型改进实验。

## 参考来源

- [原帖 15 帖文字核对归档](../../sources/blogs/boris-cherny-claude-code-workflow-2026-01-02.md)

## 推荐继续阅读

- [Claude Code 官方权限文档](https://code.claude.com/docs/en/permissions)
