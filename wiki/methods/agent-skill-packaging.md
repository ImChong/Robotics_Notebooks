---
type: method
tags: [agent, skills, workflow]
status: complete
updated: 2026-12-27
summary: "把可复用任务指引、工具约束与可选脚本组织成可按需加载的技能。"
sources:
  - ../../sources/sites/method-agent-skill-packaging-primary-20261126.md
  - ../../sources/sites/anthropic_claude_code_best_practices_2026.md
original:
  - ../../sources/sites/method-agent-skill-packaging-primary-20261126.md
related:
  - ../entities/agent-sprite-forge.md
  - ../entities/prompthub.md
  - ../entities/claude-code-best-practice.md
  - ../entities/pixelcore.md
  - ./agent-tool-use-interface.md
  - ./agent-planning-feedback.md
  - ../concepts/agentic-coding-software-fundamentals.md
---

# Agent Skill Packaging · 智能体技能封装

## 一句话定义

把高复用任务的触发描述、主流程和按需资源包装为可安装、可评测的目录。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| YAML | YAML Ain’t Markup Language | SKILL.md 的前置信息格式 |
| CLI | Command-Line Interface | 可选脚本的命令行接口 |
| API | Application Programming Interface | 技能步骤可能调用的外部接口 |

## 为什么重要

技能解决重复描述任务操作方式的问题：先暴露简短适用描述，仅在匹配时读取主指引，依赖资料按需打开；既减少上下文占用，也便于独立评测。

## 主要技术路线（核心机制）

把适用与不适用示例同时放进测试集；入口说明写清输入、输出、失败交代和核对点，细则材料放入 references。可选脚本应声明依赖，不能用元数据字段当成权限控制。

```mermaid
flowchart LR
  N0["读取技能元数据"]
  N1["判断任务是否适用"]
  N2["载入主指引"]
  N3["按需读取脚本与参考"]
  N4["在权限内验收结果"]
  N0 --> N1
  N1 --> N2
  N2 --> N3
  N3 --> N4
```

## 工程实践

以结构化机器人日志检查技能为例：一个主指引说明数据记录日期和来源为必需输入，再在需要时引用字段字典；在没有原始记录的负例中必须报告缺失，而不是自动生成样本。

## 局限与风险

规范验证关注名称、目录与前置字段，不验证事实准确性、可移植性或脚本安全。产品可能使用不同的发现及权限模型，跨客户端迁移前要重测。

## 关联页面

- [Agent Sprite Forge](../entities/agent-sprite-forge.md)：五项美术技能明确区分生成模型、确定性处理、验证与资产导出，并保留路由与费用记录。

- [PromptHub](../entities/prompthub.md)：管理多平台原生技能目录、来源指纹、版本与 copy/symlink 分发；本地只读 Prompt MCP 与实际执行权限分离。

- [Unity Codex Astra Games](../entities/unity-codex-astra-games.md) — 12 份技能与本地 MCP 桥接及四个 C# 工具，工作流提示与真正运行时接口分离。
- [Claude Code Best Practice](../entities/claude-code-best-practice.md)：通过天气示例区分技能预加载、显式调用及实际工具授权，避免将 Skill 说明当成权限沙箱。
- [Jane Street Socratic Tutor](../entities/janestreet-socratic-tutor.md)：仅用 Markdown 规定按掌握证据推进的教学流程，不需要独立运行脚本。

- [TeamAI CLI](../entities/tencent-teamai-cli.md)：以 Git 管理团队技能与工具配置，分发前仍需审查执行权限。

- [MiniMax Code](../entities/paper-minimax-code.md)：在执行框架中测量技能与插件的复用收益，并计入上下文和维护开销。

- [Pixelcore](../entities/pixelcore.md)：把创作说明、按需参考、引擎、脚手架和结果检查打包在同一个技能内。

- [onetake](../entities/onetake-motion.md)：以可测的画面承接、节奏和出框规则验收连续镜头的程序化动效。

- [智能体工具调用接口](agent-tool-use-interface.md)
- [Skill（机器人技能）](../concepts/skill.md) — 当工作流调用机器人时，可在执行层定义技能的启动条件和物理结果验收。
- [Agent Skill 封装 vs MCP 工具契约 vs CLI/SDK 调用接口](../comparisons/agent-skill-packaging-vs-mcp-cli-tool-interfaces.md)
- [规划与反馈执行](agent-planning-feedback.md)
- [智能体开发工程基础](../concepts/agentic-coding-software-fundamentals.md)

## 参考来源

- [Agent Skills：Specification 核读归档](../../sources/sites/method-agent-skill-packaging-primary-20261126.md)
- [原页面关联资料](../../sources/sites/anthropic_claude_code_best_practices_2026.md)

## 推荐继续阅读

- [Agent Skills：Specification](https://agentskills.io/specification)
