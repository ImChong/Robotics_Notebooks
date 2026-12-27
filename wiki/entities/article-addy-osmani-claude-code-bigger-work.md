---
type: entity
project_id: addy-osmani-claude-code-bigger-work-2026-12
original_url: https://x.com/addyosmani/status/2136723307953262903
tags: [blog, anthropic, coding-agents, software-engineering, agent-harness, verification]
status: complete
updated: 2026-12-27
summary: "Addy Osmani 的大任务工程委托实践：把目标与验收写清楚，以运行技能、反证评审、Stop hook、CI、明确权限和风险审阅闭环，结合 Claude Code 官方最佳实践；demo 性能不是通用基准。"
original:
  - ../../sources/blogs/addy-osmani-claude-code-bigger-work-2026-12-26.md
  - ../../sources/sites/anthropic_claude_code_best_practices_2026.md
sources:
  - ../../sources/blogs/addy-osmani-claude-code-bigger-work-2026-12-26.md
  - ../../sources/sites/anthropic_claude_code_best_practices_2026.md
related:
  - ../methods/coding-agent-verification-loops.md
  - ../concepts/coding-agent-orchestration-and-cognitive-oversight.md
  - ../methods/agent-skill-packaging.md
  - ./article-boris-cherny-claude-code-workflow-2026-12.md
  - ./claude-code-best-practice.md
---

# Addy Osmani：如何将更大任务交给 Claude Code

[作者原帖](https://x.com/addyosmani/status/2136723307953262903) · [原文文字镜像](https://www.nitter.cf/addyosmani/article/2136723307953262903) · [Claude Code 官方最佳实践](https://code.claude.com/docs/en/best-practices)

## 一句话定义

增加自主委托的范围时，人应该明确完成目标、验收证据和权限边界，而不是亲自指定所有操作步骤；让 agent 能独立验证、修复并提交可复核的成果。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CI | Continuous Integration | 自动测试及交付门禁 |
| PR | Pull Request | 变更审阅和合入入口 |
| E2E | End-to-End Testing | 实际运行链路验收 |
| MCP | Model Context Protocol | 外部工具与上下文接口 |
| CLI | Command-Line Interface | 命令行工具 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Addy Osmani |
| 日期 | 2026-12-26 |
| 类型 | Claude Code 使用经验文章 + 官方文档（独立来源） |
| 核对 | 12项原文正文、结语全部通过文字镜像读取；X 直连 HTTP 403，已检查镜像列出的 27 张 X CDN 正文配图（不含头像）；原站实时一致性未核实；官方文档 Markdown 全文已通读 |
| 代码 | 无独立论文或公开 benchmark；未修改用户环境或执行产品示例 |

## 为什么重要

大型改动的难点不只是生成代码，还在于定义正确任务、获取缺失信息、识别未验证的行为、控制资源及避免不可逆错误。把开发者从逐行监督转向目标和证据的监督，可以让更多可逆工作并行推进；但结果仍需独立验收。

## 核心原理：将 12 项建议组合成四个环节

| 环节 | 原文实践归纳 | 工程应用 |
|---|---|---|
| 任务可验证（1、5、6） | 固化启动及运行验证方式；隔离评审找反例；停止时执行必要测试 | 先确认应用能启动、测试能失败，并在 PR 记录真实输出 |
| 扩大目标（2、3、4） | 从单个故障升级为同类问题；用目标、限制和完成条件代替操作手册；先访谈关键需求 | 确定范围、数据和指标，保留偏离原设计的原因 |
| 减少人工重复（7、8、9、10） | 将重复纠正写成规则，明确自动模式边界；长任务云端执行，周期维护自动化 | 短规则、按需技能、独立分支，限制预算与权限 |
| 可审查交付（11、12） | 让代理准备 PR、处理检查与评论；优先复核最难回退的变更及未验证事项 | 查当前 head CI、改动范围、原始证据、人工最终决策 |

## 流程总览

```mermaid
flowchart TD
  req["人定义目标、限制、验收"] --> clarify["读取仓库与澄清关键需求"]
  clarify --> run["隔离工作区实施"]
  run --> check["实际入口、测试、差分证据"]
  check --> review["独立反证审阅"]
  review --> gate{"验收通过且范围正确？"}
  gate -->|否| run
  gate -->|是| pr["PR 与风险清单"]
  pr --> decide["授权方审阅与合入"]
  decide --> learn["复盘人工介入与规则更新"]
  learn --> req
```

这是依据原文与官方文档提炼的工程流程，不是 Claude Code 内部源码调用链。

## 工程实践

### 验证与权限是不同层次

- /run-skill-generator 用来记录启动及验证操作；/verify 侧重真正运行应用。测试通过不能证明程序成功启动或交互满足需求。
- /goal 是模型验收；Stop hook 在指定事件执行脚本，并可通过退出码2阻止停止，但有连续阻止上限和其他例外。官方当前文档说明没有工具调用的连续8次阻止后，第9次可被覆盖。需另设独立 CI/分支保护，不能用它代替合并门禁。
- CLAUDE.md 帮助模型理解规则；需要无例外的约束应当落实到 deny、sandbox、命令 hook 或管理设置。用户级 autoMode 与项目级权限配置有区别，不能假定自动模式绝不会犯错。
- 云会话可在本地电脑关闭后继续，本地 Remote Control 仍依赖活跃机器。云端 PR 自动修复与终端 /ship 的功能可用性不同，须按当前版本与官方文档核对，且不要默认把创建 PR 当成合并授权。

### 机器人研发中的迁移示例（知识库归纳，非作者实测）

一次 SDK 性能任务的可执行验收可以设为：固定工作区、硬件、输入以及控制周期，验证相同 API 输出、无新增测试失败，同时报告延迟分布和失败计数。开发过程允许自主选择实现，但传感器/执行器接口、真机安全边界与上线行为仍由人决定。独立复核应复跑同条件而不是只阅读第一位 agent 的结论。

## 示例与局限

作者的演示中，20,000 条 CSV 导出由约 3.2 s 降至约 40 ms（约80倍），12份崩溃报告的11份归因于两个根因。属于单个 demo：首尾耗时为作者实测，中间瓶颈贡献示意；输出仅在一组数据上对照、3/3测试通过，并保留同站名同分钟合并这一行为。12份崩溃报告是虚构输入，每周维护及四周结果是示意，非实际连续运行。不能外推至任意项目，也不是机器人推理加速结果。原文未公开完整测量配置和可复现对照。

运行技能、测试覆盖、权限规则和独立评审本身可能有遗漏。应优先检查数据删除、迁移、认证、计费、真机部署等难回退变更；审查 agent 自述不等于复现实验。官方文档持续更新，具体命令、版本、云端权限和定时功能以当前文档为准。

## 源码运行时序图

**不适用：** 文章与官方指导文档并非可运行的独立开源项目；没有可核验的 demo 仓库入口，本次未跑作者示例。

## 关联页面

- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [多 Agent 编码管理与认知把关](../concepts/coding-agent-orchestration-and-cognitive-oversight.md)
- [技能封装](../methods/agent-skill-packaging.md)
- [Boris Cherny 年末工作流](./article-boris-cherny-claude-code-workflow-2026-12.md)
- [Claude Code 社区实践库](./claude-code-best-practice.md)

## 推荐继续阅读

- [Claude Code 官方最佳实践](https://code.claude.com/docs/en/best-practices)
- [作者原帖](https://x.com/addyosmani/status/2136723307953262903)

## 参考来源

- [Addy 原文核查归档](../../sources/blogs/addy-osmani-claude-code-bigger-work-2026-12-26.md)
- [官方最佳实践归档](../../sources/sites/anthropic_claude_code_best_practices_2026.md)
