# Claude Code Best Practice（shanraisshan/claude-code-best-practice）

- **类型：** GitHub 社区实践指南与配置示例
- **仓库：** <https://github.com/shanraisshan/claude-code-best-practice>
- **作者：** Shayan Rais（GitHub: shanraisshan；LICENSE 署名）
- **版本：** [82e4896eadffe4c72841c68def3e1b72cd68f3e3](https://github.com/shanraisshan/claude-code-best-practice/tree/82e4896eadffe4c72841c68def3e1b72cd68f3e3)，2026-12-25 06:32:23 UTC
- **许可证：** MIT（仓库 LICENSE；第三方链接、工具及服务各有独立许可和使用条件）
- **核验日期：** 2026-12-25
- **通读：** 已完成
- **核对范围：** 仓库 README 全文（610 行）、LICENSE、完整 Git 文件树；主工作流文档及实际天气示例的 command、agent、两个 Skill、SVG reference/examples、output.md 全文；RPI 与 cross-model 工作流文档全文；Skills/MCP 实践指南全文，以及 .claude/settings.json、.mcp.json 实际配置。对照 Anthropic 官方 Skills、Subagents 和 Hooks 文档的工具权限/预加载字段。其余独立专题报告、第三方课程、视频、外链及所有 hook 脚本未逐页通读；部分 raw 下载返回 HTTP 503，关键天气示例通过 Git 对象读取补齐；未执行 Claude Code、MCP、hook 或外部服务。
- **源码状态：** 文档、配置与示例公开；不是 Claude Code 宿主本身的源码，也不是机器人策略。
- **知识节点：** [Claude Code Best Practice](../../wiki/entities/claude-code-best-practice.md)

## 原始入口

- [README（固定版本）](https://github.com/shanraisshan/claude-code-best-practice/blob/82e4896eadffe4c72841c68def3e1b72cd68f3e3/README.md) — 功能索引、工作流比较、84 条技巧与学习入口。
- [Orchestration Workflow](https://github.com/shanraisshan/claude-code-best-practice/blob/82e4896eadffe4c72841c68def3e1b72cd68f3e3/orchestration-workflow/orchestration-workflow.md) — 模块关系及天气卡片示例。
- [Weather command](https://github.com/shanraisshan/claude-code-best-practice/blob/82e4896eadffe4c72841c68def3e1b72cd68f3e3/.claude/commands/weather-orchestrator.md)、[weather agent](https://github.com/shanraisshan/claude-code-best-practice/blob/82e4896eadffe4c72841c68def3e1b72cd68f3e3/.claude/agents/weather-agent.md)、[fetcher](https://github.com/shanraisshan/claude-code-best-practice/blob/82e4896eadffe4c72841c68def3e1b72cd68f3e3/.claude/skills/weather-fetcher/SKILL.md)、[renderer](https://github.com/shanraisshan/claude-code-best-practice/blob/82e4896eadffe4c72841c68def3e1b72cd68f3e3/.claude/skills/weather-svg-creator/SKILL.md)。
- [RPI](https://github.com/shanraisshan/claude-code-best-practice/blob/82e4896eadffe4c72841c68def3e1b72cd68f3e3/development-workflows/rpi/rpi-workflow.md) — Research、Plan、Implement 文档与分阶段验收。
- [Cross-model workflow](https://github.com/shanraisshan/claude-code-best-practice/blob/82e4896eadffe4c72841c68def3e1b72cd68f3e3/development-workflows/cross-model-workflow/cross-model-workflow.md) — 两终端人工交接共享计划。
- [官方 Skills](https://code.claude.com/docs/en/skills)、[官方 Subagents](https://code.claude.com/docs/en/sub-agents)、[官方 Hooks](https://code.claude.com/docs/en/hooks) — 以宿主文档为字段和权限的权威依据。

## 证据边界

仓库图示把 weather-fetcher 描述为预加载、无需另行调用；实际 agent 配置同时声明预加载且要求显式调用 Skill，二者不可混同。当前官方子代理字段为 tools/disallowedTools，示例使用 allowedTools，须按当前宿主核验；Skill allowed-tools 是预批准而非排除其他工具的沙箱。本次只做静态核查，不宣称模型运行成功、权限隔离有效或有任务收益数字。已提交的 output.md 是作者示例产物。
