# Boris Cherny：2026 年末如何使用 Claude Code

- **类型：** blog（作者在 X 发布的连续帖，个人工程经验）
- **作者：** Boris Cherny（@bcherny，Claude Code 创建者）
- **机构：** Anthropic（个人分享，非正式基准报告）
- **发布日期：** 2026-12-23 19:36:09 UTC（北京时间 2026-12-24 03:36:09）
- **入库日期：** 2026-12-25
- **原文：** https://x.com/bcherny/status/2135821781680509089
- **全文存档：** https://threadnavigator.com/thread/2135821781680509089/
- **版本：** 原始 14 帖（引言、12 项建议、结语）
- **核对范围：** 通过公开的 FxTwitter API 核实首帖 ID、作者正文与 UTC 时间；通读 Thread Navigator 包含引言至结语的 14 帖原文文字，含提示示例、工具配置及目标数字。X 网页抓取失败；帖内演示图、交互 Artifact 与全部外链没有逐项展开。已核对官方 Desktop、权限、Skills、Routines 文档入口（不是对各手册全量研读）。
- **通读：** 已完成
- **源码可用性：** 不适用；作者经验帖未附对应的完整可运行工作流仓库；没有复跑其内部环境。
- **沉淀到 wiki：** [年末 Claude Code 使用经验](../../wiki/entities/article-boris-cherny-claude-code-workflow-2026-12.md)

## 研读摘要

相比年初的人工多会话协调，作者改用 Projects 做较大任务的子代理调度（自述 95% 工作通过 Projects，5% 通过 Slack Tag），除本机专属任务外迁移到云端。自动权限分类、可调用的验证技能、例行维护以及丰富上下文作为长任务的支撑；工作提示侧重结果而非微观步骤。作者仍然保留关键架构判断与复杂系统解释的互动。

十二项建议包括：Projects/Tag；云端执行；Auto Mode；在相关 .claude/skills/ 目录编写 verify；用 Routines 定期清理废弃代码、测试和优化；宽目标代替过细的命令序列；默认接入工作工具和 MCP；在仓库保存产品、设计、安全原则；代码评审、PR 跟进及审批自动化；基于测量做性能优化；将视频和交互 Artifact 用于代码理解与设计交流；扩大委托范围。性能目标示例是 CI P90 小于 5 分钟或特定页面交互低于 500 毫秒，均是提示中的目标数值，不是已经达成的实验结果。

核心不变量是可验证反馈。自动权限分类不是安全证明；作者的内部 PR 评审/批准比例是自述，未提供可审计覆盖率、独立评测或对照实验。软件维护的自动化与真实机器人硬件的安全控制必须区分。

## 关联原始资料

- [年初工作流](boris-cherny-claude-code-workflow-2026-01-02.md)
- [Claude Code 官方权限文档](https://code.claude.com/docs/en/permissions)
- [Claude Code 官方技能文档](https://code.claude.com/docs/en/skills)
- [Claude Code 官方定时任务文档](https://code.claude.com/docs/en/routines)
- [Claude Code Desktop 文档](https://code.claude.com/docs/en/desktop)
