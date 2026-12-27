# How to hand Claude Code bigger work

- **作者：** Addy Osmani（@addyosmani）
- **类型：** 作者从实际开发工作出发的经验文章，非学术论文
- **日期：** 2026-12-26（原帖镜像显示 Dec 26）
- **原帖：** <https://x.com/addyosmani/status/2136723307953262903>；[文章入口](https://x.com/i/article/2135994655087202304)
- **核对范围：** 2026-12-27 原站网页抓取不可用、云端浏览器 HTTP 403；通过[作者原文的公开文字镜像](https://www.nitter.cf/addyosmani/article/2136723307953262903) 通读引言、12项建议、结语、可见命令/配置示例及图注。后续通过镜像列出的 X CDN 链接检查全部 27 张文章内容图（不计头像），不能确认镜像与原站实时逐字一致；未用中文转载代替作者文本。随后通读[官方最佳实践](https://code.claude.com/docs/en/best-practices)当前正文。
- **通读：** 已完成
- **官方文档归档：** [Claude Code 最佳实践](../sites/anthropic_claude_code_best_practices_2026.md)
- **代码状态：** 这是工作流文章；作者示范用 demo 结果非公开可复现基准，本次未运行 Claude Code、未改动用户的权限或调度设置。

## 主要观点归纳

- 以完整目标和客观验收指标替代微小、逐步命令；缺少需求时先读代码再做针对性访谈，保留决策记录。
- 将可启动、可检查的环境及测试装入可维护技能；重要逻辑做隔离的反证评审，用 Stop hook 触发可执行检查；测试失败与范围冲突时避免死循环。
- 反复纠正的约定写入短规则，不能违反的要求交给权限、sandbox、hooks 或分支保护；长期工作可用云任务、独立工作区和定时维护。PR 自动修复不等同于无条件授权合并。
- 优先人工审阅难回退的变更及未验证事项，收集以前必须人工介入的原因以改善下一轮委托。

作者举例：demo CSV 20,000 条的导出耗时约 3.2 s 降至约 40 ms（约80倍，作者称同输出），12个崩溃报告中11个归因到2个根因，剩1个未解释。仅为作者示范，设备、样本与统计协议不足以形成可推广的性能结论。

## 图示补充核验（2026-12-27）

- [导出耗时图](https://pbs.twimg.com/media/HaVJWfbaAAEAUO0.png)：作者标明小型 demo 的首尾时间是实际运行值，中间各级耗时下降幅度为示意，不能从图推断每个瓶颈的真实耗时。
- [审阅结果图](https://pbs.twimg.com/media/HaVOE55aEAAN3ff.jpg)：仅一组数据做输出等价对照，3/3 测试通过；同站名同一分钟合并为一行的原有行为保留。不同大小、第二组数据、异常值、内存、其他调用者尚未核验。
- [崩溃排查图](https://pbs.twimg.com/media/HaVI_3_a8AA6OTK.jpg)：12个崩溃报告系虚构输入；每周自动维护尚未运行。[周期任务图](https://pbs.twimg.com/media/HaVM9VpbwAAnilN.jpg) 的四周结果仅示意。

## 对 wiki 的映射

- [Addy 大任务实践](../../wiki/entities/article-addy-osmani-claude-code-bigger-work.md)
- [Coding Agent 验证闭环](../../wiki/methods/coding-agent-verification-loops.md)
