# Katelyn Lesse：The new set of problems for engineers to solve

- **作者原文：** <https://www.katelynlesse.com/blog/new-problems-for-engineers-to-solve>
- **作者：** Katelyn Lesse
- **日期：** 2026-10-25（作者网站日期）
- **原帖：** <https://x.com/katelyn_lesse/status/2114542280535318557>（2026-10-26 UTC；直接打开 X 失败，官方 [oEmbed](https://publish.twitter.com/oembed?url=https%3A%2F%2Ftwitter.com%2Fi%2Fstatus%2F2114542280535318557) 返回作者及短帖，正文以作者官网为准）
- **作者主页：** <https://www.katelynlesse.com/>（自述时任 Anthropic 平台工程负责人；这篇为个人观点，不是 Anthropic 官方技术发布）
- **作者关联文章：** [Secure agents: architecture and sandboxing](https://www.katelynlesse.com/blog/secure-agents-architecture-and-sandboxing)（2026-09-13）
- **核对范围：** 通读 10 月 25 日文章自前言、多 Agent 背景、四类工程难点至结尾，并通读作者引用的 9 月 13 日安全架构文章和其中架构图说明，核对作者主页、X 官方 oEmbed。未运行或测试任何产品。
- **通读：** 已完成

## 作者的核心观察

1. 持久 Agent 执行呈单实例、有状态、突发及等待，导致编排层要平衡恢复、冷启动和闲置成本，不能简单当作稳定无状态服务。
2. Agent 身份需可归因，人类凭据代办与 Agent 自主身份的权限和同意机制不同，长程多主体任务尤其难约束。短期工作负载身份只是已有起点，授权语义仍开放。
3. 未信任代码、网页、工具结果和跨 Agent 消息都可能传播错误指令或污染持久记忆。隔离执行与基础软件加固用于缩小影响范围，不应假定模型会自行拒绝所有注入。
4. 跨主体追踪要求记录不可被被监控 Agent 直接篡改；中止应停止执行并撤销权限。如何识别异常是尚未解决的问题，正常重试也可能与恶意尝试表现相似。

## 关联安全文章的进一步设计

作者建议将可信编排、持久状态、密钥与不可信代码执行分离；用外部受控代理按目的地向请求附加必要凭据，隔离环境不直接保存真实凭据。沙箱应独立、临时、有资源和时间边界；限制外发网络及 DNS，追踪和停止开关置于外部。作者区分容器、用户空间内核、微型虚拟机与完整虚拟机/专用主机的取舍，而非提供普适的性能基准或安全证明。

- 对 wiki 的映射：[多 Agent 系统的新工程问题](../../wiki/entities/article-katelyn-lesse-agent-engineering-challenges.md)。
