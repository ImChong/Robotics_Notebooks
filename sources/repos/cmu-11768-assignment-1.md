# CMU 11-768 Assignment 1 · 构建 Agent Harness

- **类型：** 课程作业与公开起步仓库
- **机构：** 卡内基梅隆大学（Carnegie Mellon University）
- **课程主页：** https://www.cmu-agents.com/
- **代码：** https://github.com/cmu-agents/assignment-1
- **固定版本：** [67498d87e36f7b45a2a4ce82d65d1139fb6a51c0](https://github.com/cmu-agents/assignment-1/tree/67498d87e36f7b45a2a4ce82d65d1139fb6a51c0)
- **作业原文：** [ASSIGNMENT.md](https://github.com/cmu-agents/assignment-1/blob/67498d87e36f7b45a2a4ce82d65d1139fb6a51c0/ASSIGNMENT.md)
- **许可证：** 截至 2026-12-26 未见 LICENSE/COPYING；公开可访问不等于获得开源许可。
- **核对范围：** 官方 README、完整 ASSIGNMENT、pyproject CLI 定义，以及 src/assignment/agent/base.py、code_agent.py、chess_tools.py 关键实现与公开测试契约；未运行付费 Modal 或外部模型，未完成学生 TODO。
- **通读：** 已完成

## 原文与实现摘记（自主总结）

- Part 1：构造共享 ReAct 循环，补模型提示、解析、工具调用与 skills 加载，在干净沙箱复查棋类应用修复；CLI 的 `assignment-code-agent` 指向 `assignment.cli:run_code_agent`。
- Part 2：上下文压缩对照，默认阈值例 6000，保留任务/系统约束及最新完整工具回合；历史审计日志与活跃 prompt 分离，摘要字数等受配置限制。
- Part 3：`assignment-play-chess` 指向 `run_chess_agent`，比较合法动作可见与不可见两种状态（两个模型、四次运行），无效着率不是棋力；模拟着法从 FEN 计算，独立于 live 状态；程序化工具受沙箱约束。
- 官方作业中的多项方法留空（NotImplementedError），不是完整可用策略；公开测试不等于隐含评分或真实任务通过。

## Wiki 映射

- [作业实体](../../wiki/entities/cmu-11768-assignment-1-harness.md)
- [课程归档](../courses/cmu-11768-ai-agents.md)
