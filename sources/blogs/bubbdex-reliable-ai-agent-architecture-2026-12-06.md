# Harness, Memory, Loops & Graphs: The Architecture of Reliable AI Agents

> 来源归档（ingest）；作者工程架构指南与经验总结，非独立论文、开源框架或已验证的量化基准。

- **标题：** Harness, Memory, Loops & Graphs: The Architecture of Reliable AI Agents
- **副标题：** How to design agents that preserve context, coordinate work, recover from failures, and produce results you can verify.
- **类型：** blog / X Article / agent-harness / software-engineering
- **作者：** bubbdex（`@bubbubbdex`；个人简介：`AI × agents × future tech | building, testing, sharing`）
- **原帖：** <https://x.com/bubbubbdex/status/2129596721445454323>
- **文章：** <https://x.com/i/article/2129562293901889536>
- **发布日期：** 2026-12-06 15:19:59 UTC（文章元数据 `created_at`/`modified_at` 为 15:19:58 UTC）
- **入库日期：** 2027-01-01
- **核对方式与范围：** X 原站直连受限，通过结构化原帖接口 [`api.fxtwitter.com/bubbubbdex/status/2129596721445454323`](https://api.fxtwitter.com/bubbubbdex/status/2129596721445454323) 获取同一作者、tweet ID（`2129596721445454323`）、Article ID（`2129562293901889536`）、标题及全部 179 个正文块与 23 个 `entityMap` 条目，**逐节通读引言、8 组件职责表及第 1–11 节全文**；核对并查看了封面图与 3 张静态配图；核对了 3 条嵌入推文的完整文本与元数据；3 段嵌入视频仅查看预览帧（未转写音频）。早期检索曾见第三方转载页面误标作者为 `@k1rallik`，已以原帖接口数据纠正归属，不采信转载站内容。未转存原文全文。
- **代码 / 数据 / 评测开放状态：** 文内未链接任何独立开源代码仓库、配套论文或公开评测数据集；贯穿全文的「用户邮箱大小写登录失败」为说明性工程示例。
- **通读：** 已完成

## 全文结构与核对要点（中文归纳）

作者提出可靠 AI Agent 并非单靠提示词或模型能力，而是由 8 项职责协同支撑：**Contract（任务契约）**、**Harness（执行框架）**、**Memory and state（记忆与状态）**、**Loops（反馈循环）**、**Graphs（依赖图）**、**Recovery（恢复与对账）**、**Verification（独立验证）**、**Learning（运行证据驱动的改进）**。作者明确指出这是职责划分，不要求拆成 8 个独立微服务，系统复杂度应随可识别的故障按需增长。

| 章节 | 英文标题 | 核心机制与关键设计 |
|---|---|---|
| §1 | Start with a contract the system can evaluate | 以 YAML 固化 `objective / constraints / acceptance / delivery`；严格区分**需求**与**工作假设**；避免在调查前写死过细文件清单；将「阻塞 / 预算耗尽 / 成功」设为不同终态 |
| §2 | Build a harness that makes the work observable | 运行时负责上下文投递、工具执行、权限强制与事件记录；结构化 JSON 区分 `environment_failure` 与业务断言失败；工具返回资源 ID、diff、exit code 与日志引用；凭证隔离等权限须由执行边界而非提示词保证 |
| §3 | Separate context, memory, state, and history | 区分四类信息归属（Context / Memory / Task state / Event history）；持久任务记录含 `confirmed / rejected / next / unverified` 以免重启后重复错误假设；记忆须具作用域、溯源与过期机制；共享状态须明确归属与版本/事务控制 |
| §4 | Design loops around evidence | 纠错环为 `Produce → Check → Interpret failure → Correct → Check again`；每条环须定义目标、动作、证据、失败反馈与停止条件；区分 **Success / Budget / Stall** 三类停止；按阶段选进度指标（如排查阶段排除假设即为进展）；停滞时重审诊断/环境/拆解/检查本身 |
| §5 | Use graphs to make dependencies explicit | 示例图：`Investigate → Reproduce → Implement → Verify ⇄ Implement → Prepare delivery → Approval`；并行前同时检查**数据依赖**与**副作用冲突**（同文件/数据库/独占会话）；交接传递紧凑工作包 YAML（`objective / artifact / criteria / known_limitations / requested_output`）而非全量对话；预先规定扇入合并与超时策略 |
| §6 | Return failed units without destabilizing successful work | 局部退回 YAML（`unit / verdict / reason / evidence / scope`），避免把文档等局部错误打回重写已验证代码与测试；仅当根因位于上游共享假设时才使下游结论失效；局部修复后仍须重新做组合验收 |
| §7 | Treat recovery as reconciliation | 对有外部副作用的动作区分 `Planned → Submitted → Confirmed` 与 `Outcome unknown`；未知结果须按稳定标识符向外部系统对账，结合幂等键与资源归属方约束防竞态重复；重启时核验假设是否因分支推进、人工修改、凭证过期、来源变更或判据更新而失效 |
| §8 | Make verification independent enough to be meaningful | 列出 5 类验证：Structural / Behavioral / Integration / Source / Judgment-based；换模型/工具互审仍须显式验收标准与证据；避免同一执行者自由改写实现、判据与最终裁决；审批须绑定被核验的精确版本 |
| §9 | Place human decisions where they change the outcome | 常规准备可自主推进，人工决策点放在授权、未决意图与高风险承担处；审批包需列拟议动作、版本、证据、剩余不确定性、预期后果与恢复选项；以错误后果、可检测性与可逆性而非模型自信度决定边界 |
| §10 | Turn operational evidence into tested improvements | 独立改进环：`Collect runs → Identify recurring failure → Establish likely cause → Propose a targeted change → Evaluate against representative cases → Adopt or reject`；避免每次事故都固化永久规则；评估须同时覆盖待修失败与须保留的成功案例，度量完整运行成本与人工返工 |
| §11 | Build the smallest complete system first | 最小完整起点含 7 要素：1 个任务契约、1 个 Agent、可复现环境、持久任务记录、有界纠错循环、验证命令、带证据的交付物；仅在出现明确故障/瓶颈时再加并行worker、持久编排与独立审查 |

## 嵌入推文与媒体核查

- **嵌入推文（均经 `api.fxtwitter.com` 核对文本与元数据）：**
  1. §3 嵌入 [`@karpathy`（2025-06-25）](https://x.com/karpathy/status/1937902205765607626)（引用 [`@tobi/status/1935533422589399127`](https://x.com/tobi/status/1935533422589399127)）：倡导用 *context engineering* 取代 *prompt engineering*，强调恰当填充上下文窗口并外加控制流、调度、验证与安全层。
  2. §4 嵌入 [`@adocomplete`（2026-12-03，22.4s 视频）](https://x.com/adocomplete/status/2128638993021710526)：介绍 *Advent of Claude 2026 - Day 3 - Claude Platform - Outcomes (beta)*——提交评分 rubric，由拥有独立上下文的 grader 评判并将反馈打回迭代直至通过或耗尽次数。
  3. §5 嵌入 [`@swyx`（2026-12-04，约 62.7 分钟视频）](https://x.com/swyx/status/2128724609763877013)：*Deep Dive on Grok Bot 1.0*（AI Engineer CODE，与 Lauren `@poteto` 及 `@mattyp` 讨论团队 bot 协作、独立 VM、skills 评分与 harness 职责）。
- **静态配图（已查看原图）：**
  - 封面图：标注 *CONTEXT ENGINEERING / Harness, Memory, Loops & Graphs: The Architecture of Reliable AI Agents*。
  - §1 配图：*Comparison: Single-Turn vs Agent Evaluations*（原文未标注出处；图示风格与 Anthropic 评测文章相似，仅作背景示意，不作为原帖独立证据）。
  - §8 配图：*Zooming Out: The Swiss Cheese of Quality*（自动评测、人工转写审查/早期试用、生产监控/A/B/用户反馈多层叠加；原文未标注出处，概念与本站归档的 [Anthropic《Demystifying evals for AI agents》](anthropic_demystifying_evals_ai_agents_2026-01-09.md)「瑞士奶酪模型」一致）。
  - §11 配图：怀抱编程书籍的动画插画梗图（无技术信息增量）。
- **嵌入视频（仅查看预览帧，未转写音频）：**
  - §3 嵌入 78s 视频切片（预览帧可见 `Robert / LangChain` 姓名贴）。
  - §5 嵌入 44s 视频切片（预览帧标题 *Extending existing tool calling agents is easy*，展示 Input → Middleware → LLM/Tools → Summarize → Output 结构）。
  - §10 嵌入 44s 视频切片（预览帧为 AI Engineer Code Summit 访谈画面）。

## 证据边界

- 全文是跨工具（ChatGPT、Claude、Grok Bot）的通用 Agent 工作流设计指南，**未给出受控实验数据、延迟/成本基准或可复现代码**。
- 文内两张评测/质量示意图未在正文标明原作者来源，引述时应与官方一手评测资料（如 Anthropic Engineering）分开对待。
- 涉及嵌入式/机器人实体系统时，软件工程层的“回滚/重试”不能直接等价于物理世界的安全恢复，须额外叠加实时控制与硬件保护边界。

## 对 Wiki 的映射

- [可靠智能体架构：Harness、记忆、循环与图](../../wiki/entities/article-bubbdex-reliable-ai-agent-architecture.md)
- 与已有资料对读：[Agent-first 软件工厂与 Harness Engineering](../../wiki/concepts/agentic-software-factory-harness.md)、[AI Agent 评测](../../wiki/concepts/ai-agent-evaluation.md)、[Lauren Tan 信任金字塔](../../wiki/concepts/agentic-coding-trust-pyramid.md)、[Anthropic《The components of agent memory》](anthropic_components_of_agent_memory_2026-11-06.md)。
