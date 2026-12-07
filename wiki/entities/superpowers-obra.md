---
type: entity
tags:
  - llm-agents
  - coding-agents
  - skills
  - test-driven-development
  - software-engineering
  - methodology
status: complete
updated: 2026-12-07
related:
  - ./paper-wikiskill.md
  - ./ponytail.md
  - ./nuwa-skill.md
  - ./cangjie-skill.md
  - ./darwin-skill.md
  - ./mattpocock-skills.md
  - ./agent-skills-addyosmani.md
  - ./humanlayer-skills.md
  - ./hermes-agent.md
  - ./agent-reach.md
  - ./open-code-review.md
  - ./claude-code-game-studios.md
  - ./birdview.md
  - ./graphify.md
  - ../concepts/llm-wiki-karpathy.md
  - ../concepts/agentic-coding-software-fundamentals.md
  - ../../schema/ingest-workflow.md
  - ../../AGENTS.md
original:
  - ../../sources/repos/obra_superpowers_readme_reading_spw3.md
sources:
  - ../../sources/repos/obra-superpowers.md
  - ../../sources/blogs/fsck_superpowers_announcement_2025-10-09.md
summary: "Superpowers（obra/superpowers）是一套面向多种编码代理 harness 的可安装「技能 + 启动规约」方法论：在实现前推动澄清规格与设计评审，配合 git worktree、子代理实现与两阶段评审、以及强约束的 TDD 循环，与本仓库 Karpathy LLM Wiki 的 schema/ingest 规约在「把维护流程写成文件契约」上形成对照。"
---

# Superpowers（obra）

**Superpowers** 是 [obra/superpowers](https://github.com/obra/superpowers) 仓库及其插件分发形态的总称：把作者团队在实践中沉淀的 **编码代理软件工程流程** 拆成一组可检索、可版本化的 **skills**（通常以 `SKILL.md` 等为载体），并通过各 **harness**（Claude Code、Codex、Cursor、Gemini CLI、OpenCode 等）的安装入口，在会话启动或任务匹配时 **强制走既定工作流**，而不是默认「直接改代码」。

## 一句话定义

用 **可组合技能库 + 启动时行为契约**，把 **头脑风暴→设计确认→细粒度实施计划→（子）代理实现与评审→TDD→分支收尾** 固化成代理的默认软件工程管线。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LLM | Large Language Model | 大语言模型，常作高层任务/语言接口 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| ROS 2 | Robot Operating System 2 | 机器人系统集成与通信的常用中间件 |

## 为什么重要（对本知识库读者）

- **与「LLM 维护 wiki」同构的另一条轴：** [Karpathy LLM Wiki](../concepts/llm-wiki-karpathy.md) 强调 **持久 wiki 与 cross-reference**；Superpowers 强调 **持久技能与可验证工程习惯**（TDD、评审、worktree）。两者都试图把 **人类策展 + 机器执行** 写成 **可重复、可审计** 的文件结构。
- **对机器人代码与仿真栈开发的迁移价值：** 本仓库读者常在 **Isaac Lab / MuJoCo / ROS2** 等多仓库、长链路场景下并行实验；`using-git-worktrees`、分任务子代理与 **RED/GREEN** 节奏，有助于降低「单会话上下文里乱改多模块」的风险（仍以团队自己的 CI 与规约为准）。
- **生态位清晰：** 上游 README 明确技能集合与 **多 harness 安装差异**；贡献边界保守（不随意合并新技能），适合作为 **方法论参考** 而非未经验证的插件大杂烩。
- **与「软件基础技能图」分工：** [Agentic Coding 时代的软件工程基础](../concepts/agentic-coding-software-fundamentals.md) 讲人要保留哪些 **取舍判断**；Superpowers 讲代理默认走哪条 **交付管线**。有流程无判断，仍会把 vibe coding 加速进生产。
- **改码前架构可见性：** [Birdview](birdview.md) 可在 `brainstorming` / `writing-plans` 之间插入 **仓库 architecture map**，把计划文件列表与模块边界对齐后再进子代理实现。

## 核心结构

| 层次 | 内容 |
|------|------|
| **分发** | 主仓库 + [superpowers-marketplace](https://github.com/obra/superpowers-marketplace)；各环境命令见主仓库 README（Cursor：`/add-plugin superpowers` 等）。 |
| **启动契约** | 会话开始即引导阅读 **getting-started** 类技能，并声明 **「有 skill 则必须按 skill 执行」**（见发布文归纳）。 |
| **主干工作流（README「Basic Workflow」）** | `brainstorming` → `using-git-worktrees`（设计批准后）→ `writing-plans` → `subagent-driven-development` / `executing-plans` → `test-driven-development` → `requesting-code-review` → `finishing-a-development-branch`。 |
| **技能域** | **Testing**、**Debugging**、**Collaboration**、**Meta**（含 `writing-skills`）等；README 强调代理在任务前应 **检索相关技能**。 |
| **工程哲学** | TDD；系统化调试与验证；证据优先于口头完成声明；复杂度控制（YAGNI 等 README 表述）。 |

### 流程总览（概念级）

```mermaid
flowchart TD
  A[触发开发意图] --> B[brainstorming\n澄清目标与方案分段确认]
  B --> C[using-git-worktrees\n隔离分支/工作区]
  C --> D[writing-plans\n可执行任务拆解]
  D --> E{执行模式}
  E -->|并行子代理| F[subagent-driven-development\n实现 + 两阶段评审]
  E -->|批量检查点| G[executing-plans]
  F --> H[test-driven-development\nRED-GREEN-REFACTOR]
  G --> H
  H --> I[requesting-code-review]
  I --> J[finishing-a-development-branch\nPR / 合并 / 清理]
```

## 流程总览（README 七步）

`brainstorming` → `using-git-worktrees` → `writing-plans` → `subagent-driven-development` / `executing-plans` → `test-driven-development` → `requesting-code-review`（Critical 级问题阻断）→ `finishing-a-development-branch`；各步自动触发，图见上文「流程总览（概念级）」。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant C as Claude Code
  participant J as hooks.json
  participant H as run-hook.cmd 和 session-start
  participant K as using-superpowers
  C->>J: 读取 SessionStart 注册项
  C->>H: 启动 hook
  H->>K: 读取 SKILL.md 并转义文本
  K->>H: 返回技能说明
  H->>C: 输出 hookSpecificOutput.additionalContext
  C->>C: 将指引加入当前会话上下文
```

以 Claude Code 插件的 SessionStart 为例。hook 负责注入使用指引，具体技能由宿主读取和执行。

> 核对依据（2026-12-07，静态阅读）：[`obra/superpowers@22f0b463`](https://github.com/obra/superpowers/tree/22f0b463e7a5e579904dd6211a520321035526f7) 的 [`hooks/hooks.json`](https://github.com/obra/superpowers/blob/22f0b463e7a5e579904dd6211a520321035526f7/hooks/hooks.json)、[`hooks/run-hook.cmd`](https://github.com/obra/superpowers/blob/22f0b463e7a5e579904dd6211a520321035526f7/hooks/run-hook.cmd)、[`hooks/session-start`](https://github.com/obra/superpowers/blob/22f0b463e7a5e579904dd6211a520321035526f7/hooks/session-start)、[`skills/using-superpowers/SKILL.md`](https://github.com/obra/superpowers/blob/22f0b463e7a5e579904dd6211a520321035526f7/skills/using-superpowers/SKILL.md)。

## 工程实践

以下依据上游 README 通读归纳（推断处已标注）：

- **执行模式取舍：** `subagent-driven-development` 每任务一个新子代理并逐任务评审，最彻底；`executing-plans` 在当前会话内联执行、末尾整分支评审一次，最省 token。
- **计划粒度：** `writing-plans` 要求 2-5 分钟的小任务，含精确文件路径、完整代码与验证步骤；README 称计划需让"缺乏项目背景的初级工程师"也能照做。
- **出问题时：** 让代理调用 `diagnosing-superpowers`，读取会话转录并给出带证据的报告；多 harness 需分别安装，Hermes 等无压缩后钩子的环境长会话可能丢失启动引导。
- **（推断）用于机器人仓库：** 仿真/硬件相关测试往往慢或需设备，可先把 TDD 的 RED/GREEN 落在纯逻辑与单元层，再在计划中显式写出集成验证步骤。

## 常见误区或局限

- **误区：装插件等于自动变好。** 实质收益来自 **团队是否采纳同一套分支、测试与评审契约**；插件只降低「忘记流程」的概率。
- **误区：与本仓库 `AGENTS.md` / `schema` 等价替换。** 本仓库规约面向 **机器人知识 wiki**（ingest/query/lint、派生文件同步）；Superpowers 面向 **通用编码交付**；可对照借鉴，但 **目标与检查项不同**，不宜混为一谈。
- **局限：** 上游说明 **一般不随意接受新技能**；跨 harness 一致性维护成本高；具体技能正文以仓库内版本为准，本页不做逐 skill 摘录。

## 关联页面

- [Skills For Real Engineers（mattpocock）](mattpocock-skills.md) — **轻量可组合** 的日常工程技能（grill、CONTEXT.md、TDD）；与本页「重流程交付」对照
- [Agent Skills（Addy Osmani）](agent-skills-addyosmani.md) — **全 SDLC 25 技能包**；与本页、 mattpocock 构成选型三角（见上游 comparison.md）
- [HumanLayer Skills](humanlayer-skills.md) — **迭代代理维护环**（control-loop、GHA 调度）；与本页「单次交付管线」互补
- [Agent Reach](agent-reach.md) — 面向编码代理的 **外网读搜工具链脚手架**（与本页「软件工程流程技能」互补）
- [Open Code Review（Alibaba OCR）](open-code-review.md) — **垂直 code review CLI**；与本页 `requesting-code-review` 技能互补（管线 vs 时机）
- [graphify（Graphify Labs）](graphify.md) — **本地/仓库内** 多模态知识图技能（与本页「交付流程」互补）
- [Caveman](caveman.md) — **输出与记忆文件 token 压缩**技能（与本页「交付流程」互补）
- [Ponytail](ponytail.md) — **必要性阶梯减 LOC**（与本页「流程对」与 Caveman「措辞对」形成三角）
- [Hermes Agent](hermes-agent.md) — **常驻代理运行时**（网关、记忆/技能、cron；与本页「流程技能」互补）
- [Agentic Coding 时代的软件工程基础](../concepts/agentic-coding-software-fundamentals.md) — 吴恩达五项 SE 基础：转向 agent 的取舍语言，不是语法记忆
- [LLM Wiki（Karpathy 模式）](../concepts/llm-wiki-karpathy.md) — **持久结构化知识** 与 **人类策展** 的范式说明
- [WikiSkill（论文实体）](paper-wikiskill.md) — **持久 wiki + 可执行 skill** 共进化；与本页「技能文件交付」形成学术对照
- [Ingest Workflow](../../schema/ingest-workflow.md) — 本仓库 **ingest / query / lint** 操作规范
- [Claude Code Game Studios（CCGS）](claude-code-game-studios.md) — **游戏域** 49 代理 + 74 skills + `project.yaml` rigor；与 Superpowers 的 **通用交付管线** 对照
- [Articraft](./articraft.md) — 另一类 **agent + 规约文件 + harness** 的闭环（面向 3D 资产生成，与编码技能栈问题域不同但可类比）
- [Nuwa Skill](nuwa-skill.md) / [Cangjie Skill](cangjie-skill.md) — **蒸馏** 人与方法论为 skill；[Darwin Skill](darwin-skill.md) 可 **优化** 本类流程 skill 的 rubric

- [智能体技能封装](../methods/agent-skill-packaging.md)：了解可复用任务指引和资源。
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)：了解测试、复核和证据。

## 参考来源

- [Superpowers 仓库源归档（本站）](../../sources/repos/obra-superpowers.md)
- [Superpowers 发布文归纳（本站）](../../sources/blogs/fsck_superpowers_announcement_2025-10-09.md)
- [obra/superpowers（GitHub）](https://github.com/obra/superpowers)
- [obra/superpowers-marketplace（GitHub）](https://github.com/obra/superpowers-marketplace)

## 推荐继续阅读

- Jesse Vincent, *Superpowers*, [blog.fsck.com（2025-10-09）](https://blog.fsck.com/2025/10/09/superpowers/) — 设计背景、子代理压力测试与技能元叙事
- [Prime Radiant / Superpowers 通知页](https://primeradiant.com/superpowers/) — 版本与社区更新（官方入口，以站点为准）
