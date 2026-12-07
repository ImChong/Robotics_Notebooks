---
type: entity
tags:
  - llm-agents
  - coding-agents
  - skills
  - test-driven-development
  - domain-driven-design
  - software-engineering
  - agent-infrastructure
status: complete
updated: 2026-12-07
related:
  - ./code-review-skill.md
  - ./find-skills-skill.md
  - ./vercel-agent-browser-skill.md
  - ./anthropic-frontend-design-skill.md
  - ./mattpocock-grill-me-skill.md
  - ./mattpocock-grill-with-docs-skill.md
  - ./mattpocock-tdd-skill.md
  - ./mattpocock-improve-codebase-architecture-skill.md
  - ./mattpocock-setup-skills-skill.md
  - ./mattpocock-handoff-skill.md
  - ./mattpocock-triage-skill.md
  - ./ponytail.md
  - ./nuwa-skill.md
  - ./cangjie-skill.md
  - ./darwin-skill.md
  - ./superpowers-obra.md
  - ./agent-skills-addyosmani.md
  - ./michael-denyer-pstack-claude.md
  - ./caveman.md
  - ./hermes-agent.md
  - ./sensenova-skills.md
  - ./humanlayer-skills.md
  - ./cad-skills.md
  - ./logo-design-skill.md
  - ./gsap-skills.md
  - ./video-shotcraft.md
  - ./agent-reach.md
  - ../concepts/llm-wiki-karpathy.md
  - ../concepts/agentic-coding-software-fundamentals.md
  - ../../schema/ingest-workflow.md
  - ../../AGENTS.md
sources:
  - ../../sources/repos/mattpocock-skills.md
original:
  - ../../sources/repos/mattpocock_skills_reading_readme_mp1.md
summary: "mattpocock/skills（Skills For Real Engineers）是 Matt Pocock 公开的日常编码代理技能库：通过 skills.sh 按需安装，以 grill 对齐、CONTEXT.md 共享语言、TDD/diagnose 反馈环与架构卫生技能对抗 vibe coding；与 obra/superpowers 的重流程交付形成轻量对照。"
---

# Skills For Real Engineers（mattpocock）

**Skills For Real Engineers** 是 [mattpocock/skills](https://github.com/mattpocock/skills) 仓库及其 [skills.sh](https://skills.sh/mattpocock/skills) 分发入口的总称：把作者在长期 TypeScript / 课程 / 产品工程实践中验证的 **代理技能**（`skills/**/SKILL.md`）公开为 **小步、可改编、可组合** 的规约，并通过 `npx skills@latest add mattpocock/skills` 安装到 Claude Code、Cursor 等 harness。

## 一句话定义

用 **按需安装的技能片 + 每仓库一次性 setup**，把 **对齐（grill）→ 共享领域语言 → 细粒度 TDD/诊断反馈 → 架构与 issue 卫生** 固化为日常编码代理的默认习惯，而不是依赖「包办全流程」的重方法论框架。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LLM | Large Language Model | 大语言模型，常作高层任务/语言接口 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |

## 为什么重要（对本知识库读者）

- **与 LLM Wiki 维护同构：** [Karpathy LLM Wiki](../concepts/llm-wiki-karpathy.md) 把 **知识编译进 `wiki/`**；本技能库把 **工程习惯编译进 `SKILL.md` + `CONTEXT.md` + ADR**。两者都服务 **人类策展 + 代理执行**，但对象分别是 **机器人知识** 与 **通用应用代码**。
- **与 Superpowers 的分工：** [Superpowers（obra）](superpowers-obra.md) 强调 **brainstorm → worktree → 子代理评审 → 强制 TDD 管线**；mattpocock/skills 更强调 **保留开发者控制权**、反对 GSD/BMAD/Spec-Kit 式「流程包办」，技能可 **自选组合**（README 自述 *Hack around with them*）。
- **对本仓库 agent 的直接价值：** 维护 Robotics_Notebooks 时大量 **ingest、派生文件同步、长 markdown 交叉引用**；`/grill-with-docs` 与 `CONTEXT.md` 可降低 **术语不一致导致的冗长解释**；`/tdd` 与 `/diagnose` 可迁移到 **脚本与 CI 工具链** 的修改场景（与 `make ci-preflight` 文化一致）。
- **命名注意：** 本库含 `productivity/caveman` 技能，与 [Caveman（JuliusBrussee）](caveman.md) **不同上游、不同实现**；二者都追求更短输出，宜对照选用而非混为同一插件。
- **与 Ponytail 的分工：** [Ponytail](ponytail.md) 压 **实现代码量**（必要性阶梯）；本库压 **对齐与反馈环**；可与 Superpowers 流程技能叠加选用。
- **判断框架对照：** [Agentic Coding 时代的软件工程基础](../concepts/agentic-coding-software-fundamentals.md) 解释 **为什么** 要对抗 vibe coding（取舍语言、数据架构、按阶段换架构）；本库技能是把那套判断 **编译进 SKILL.md**。

## 核心结构

| 层次 | 内容 |
|------|------|
| **分发** | GitHub 主仓 + [skills.sh/b/mattpocock/skills](https://skills.sh/mattpocock/skills)；安装器 `npx skills@latest add mattpocock/skills`。 |
| **每仓库 bootstrap** | `setup-matt-pocock-skills`：绑定 issue tracker（GitHub / Linear / 本地）、triage 标签词表、`CONTEXT.md` 与 `docs/adr/` 布局。 |
| **对齐层** | [`grill-me`](mattpocock-grill-me-skill.md)（通用）、[`grill-with-docs`](mattpocock-grill-with-docs-skill.md)（工程向：grilling + domain-modeling → `GLOSSARY.md` / ADR）。 |
| **反馈层** | [`tdd`](mattpocock-tdd-skill.md)（RED-GREEN 垂直切片）、`diagnose`（系统化调试环）、`prototype`（可抛原型验证设计）。 |
| **规划与卫生** | `to-prd`、`to-issues`、[`triage`](mattpocock-triage-skill.md)、`zoom-out`、[`improve-codebase-architecture`](mattpocock-improve-codebase-architecture-skill.md)。 |
| **Bootstrap** | [`setup-matt-pocock-skills`](mattpocock-setup-skills-skill.md)（issue tracker + 标签 + domain 布局，首装必跑）。 |
| **效率层** | `caveman`（极简沟通）、[`handoff`](mattpocock-handoff-skill.md)（会话交接）、`write-a-skill`（元技能）。 |
| **护栏** | `git-guardrails-claude-code`、`setup-pre-commit` 等 misc 技能。 |

### 流程总览（日常工程环）

```mermaid
flowchart TD
  A[开发意图] --> B[grill-me / grill-with-docs\n对齐需求与决策树]
  B --> C[CONTEXT.md + docs/adr\n共享领域语言与架构决策]
  C --> D{下一步}
  D -->|规格化| E[to-prd → to-issues\ntriage 标签流]
  D -->|实现| F[tdd\n垂直切片 RED-GREEN]
  D -->|缺陷| G[diagnose\n复现→最小化→修复→回归]
  D -->|理解代码| H[zoom-out]
  D -->|还债| I[improve-codebase-architecture]
  F --> J[handoff / caveman\n可选：压缩交接或输出]
```

## 核心机制

上游 README 的组织逻辑是 **四类失败模式 → 技能**：没对齐（grilling）、太啰嗦（共享术语文档）、代码不对（TDD / 诊断反馈环）、泥球架构（深模块与架构巡检）。上述日常工程环见前文「流程总览」。

## 源码运行时序图

**不适用**。README 说明技能安装后由宿主编码代理按任务加载。grill-me 是给宿主的交互指令，仓内脚本还服务于技能管理及个别模板，未见供整套 skills 独立执行的运行时。

> 核对依据（2026-12-07，静态阅读）：[`mattpocock/skills@3744ea92`](https://github.com/mattpocock/skills/tree/3744ea927a04433bce380acf70dcb4e7aa18c217) 的 [`README.md`](https://github.com/mattpocock/skills/blob/3744ea927a04433bce380acf70dcb4e7aa18c217/README.md)、[`skills/productivity/grill-me/SKILL.md`](https://github.com/mattpocock/skills/blob/3744ea927a04433bce380acf70dcb4e7aa18c217/skills/productivity/grill-me/SKILL.md)、[`scripts/list-skills.sh`](https://github.com/mattpocock/skills/blob/3744ea927a04433bce380acf70dcb4e7aa18c217/scripts/list-skills.sh)。

## 工程实践

- **首装顺序：** 先选安装通道（Claude Code 插件自动更新，或 skills.sh 复制可编辑文件，二选一以免重复），再在每个仓库跑一次 `/setup-matt-pocock-skills`。
- **日常节奏：** 改动前先 grill 对齐；写代码走 `tdd` 垂直切片；疑难 bug 走 diagnosing-bugs 的分阶段门控；上游建议每隔几天跑 `improve-codebase-architecture` 巡检。
- **README 与本站快照的漂移（上游 README 通读所见）：** 术语文档已称 `GLOSSARY.md`，`/diagnose`、`to-prd`、`to-issues` 对应 `diagnosing-bugs`、`to-spec`、`to-tickets`，并新增 `implement`、`wayfinder`、`retro` 等；上游按「用户调用 / 模型调用」分类，用户调用技能不再调用另一个用户调用技能。引用技能名时以上游当前 README 为准（推断：本页部分旧名在未来可能失效）。

## 常见误区或局限

- **误区：stars 高 = 适合机器人仿真栈开箱即用。** 技能正文面向 **通用应用工程**（TypeScript 生态、issue/PRD 流）；迁移到 **Isaac / MuJoCo / ROS** 时需重写 `CONTEXT.md` 词汇与反馈环（仿真步进、真机安全等不在上游默认范围）。
- **误区：与 [Caveman](caveman.md) 重复。** JuliusBrussee/caveman 是 **独立插件 + hook + MCP 压缩**；本库 `productivity/caveman` 是 **Matt Pocock 版极简沟通技能**，安装路径与能力集不同。
- **误区：可替代本仓库 `schema/ingest-workflow.md`。** ingest/query/lint 与 `make ci-preflight` 派生同步 **无等价 skill**；最多借鉴 grill/TDD 习惯，不能省略 wiki 健康检查。
- **局限：** 技能集合随作者迭代（含 `deprecated/`、`in-progress/` 目录）；跨 harness 行为以 skills.sh 安装结果为准；英文为主，领域示例偏前端/TS 课程工程。

## 关联页面

- [Code Review Skill（awesome-skills）](code-review-skill.md) — 专注 PR 四阶段代码审查、按需语言指南及差异风险预分析

- [Superpowers（obra）](superpowers-obra.md) — **重流程、可强制** 的编码交付技能库（worktree、子代理评审）
- [pstack-claude（Michael Denyer）](michael-denyer-pstack-claude.md) — poteto-mode 调度跨 harness 的架构、对抗评审、验证与 PR 管理流程
- [Agent Skills（Addy Osmani）](agent-skills-addyosmani.md) — **全 SDLC 技能包**（25 skills + 9 commands）；上游 [comparison.md](https://github.com/addyosmani/agent-skills/blob/main/docs/comparison.md) 与本页、Superpowers 三角对照
- [Ponytail](ponytail.md) — **少写代码** 必要性阶梯（与 grill/TDD 正交）
- [Caveman](caveman.md) — **独立上游** 的输出/上下文压缩插件（与本库同名 skill 对照）
- [Hermes Agent](hermes-agent.md) — 常驻代理运行时与 agentskills.io 互操作
- [SenseNova-Skills](sensenova-skills.md) — **办公产出** 向 Agent Skills（与本文 **编码工程** 技能互补）
- [HumanLayer Skills](humanlayer-skills.md) — **迭代代理维护环** 与控制论式 loop 设计（`<important if>`、GHA 调度）
- [CAD Skills](cad-skills.md) — **硬件/CAD/URDF** 垂直 Agent Skills（build123d STEP-first 与制造链）
- [Logo Design Skill](logo-design-skill.md) — 品牌视觉设计方向的专用 Agent Skill，补充通用编码技能目录
- [GSAP AI Skills](gsap-skills.md) — **Web 动效 / GSAP** 官方垂直 Agent Skills（timeline、ScrollTrigger、React cleanup）
- [video-shotcraft](video-shotcraft.md) — **Remotion 产品宣传片** 垂直 Agent Skill（镜头配方卡 + Ink Press 模板）
- [Agent Reach](agent-reach.md) — 外网读搜工具链脚手架
- [Agentic Coding 时代的软件工程基础](../concepts/agentic-coding-software-fundamentals.md) — 吴恩达技能图：有 agent 仍要懂取舍，不能把 vibe coding 当能力
- [LLM Wiki（Karpathy 模式）](../concepts/llm-wiki-karpathy.md) — 持久 wiki 知识编译范式
- [Ingest Workflow](../../schema/ingest-workflow.md) — 本仓库 ingest / query / lint 规范
- [Nuwa Skill](nuwa-skill.md) / [Cangjie Skill](cangjie-skill.md) / [Darwin Skill](darwin-skill.md) — 通用 skill 蒸馏/进化（与本库 **编码工程** 技能互补）
- [SkillCorpus](paper-skillcorpus.md) — 社区 `SKILL.md` 生态级策展语料与检索评测（对照精品垂直技能库）

- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)：了解技能被调用时的任务流程与反馈。
- [智能体技能封装](../methods/agent-skill-packaging.md)：了解任务指引、可复用资源与边界。

## 参考来源

- [mattpocock/skills 仓库源归档（本站）](../../sources/repos/mattpocock-skills.md)
- [mattpocock/skills（GitHub）](https://github.com/mattpocock/skills)
- [skills.sh 安装页](https://skills.sh/mattpocock/skills)

## 推荐继续阅读

- [find-skills（Vercel）](find-skills-skill.md) — 从 skills.sh 发现与本库相关的可安装技能
- [agent-browser（Vercel）](vercel-agent-browser-skill.md) — 浏览器自动化 CLI skill（ingest 页截图验证）
- [frontend-design（Anthropic）](anthropic-frontend-design-skill.md) — 反模板化 UI skill
- [Skills  Newsletter（aihero.dev）](https://www.aihero.dev/s/skills-newsletter) — 技能更新订阅（README 入口）
- [course-video-manager CONTEXT.md 示例](https://github.com/mattpocock/course-video-manager/blob/076a5a7a182db0fe1e62971dd7a68bcadf010f1c/CONTEXT.md) — README 引用的共享语言文档样例
- [obra/superpowers](https://github.com/obra/superpowers) — 对照「流程包办型」技能方法论
