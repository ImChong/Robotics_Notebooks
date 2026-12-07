---
type: entity
tags:
  - llm-agents
  - coding-agents
  - skills
  - software-engineering
  - domain-driven-design
  - agent-infrastructure
status: complete
updated: 2026-12-07
related:
  - ./mattpocock-skills.md
  - ./mattpocock-grill-me-skill.md
  - ./mattpocock-setup-skills-skill.md
  - ../concepts/llm-wiki-karpathy.md
  - ../../schema/ingest-workflow.md
sources:
  - ../../sources/repos/mattpocock-skills.md
  - ../../sources/sites/skills-sh-mattpocock-selected-skills.md
  - ../../sources/repos/mattpocock-grill-with-docs.md
summary: "grill-with-docs 在 grilling 对齐同时调用 domain-modeling，边问边更新 GLOSSARY.md 与 docs/adr/，把 ubiquitous language 与架构决策写入仓库文件。"
original:
  - ../../sources/repos/mattpocock-grill-with-docs.md
---

# grill-with-docs（Matt Pocock Skill）

**grill-with-docs**（[skills.sh](https://skills.sh/mattpocock/skills/grill-with-docs)）在 [grill-me](mattpocock-grill-me-skill.md) 的 **grilling** 之上叠加 **`domain-modeling`**：对齐过程中 **即时** 更新 `GLOSSARY.md` 与 ADR，减少长 chat 重复解释术语。

## 一句话定义

**对齐 + 文档化**：同一轮 grilling 里把领域词与架构决策 **写进 repo**，服务后续 TDD/triage/架构 review。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ADR | Architecture Decision Record | `docs/adr/` 决策记录 |
| DDD | Domain-Driven Design | GLOSSARY 即 ubiquitous language 文件化 |
| LLM | Large Language Model | 执行双 skill 调度的 agent |

## 为什么重要（对本知识库读者）

- **与 LLM Wiki 同构：** [Karpathy LLM Wiki](../concepts/llm-wiki-karpathy.md) 把知识编译进 `wiki/`；grill-with-docs 把 **会话中的决策** 编译进 **`GLOSSARY.md` + ADR** — 适合 **应用代码仓**，也可借鉴到大型 monorepo 工具脚本命名。
- **本库维护：** Robotics_Notebooks 已有 `schema/` 与 ingest 规范；若在 **fork 的应用层** 用 agent 改代码，宜用本技能统一 **术语**（sim2real、WBC 等）再改实现。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["设计问题"]
    N1["grilling 追问"]
    N2["domain-modeling"]
    N3["GLOSSARY 与 ADR"]
    N4["共享理解"]
    N5["更新决策记录"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N1
    N4 --> N5
```

## 核心机制

| 调用 | 作用 |
|------|------|
| `grilling` | 设计树 frontier 追问 |
| `domain-modeling` | 挑战术语、lazy 创建 GLOSSARY/ADR、多 context 时 `GLOSSARY-MAP.md` |

## 源码运行时序图

**不适用**。技能提供带代码与领域文档核验的访谈流程，宿主负责工具调用。

> 核对依据（2026-12-07）：[`mattpocock/skills@3744ea92`](https://github.com/mattpocock/skills/tree/3744ea927a04433bce380acf70dcb4e7aa18c217) 的 [`skills/engineering/grill-with-docs/SKILL.md`](https://github.com/mattpocock/skills/blob/3744ea927a04433bce380acf70dcb4e7aa18c217/skills/engineering/grill-with-docs/SKILL.md)、[`skills/engineering/domain-modeling/SKILL.md`](https://github.com/mattpocock/skills/blob/3744ea927a04433bce380acf70dcb4e7aa18c217/skills/engineering/domain-modeling/SKILL.md)。

## 常见误区或局限

- **误区：替代 wiki ingest。** 应用仓 ADR **不能** 代替本站 `sources/` + `wiki/` 分层。
- **前提：** 先 [setup-matt-pocock-skills](mattpocock-setup-skills-skill.md) 配置 `docs/adr/` 路径（若尚未 scaffold）。

## 工程实践

遇到领域文档与代码不一致时记录差异。等用户明确术语或决策后，再更新既有领域文档。

## 关联页面

- [mattpocock/skills 总览](mattpocock-skills.md)
- [grill-me](mattpocock-grill-me-skill.md)
- [setup-matt-pocock-skills](mattpocock-setup-skills-skill.md)
- [tdd](mattpocock-tdd-skill.md) — 测试命名应读 GLOSSARY
- [Agent Skill Packaging · 智能体技能封装](../methods/agent-skill-packaging.md)：了解该双技能工作流如何作为可复用的智能体技能进行封装与调度。
- [Claude Code 动态多 Agent 工作流 / Dynamic Workflows and Task-Specific Harnesses in Claude Code](../methods/claude-code-dynamic-workflows.md)：参考面向复杂研发任务的智能体工作流编排与约束设计实践。

## 参考来源

- [官方仓库原始资料](../../sources/repos/mattpocock-grill-with-docs.md)

- [mattpocock/skills 归档](../../sources/repos/mattpocock-skills.md)
- [domain-modeling SKILL.md](https://github.com/mattpocock/skills/tree/main/skills/engineering/domain-modeling)

## 推荐继续阅读

- [course-video-manager CONTEXT.md 示例](https://github.com/mattpocock/course-video-manager/blob/076a5a7a182db0fe1e62971dd7a68bcadf010f1c/CONTEXT.md)
