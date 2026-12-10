---
type: entity
project_id: k-dense-ai-scientific-agents
code: "https://github.com/K-Dense-AI/scientific-agents"
tags:
  - engineering-tools
  - caa-cfd
  - engineering
status: complete
updated: 2026-12-10
summary: "Scientific Agents（K-Dense-AI/scientific-agents）是以 AGENTS.md 配置集合教代理按资深科学家/工程师方式思考，属于专业人设与工作规则示例，不是专用 CAE 求解器"
sources:
  - ../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md
  - ../../sources/repos/k-dense-ai-scientific-agents.md
original: ../../sources/repos/k-dense-ai-scientific-agents.md
---

# Scientific Agents（K-Dense-AI/scientific-agents）

## 一句话定义

Scientific Agents（K-Dense-AI/scientific-agents）是以 AGENTS.md 配置集合教代理按资深科学家/工程师方式思考，属于专业人设与工作规则示例，不是专用 CAE 求解器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CFD | Computational Fluid Dynamics | 计算流体力学证据或流程 |
| CAD | Computer-Aided Design | 参数化工程几何设计 |
| AI | Artificial Intelligence | 辅助设计或研究的人工智能能力 |

## 为什么重要

对 CAE 自动化而言，代理能否稳定完成任务，取决于工程步骤是否清楚、工具边界是否明确、结果是否保留可审查证据。以 AGENTS.md 配置集合教代理按资深科学家/工程师方式思考，属于专业人设与工作规则示例，不是专用 CAE 求解器。

## 核心原理

**项目自身范围：** Expert-thinking agent profiles for scientific and engineering work.

**工作流：** 将角色规则放入代理上下文，约束研究问题分解、证据阅读和科学表达。

## 机制与架构图

```mermaid
flowchart LR
    Profiles["AGENTS.md 专家人设与工作规则配置集"] --> Ctx["注入 AI 代理上下文"]
    Ctx --> Workflow["约束研究问题分解、证据阅读与科学表达"]
    Workflow --> Check["人工对照独立求解器接口与实验证据验证"]
```

## 工程实践

1. 从目标问题识别所需的 Skill、MCP、CLI 或软件接口，不把指导文件当成求解器。
2. 依照仓库 README 检查安装前提、软件/许可证、输入文件和输出证据。
3. 小规模运行并逐项核对几何、网格、边界、求解状态和物理量，再决定是否扩大任务。

文章所述的项目特征：以 AGENTS.md 配置集合教代理按资深科学家/工程师方式思考，属于专业人设与工作规则示例，不是专用 CAE 求解器。

## 源码运行时序图

依据 `K-Dense-AI/scientific-agents` `scripts/build.py`，展示该仓如何从唯一的真源 `scientific-agents/<slug>/AGENTS.md` 与 `catalog.json` 校验并批量生成 `CLAUDE.md`、`SKILL.md` 与插件清单（科学推理本身由外部 LLM 代理宿主加载配置文件后执行）。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as "python3 scripts/build.py [--check]"
  participant Src as "scientific-agents/<slug>/AGENTS.md & catalog.json"
  participant Gen as "衍生配置生成器 (build.py)"
  participant Out as "CLAUDE.md / SKILL.md / marketplace.json / README.md"
  CLI->>Src: 读取全部专家画像元数据并校验 11 个标准学科领域 (DOMAINS)
  CLI->>Gen: 按 slug 排序并补全每条目录的 path 字段
  Gen->>Out: 生成字节一致的 CLAUDE.md、带 frontmatter 的 SKILL.md 与插件清单
  Gen-->>CLI: --check 模式下对比文件一致性，若过期则退出码 1
```

## 局限与风险

人设配置不会自动提供实验数据、求解器接口或领域验证；应把指令质量与科学证据质量区分。

源码状态核验：该 GitHub 仓库于 2026-10-07 可公开访问。仓库 API 报告许可证为 MIT。 

## 关联页面

- [CAE / CFD 代理工具项目总览](../overview/cae-cfd-agent-skills-landscape.md)
- [CFD SciPaper Agent](./xiuyiw-cfd-scipaper-agent.md)
- [Agent Skill Packaging · 智能体技能封装](../methods/agent-skill-packaging.md)：将科研与工程专家人设及工作约束封装为可注入代理上下文的 AGENTS.md 配置集合。
- [Engineering Simulation and Verification Workflow · 工程仿真建模与验证流程](../methods/engineering-simulation-workflow.md)：规范代理在工程仿真与科学分析中的步骤分解与证据核查，仍需配合独立求解器验证。

## 参考来源

- [公众号文章原始资料归档](../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub 仓库资料归档](../../sources/repos/k-dense-ai-scientific-agents.md)
- [K-Dense-AI/scientific-agents 官方仓库](<https://github.com/K-Dense-AI/scientific-agents>)

## 推荐继续阅读

- [项目 README](<https://github.com/K-Dense-AI/scientific-agents/blob/main/README.md>)
