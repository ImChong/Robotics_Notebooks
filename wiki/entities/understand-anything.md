---
type: entity
tags:
  - llm-agents
  - coding-agents
  - skills
  - knowledge-graph
  - codebase-analysis
  - developer-tools
  - karpathy-llm-wiki
  - open-source
status: complete
updated: 2026-12-01
related:
  - ./graphify.md
  - ./cli-anything.md
  - ./hermes-agent.md
  - ./deepseek-harness.md
  - ./openclaw.md
  - ../concepts/llm-wiki-karpathy.md
  - ../../schema/ingest-workflow.md
  - ../../AGENTS.md
sources:
  - ../../sources/repos/understand-anything.md
  - ../../sources/sites/understand-anything.md
original:
  - ../../sources/repos/understand-anything.md
summary: "Understand Anything（Egonex，MIT）：多平台 coding agent 插件，用 Tree-sitter + LLM 多代理管线把代码库或 Karpathy 式 wiki 编译成交互知识图（结构 + 业务域 + tour），产出 .ua/knowledge-graph.json 与可团队共享的 dashboard。"
---

# Understand Anything｜代码库交互知识图谱

**Understand Anything**（[Egonex-AI/Understand-Anything](https://github.com/Egonex-AI/Understand-Anything)，MIT，[官网](https://understand-anything.com) / [Demo](https://understand-anything.com/demo/)）是 **Egonex** 开源的 **代码库 / 知识库可视化** 插件与技能集：在 Claude Code、Codex、Cursor、Copilot、Gemini CLI、OpenCode、Hermes 等宿主里运行 `/understand`，用 **Tree-sitter 确定性解析 + LLM 语义标注** 的多代理管线生成 **可探索、可搜索、可问答** 的知识图，并打开交互 dashboard——强调 **「教会你代码在做什么」**，而非只展示依赖 hairball。

## 一句话定义

**把任意代码库（或 Karpathy 式 LLM wiki）编译成带业务语义层的持久知识图，让人和 coding agent 用图遍历 + 引导 tour 理解系统，而不是盲读文件。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AST | Abstract Syntax Tree | Tree-sitter 输出的语法树；结构边来源 |
| LLM | Large Language Model | 生成摘要、分层、业务域与 tour 的语义通道 |
| CLI | Command-Line Interface | 各平台 `/understand` 或 Codex `$understand` 技能入口 |
| JSON | JavaScript Object Notation | 图落盘为 `.ua/knowledge-graph.json` |
| MCP | Model Context Protocol | 一种工具接入协议；这里核对的主入口是宿主的插件或技能 |
| REPL | Read-Eval-Print Loop | 对话式 `/understand-chat` 查询图内知识 |

## 为什么重要（对本知识库读者）

- **与本站维护模式直接相关：** 本仓库采用 [Karpathy LLM Wiki](../concepts/llm-wiki-karpathy.md) ingest/query/lint；Understand Anything 提供 **`/understand-knowledge`** 把同类 wiki 变成 **力导向知识图 + 社区聚类**，适合新人快速摸清 `wiki/` / `sources/` 拓扑（**不替代** `make lint` 与 `## 参考来源` 质量门）。
- **机器人 monorepo 上手：** Isaac / MuJoCo / ROS2 / 训练脚本 / 论文 PDF 混仓时，用 **结构图 + 业务域视图**（认证、数据层、仿真接口）降低 onboarding 成本；与 [graphify](./graphify.md) 同属「代理读代码前先构图」路线，但 UA 强调 **dashboard、tour、diff 影响面** 与 **多 IDE 插件分发**。
- **团队可提交图：** `.ua/` JSON 可进 git（大文件用 LFS），队友用 **viewer** 本地打开 dashboard **无需 LLM API**——适合 PR review 与文档即代码。
- **宿主生态已铺好：** 一条 `install.sh` 覆盖 Codex、OpenClaw、Hermes、Cursor 等，和 [CLI-Anything](./cli-anything.md)（生成应用 CLI）、[DeepSeek Harness](./deepseek-harness.md)（agent 运行时）互补。

## 核心信息

| 项 | 内容 |
|----|------|
| **组织** | Egonex（[Egonex-AI](https://github.com/Egonex-AI)）；原创 [Lum1104](https://github.com/Lum1104) |
| **许可** | MIT |
| **数据目录** | 默认 `.ua/`（遗留 `.understand-anything/` 仍兼容） |
| **支持平台** | Claude Code（原生 plugin）、Cursor、VS Code Copilot、Codex、OpenCode、OpenClaw、Gemini CLI、Hermes、Kiro 等（见 README 兼容表） |
| **开源** | **已开源** — 插件、管线、dashboard、viewer 安装脚本；初始全量分析耗 token，可接 Ollama |

## 核心原理

| 层次 | 内容 |
|------|------|
| **结构通道** | Tree-sitter 及格式解析插件：提取可识别的符号和结构边；扫描阶段预解析导入；指纹用于判断增量范围 |
| **语义通道** | LLM：英文/多语言摘要、架构层、业务域、语言概念注解、tour |
| **多代理** | scanner → file-analyzer（并行）→ 架构分层与 tour → 图完整性校验；默认内联校验，`--review` 可另用模型审核 |
| **视图** | 结构图 + **业务域水平图**（domains / flows / steps） |
| **协作** | 提交 `.ua/*.json`；`--auto-update` post-commit；`npx …viewer.tgz` 只读本地浏览 |

### 流程总览

```mermaid
flowchart TB
  subgraph input [输入]
    CODE[代码库 / monorepo 子目录]
    WIKI[Karpathy LLM wiki]
  end
  subgraph pipe [多代理管线]
    SCAN[project-scanner]
    FILE[file-analyzer × N]
    ARCH[architecture-analyzer]
    TOUR[tour-builder]
    REV["图校验（默认内联）"]
    DOM[domain-analyzer]
    ART[article-analyzer]
  end
  subgraph out [产出]
    JSON[".ua/knowledge-graph.json"]
    DASH[understand-dashboard / viewer]
    CHAT["/understand-chat · diff · explain"]
  end
  CODE --> SCAN --> FILE --> ARCH --> TOUR --> REV --> JSON
  CODE --> DOM
  WIKI --> ART --> JSON
  JSON --> DASH
  JSON --> CHAT
```

## 源码运行时序图

图示按[固定提交的主技能与源码](../../sources/repos/understand-anything.md#2026-12-01-源码核验)整理，描述全量分析和独立浏览，不代表本次已运行插件。

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者
    participant Host as Coding Agent<br/>Claude / Cursor / Codex …
    participant UA as understand 主技能
    participant TS as 扫描和结构提取脚本
    participant LLM as 批次分析与导览代理
    participant FS as 本地知识图 JSON
    participant UI as 独立 Viewer
    Dev->>Host: /understand
    Host->>UA: 启动全量分析
    UA->>TS: 扫描文件、解析导入并划分批次
    TS-->>UA: 文件清单及各批次导入信息
    UA->>LLM: 并行启动 file-analyzer
    LLM->>TS: 调用 extract-structure 获取结构结果
    TS-->>LLM: 可提取的符号与结构
    LLM-->>UA: 写出批次节点、边及语义说明
    UA->>UA: 合并批次、生成分层与导览、校验
    UA->>FS: 发布知识图并记录指纹基线
    Dev->>UI: 打开已有图
    UI->>FS: 从项目目录只读加载
    UI-->>Dev: 提供本机交互页面（无需模型调用）
```

- **最短路径（Claude Code）：** marketplace 安装 → `/understand` → `/understand-dashboard`。
- **无宿主看图：** 提交 `.ua/` 后 `npx …/understand-anything-viewer.tgz .`。
- **本仓库 wiki：** `/understand-knowledge` 指向仓库根或 `wiki/` 目录，对照 [ingest-workflow](../../schema/ingest-workflow.md) 人工策展链。

## 工程实践

| 场景 | 做法 |
|------|------|
| **首次分析大仓** | 用订阅/本地模型跑全量 `/understand`；超大 monorepo 先 `/understand src/…` 分子目录 |
| **中文团队** | `/understand --language zh` 或首次对话语言检测写入 `.ua/config.json` |
| **保持图新鲜** | `/understand --auto-update` 或发布前手动增量 `/understand` |
| **PR 影响面** | `/understand-diff` 看改动涟漪；与 graphify `prs` 类似定位 |
| **与 graphify 选型** | graphify 偏 **混合语料 + MCP 查询 + token 节省叙事**；UA 偏 **IDE 插件 + 业务域 + tour + 团队 viewer**（可并用） |
| **与本站 CI** | 自动图 **不替代** `make ci-preflight`；wiki 真理源仍是 git + lint |

## 局限与风险

- **Token 成本：** 初次全库分析在大型项目上显著；依赖增量与本地模型缓解。
- **语义层非形式验证：** LLM 生成的业务域/摘要可能漂移，需人工 spot-check 关键路径。
- **非机器人专用：** 不解析 USD/URDF 语义或仿真时钟；工程价值在 **研发 harness 与代码库认知**。
- **Wiki 链接约定不同：** 原技能识别 `index.md` 与双中括号式维基链接；本库以标准 Markdown 内链和 lint 为准。试用时比对已知节点与链接覆盖，不把解析结果当作本站图谱的替代品。
- **增量不是盲目拼接：** 上游会验证曾存在的符号；无法辨明符号遗漏或删除时会保留诊断，而不是推进已发布图。

## 与其他工具对比

| 对照 | 差异读法 |
|------|----------|
| [graphify](./graphify.md) | 更广语料（PDF/音视频）；`graphify query`/MCP；UA 更强 **dashboard + 业务域 + 多 IDE 插件** |
| [CLI-Anything](./cli-anything.md) | 生成 **应用 CLI harness**；UA 分析 **已有代码结构** |
| 本站 `make graph` | 统计 **wiki markdown 链接图**；UA 覆盖 **源码与未升格 sources** |
| [DeepSeek Harness](./deepseek-harness.md) | Agent **运行时**；UA 是 **代码理解插件** |

## 关联页面

- [graphify](./graphify.md) — 另一套「文件夹 → 知识图」技能
- [LLM Wiki（Karpathy）](../concepts/llm-wiki-karpathy.md) — `/understand-knowledge` 目标形态
- [CLI-Anything](./cli-anything.md) — agent-native 软件操控
- [Hermes Agent](./hermes-agent.md) / [OpenClaw](./openclaw.md) — `install.sh` 支持的宿主
- [Ingest Workflow](../../schema/ingest-workflow.md) — 本库人工 ingest 规范
- [Agent Skill Packaging · 智能体技能封装](../methods/agent-skill-packaging.md)：以跨平台技能与插件形式封装代码库及知识库图谱构建指令，支持在多种编码智能体中按需调用。
- [Claude Code 动态多 Agent 工作流 / Dynamic Workflows and Task-Specific Harnesses in Claude Code](../methods/claude-code-dynamic-workflows.md)：采用多代理分工管线结合 Tree-sitter 确定性解析与 LLM 语义标注，在 Claude Code 等宿主中生成结构化知识图。

## 参考来源

- [understand-anything.md](../../sources/repos/understand-anything.md) — 仓库与管线
- [understand-anything 站点](../../sources/sites/understand-anything.md) — 官网与 Demo 核查

## 推荐继续阅读

- 仓库 — <https://github.com/Egonex-AI/Understand-Anything>
- 在线 Demo — <https://understand-anything.com/demo/>
- Karpathy LLM Wiki Gist — <https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f>
