---
type: entity
tags:
  - llm-agents
  - coding-agents
  - skills
  - token-optimization
  - context-compression
  - agent-infrastructure
status: complete
updated: 2026-12-09
related:
  - ./i-have-adhd.md
  - ./ponytail.md
  - ./mattpocock-skills.md
  - ./superpowers-obra.md
  - ./hermes-agent.md
  - ./agent-reach.md
  - ./graphify.md
  - ../concepts/llm-wiki-karpathy.md
  - ../../schema/ingest-workflow.md
  - ../../AGENTS.md
sources:
  - ../../sources/repos/caveman.md
original:
  - ../../sources/repos/caveman.md
summary: "Caveman（JuliusBrussee/caveman）是多 harness 可安装的编码代理「输出压缩」技能：用极简洞穴语削减回复与部分上下文（CLAUDE.md 等）的 token，宣称平均约 65% 输出节省且保持技术准确；含多档压缩、commit/review 子命令、会话统计、MCP 描述压缩与子代理 cavecrew，与本仓库 LLM Wiki 维护成本直接相关。"
---

# Caveman

**Caveman** 是 [JuliusBrussee/caveman](https://github.com/JuliusBrussee/caveman) 仓库分发的 **编码代理输出压缩技能/插件**：通过可安装 `SKILL.md`、会话 hook 与可选记忆文件重写，让代理在 **不改变推理深度** 的前提下 **缩短自然语言外壳**，从而降低 API 账单、加快阅读，并（按上游基准与一篇 2026 论文叙述）在部分任务上可能因 brevity 约束而提升表述准确度。

## 一句话定义

用 **可版本化的「洞穴语」技能契约 + 可选 hook/记忆压缩**，把代理的 **mouth** 变小而 **brain** 不变，针对 **输出 token**（及可选 **每会话输入上下文**）做持续省钱。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LLM | Large Language Model | 大语言模型，常作高层任务/语言接口 |
| API | Application Programming Interface | 应用程序编程接口 |

## 为什么重要（对本知识库读者）

- **与 LLM Wiki 维护同轴、不同杠杆：** [Karpathy LLM Wiki](../concepts/llm-wiki-karpathy.md) 与 [Ingest Workflow](../../schema/ingest-workflow.md) 把知识 **编译进 `wiki/`**；本仓库每次 ingest 还伴随 `make ci-preflight`、长 `log.md` 与 `AGENTS.md`/`CLAUDE.md` 规约。Caveman 不替代 wiki 结构，但可降低 **代理在维护、评审、解释 diff 时的输出与记忆文件 token 开销**。
- **与 Superpowers / Hermes / Agent Reach 的分工：**
  - [Superpowers（obra）](superpowers-obra.md) — **怎么做对**（TDD、worktree、子代理评审流程）
  - [Hermes Agent](hermes-agent.md) — **怎么常驻跑**（网关、记忆/技能、cron、沙箱）
  - [Agent Reach](agent-reach.md) — **怎么读外网**（渠道脚手架）
  - [graphify（Graphify Labs）](graphify.md) — **怎么少读文件**（本地知识图查询）
  - **Caveman** — **怎么说更短**（输出与部分上下文压缩）
  - [Ponytail](ponytail.md) — **写什么更少**（必要性阶梯减 LOC；上游 agentic 基准对照臂之一）
- **对机器人研发场景的间接价值：** 仿真/真机仓库的 agent 会话往往 **长上下文 + 多轮解释**；在仍依赖人类审阅的前提下，压缩 **状态汇报、PR 评论、commit message** 可减少噪音，与 Superpowers 的「证据优先」叙事相容（仍以团队规范为准）。

## 核心机制

| 组件 | 作用 |
|------|------|
| **技能本体** | `SKILL.md` 规则：去 filler、保留技术实质、片段化表达；档位 `lite` / `full` / `ultra` / `wenyan` |
| **安装器** | `install.sh` / `install.ps1`：扫描本机 harness，按需落盘技能与 `--with-init` 规则 |
| **Claude Code hook** | 每会话写 flag → 首条消息起自动洞穴语（无需手动 `/caveman`） |
| **子命令族** | `/caveman-commit`、`/caveman-review`、`/caveman-stats`、`/caveman-compress` |
| **caveman-shrink** | npm MCP 中间件：压缩 **工具描述** 文本 |
| **cavecrew-*** | 洞穴语子代理角色，延长主上下文可用长度（上游宣称 ~60% 子代理 token 降幅） |
| **生态扩展** | cavemem / cavekit / cavegemma / OpenClaw `SOUL.md` 注入（见上游 README） |

### 流程总览（token 路径）

```mermaid
flowchart LR
  subgraph inputs [每会话输入]
    MEM[CLAUDE.md / AGENTS.md\n等记忆文件]
    MCP[MCP 工具描述]
  end
  subgraph compress_in [可选输入压缩]
    CC[/caveman-compress/]
    SHR[caveman-shrink]
  end
  subgraph agent [代理核心]
    TH[Thinking / reasoning\n上游称不压缩]
    SK[Caveman SKILL\n输出风格契约]
  end
  subgraph outputs [对外输出]
    OUT[用户可见回复]
    COM[/caveman-commit/]
    REV[/caveman-review/]
    CREW[cavecrew 子代理输出]
  end
  MEM --> CC
  CC --> agent
  MCP --> SHR
  SHR --> agent
  SK --> OUT
  SK --> COM
  SK --> REV
  SK --> CREW
  TH --> OUT
```

## 工程实践

先在一个隔离会话只试用输出风格，固定提示与模型，分别记录输入、输出、工具调用和解释遗漏；不要把输出节省直接当成总成本下降。若启用压缩记忆，先备份并审阅 diff，权限、型号、单位和安全说明不能随冗余一起删掉。

**版本边界：** [固定源码 c5fea1e 的许可说明](https://github.com/JuliusBrussee/caveman/blob/c5fea1e0b4f1a619f1c92f0ca5faa78d746bff97/LICENSING.md) 将 3.0.0 起仓库代码标为 Apache-2.0；托管服务另算。本页已有时序基于较早的 Claude Code 钩子版本，不覆盖新版独立运行时。

## 常见误区或局限

- **误区：压缩 = 降智。** 上游强调主要削减 **输出** 自然语言；**reasoning/thinking token** 不在同一压缩路径。技术结论与代码块意图是保留对象。
- **误区：可替代 wiki ingest 规约。** Caveman 不生成 cross-reference、不跑 `make lint`；与本仓库 **schema + 派生文件同步** 正交，只能减少 **对话层** 成本。
- **局限：** 基准为作者提供的提示集；「65%」为 README 表均值，任务间方差大（22%–87%）。文言/洞穴风格可能影响 **非技术读者** 可读性；多 harness 行为以 `INSTALL.md` 矩阵为准。
- **局限：** `/caveman-compress` 改写记忆文件需人工 diff 审阅，避免规约语义被过度删减。

## 源码运行时序图

入口：Claude Code 插件的 `SessionStart` 钩子执行 `node "$CLAUDE_PLUGIN_ROOT/src/hooks/caveman-activate.js"`（会话 JSON 经 stdin 传入）；会话中的 `/caveman` 等切换由 `UserPromptSubmit` 钩子 `src/hooks/caveman-mode-tracker.js` 处理（`plugin.json` 中注册）。

```mermaid
sequenceDiagram
    autonumber
    participant CC as Claude Code 宿主
    participant AC as caveman-activate.js（SessionStart）
    participant CF as caveman-config.js
    participant SK as skill 规则文件 / 内置回退规则
    participant FS as 每会话 flag 文件（CLAUDE_CONFIG_DIR）
    participant MT as caveman-mode-tracker.js（UserPromptSubmit）
    participant PA as caveman-parse.js

    CC->>AC: 启动钩子，stdin 传入 payload（source、cwd、session_id）
    AC->>AC: 解析 payload；钩子超时或无 payload 时按 startup 处理
    AC->>CF: requireSibling 加载配置模块；缺失或版本不符则降级并提示修复安装
    AC->>CF: getDefaultMode(cwd)：环境变量、仓库 .caveman.json（向上查找）、用户配置、默认 caveman
    CF-->>AC: mode
    AC->>AC: startMode：SDK 入口且未设环境变量时改为 manual
    opt source 为会话开始等重置来源
        AC->>FS: gcSessionStore 清理陈旧的每会话文件
    end
    alt mode 为 off 或 manual
        AC->>FS: writeSessionMode(null)
        AC-->>CC: 输出 OK，不注入规则
    else 独立模式（commit、review、compress 等）
        AC->>FS: recordModeChange 与 writeSessionMode(mode)
        AC-->>CC: 输出一行 CAVEMAN MODE ACTIVE，指向对应 /caveman-<mode> 技能
    else 洞穴语模式（caveman、ultracave、megacave）
        AC->>FS: recordModeChange 与 writeSessionMode(mode)
        AC->>SK: buildRuleset(mode)：loadRuleset 读取 skill 全文，缺失则用回退规则
        SK-->>AC: 规则正文
        AC->>FS: 检查 statusline 配置；首次未配置时写入 .caveman-nudge-shown 标记
        AC-->>CC: stdout 输出横幅、规则正文与切换说明，作为隐藏 SessionStart 上下文
    end
    Note over CC,MT: 用户提交 prompt 时，UserPromptSubmit 钩子另行运行
    CC->>MT: 启动钩子，stdin 传入 prompt 与 session_id
    MT->>PA: parseModeChange(prompt)：识别 /caveman、/ultracave、stop caveman 等
    PA-->>MT: 切换结果（无切换则不写入）
    opt 识别到模式切换
        MT->>FS: recordModeChange 与 writeSessionMode（off 时写入字面量 off）
        MT->>SK: 按新模式取得规则集，供本轮注入
        MT-->>CC: stdout 输出 hookSpecificOutput.additionalContext
    end
```

图依据：JuliusBrussee/caveman@2e068f7，实际读过的文件：`.claude-plugin/plugin.json`（SessionStart、SubagentStart、UserPromptSubmit 钩子命令）、`src/hooks/caveman-activate.js`（主流程、`activate`、`run`、`buildRuleset` 与输出段）、`src/hooks/caveman-mode-tracker.js`（头部依赖、`handle` 切换分支、输出段）。`caveman-config.js`、`caveman-parse.js`、`skills/<mode>/SKILL.md` 仅依据钩子中的调用点画出，未逐行读取。未运行代码。

## 关联页面

- [i-have-adhd](i-have-adhd.md) — **结论先行、编号步骤** 的输出结构（与 token 压缩正交）
- [Ponytail](ponytail.md) — **少写代码** 必要性阶梯（与「更短输出」正交；基准中常并列对照）
- [Skills For Real Engineers（mattpocock）](mattpocock-skills.md) — 含同名 `productivity/caveman` 技能但 **不同上游**；与本页 JuliusBrussee 插件对照
- [Superpowers（obra）](superpowers-obra.md) — 交付流程技能（与「更短输出」互补）
- [Hermes Agent](hermes-agent.md) — 常驻代理运行时与技能/记忆系统
- [Agent Reach](agent-reach.md) — 外网读搜脚手架
- [LLM Wiki（Karpathy 模式）](../concepts/llm-wiki-karpathy.md) — 本仓库知识编译范式
- [Ingest Workflow](../../schema/ingest-workflow.md) — ingest / query / lint 操作规范

- [智能体技能封装](../methods/agent-skill-packaging.md)：了解可复用任务指引和资源。
- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)：了解任务分解、行动与反馈。

## 参考来源

- [Caveman 仓库源归档（本站）](../../sources/repos/caveman.md)
- [JuliusBrussee/caveman（GitHub）](https://github.com/JuliusBrussee/caveman)
- [INSTALL.md（上游）](https://github.com/JuliusBrussee/caveman/blob/main/INSTALL.md) — 全 harness 安装矩阵
- 源码核对（2026-11-02）：JuliusBrussee/caveman@2e068f7，读过 .claude-plugin/plugin.json、src/hooks/caveman-activate.js、src/hooks/caveman-mode-tracker.js；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- Julius Brussee, *caveman* README [benchmarks/](https://github.com/JuliusBrussee/caveman/tree/main/benchmarks) — 可复现 token 对比数据
- [Brevity Constraints Reverse Performance Hierarchies in Language Models](https://arxiv.org/abs/2604.00025)（2026）— 简短约束与准确率关系的论文引用（README 归纳）
- [obra/superpowers](https://github.com/obra/superpowers) — 对照另一条「代理行为文件化」路线（流程而非措辞）
