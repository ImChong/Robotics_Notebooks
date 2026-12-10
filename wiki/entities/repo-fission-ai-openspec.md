---
type: entity
status: complete
project_id: repo-fission-ai-openspec
updated: '2026-12-10'
tags:
- repo
- github
summary: Fission-AI/OpenSpec 的仓库级技术档案；面向 AI 编码助手的规范驱动开发（SDD）本地 CLI 与多智能体技能工作流框架。
code: https://github.com/Fission-AI/OpenSpec
repository_owner: Fission-AI
original:
- ../../sources/repos/repo-fission-ai-openspec.md
sources:
- ../../sources/repos/repo-fission-ai-openspec.md
related:
- ../methods/agent-tool-use-interface.md
- ../methods/coding-agent-verification-loops.md
---

# OpenSpec 仓库详情 | Fission-AI/OpenSpec

## 一句话定义

`Fission-AI/OpenSpec` 是面向 AI 编码助手的规范驱动开发（Spec-Driven Development, SDD）本地 CLI 框架，通过 Git 友好的 Markdown 工件在写代码前对齐意图、变更范围与验收场景。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SDD | Spec-Driven Development | 规范驱动开发，在编码前先生成并评审结构化需求与任务清单 |
| CLI | Command-Line Interface | 命令行界面，即本地运行的 `openspec` 可执行工具（`@fission-ai/openspec`） |
| JSON | JavaScript Object Notation | CLI 提供的 `--json` 结构化输出模式，供编码智能体稳定解析结果与错误状态 |

## 为什么重要

编码智能体处理存量项目（brownfield）或跨多仓库协作功能时，单次会话的临时 Plan 容易漂移且难以纳入团队版本控制。`OpenSpec` 不依赖云端服务器或重型数据库，而是将规范（`openspec/specs/`）与进行中变更（`openspec/changes/`）以纯文本 Markdown 存在代码库或独立 `Store` 仓库中，让人类协作者与多种 AI 助手（如 Claude Code、Codex 等）共享同一份可评审、可归档的需求真相源。

## 核心机制与资料入口

基于 `package.json`、`bin/openspec.js`、`src/cli/index.ts` 与 `README.md`，项目核心设计如下：
1. **本地无服务 CLI 架构**：`package.json`（v2.3.0）将 `openspec` bin 指向 `bin/openspec.js`，后者调用编译产物 `dist/cli/index.js` 中的 `runCli()`。`src/cli/index.ts` 使用 `commander` 注册子命令，并在每个 action 内部动态 `await import(...)` 具体实现以降低 `--help`/`--version` 启动开销；所有失败路径在 `--json` 模式下通过 `failWithError` 输出统一带 `status` 数组的 JSON 文档。
2. **变更生命周期与核心指令**：围绕“探索（`/openspec-explore`）→ 提案（`/openspec-propose`）→ 实施（`/openspec-apply-change`）→ 归档（`/openspec-archive-change`）”闭环展开；每次变更在 `openspec/changes/<name>/` 下生成 `proposal.md`、`specs/`（基于 `ADDED Requirements` 与 `WHEN/THEN` 场景的增量规范）、`design.md` 与 `tasks.md`，归档时将增量合并回主规范目录。
3. **可扩展 Schema 与跨仓 Stores**：内置 `spec-driven` 默认 Schema，并支持通过 `openspec schemas`、`openspec templates`、`openspec store` 与 `openspec workset` 管理自定义工作流模板及跨仓库规划存储（Stores）。

### 项目流程

```mermaid
flowchart LR
    Init["openspec init 初始化项目"] --> Explore["Explore 探索问题与方案"]
    Explore --> Propose["Propose 生成 proposal / specs / design / tasks"]
    Propose --> Review["人工评审变更工件"]
    Review --> Apply["Apply 按 tasks.md 实施代码修改"]
    Apply --> Archive["Archive 归档并合入 openspec/specs/"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Agent as "用户 / AI 编码助手"
    participant Bin as "CLI 入口 (bin/openspec.js)"
    participant Cmd as "命令路由 (src/cli/index.ts)"
    participant Handler as "按需命令模块 (commands/*)"
    participant FS as "本地工作区 (openspec/ 或 Store)"

    Agent->>Bin: "执行 openspec 命令 (如 new change / instructions / schemas)"
    Bin->>Cmd: "调用 runCli() 并由 commander.parse(argv) 解析参数"
    Cmd->>Handler: "动态 import 对应命令处理器 (如 newChangeCommand / instructionsCommand)"
    Handler->>FS: "读取 Schema 模板并读写 proposal.md / specs/ / tasks.md"
    alt "成功执行"
        Handler-->>Agent: "输出可读指引或 --json 结构化文档"
    else "发生错误"
        Cmd->>Cmd: "failWithError 包装诊断修复建议或 JSON status 错误"
        Cmd-->>Agent: "返回非零退出码"
    end
```

图依据：基于提交 `4c2da48` 下的 `bin/openspec.js`、`src/cli/index.ts`、`package.json` 与 `README.md` 整理。

## 工程实践

- **Node 环境与构建**：`package.json` 要求 `node >= 22.20.0` 及 `pnpm@10.34.5`；本地开发运行 `pnpm build`（`node build.js`）编译 TypeScript 至 `dist/`，发布的 npm 包仅包含 `dist/`、`bin/` 与 `schemas/`，不含 `vite`/`vitest`/`eslint` 等开发依赖。
- **安装与遥测控制**：可通过 `npm install -g @fission-ai/openspec@latest` 或官方安装脚本安装；`SECURITY.md` 明确工具无后台守护进程或网络监听端口，默认发送的匿名使用遥测可通过环境变量 `OPENSPEC_TELEMETRY=0` 禁用。
- **工作流配置选择**：默认配置提供精简技能集，若需 `openspec-new-change`、`openspec-ff-change`、`openspec-verify-change` 等扩展命令，可使用 `openspec config profile` 切换后运行 `openspec update`。

## 局限

- 本页是对固定提交 `4c2da48f1e439ebb8666a2c13c96f7252a3b1cfb` 的静态源码与文档核对，未执行 `pnpm build`、Vitest 单元测试或实际运行 `openspec` CLI。
- OpenSpec 依赖编码助手遵循生成的 Markdown 指令与人工评审，规范本身（`WHEN/THEN` 场景）需要由项目自身的测试框架验证，工具不自动替代单元测试执行。
- README 标注跨仓库 `Stores` 功能仍处于 `beta` 阶段，使用 `--store-path` 已被显式弃用，需先通过 `openspec store register` 注册后再使用 `--store <id>`。

## 关联页面

- [agent-tool-use-interface](../methods/agent-tool-use-interface.md)
- [coding-agent-verification-loops](../methods/coding-agent-verification-loops.md)

## 参考来源

- [上游 GitHub](https://github.com/Fission-AI/OpenSpec)
- [核对的 README](https://github.com/Fission-AI/OpenSpec/blob/4c2da48f1e439ebb8666a2c13c96f7252a3b1cfb/README.md)
- [CLI 入口源码](https://github.com/Fission-AI/OpenSpec/blob/4c2da48f1e439ebb8666a2c13c96f7252a3b1cfb/src/cli/index.ts)
- [安全与威胁模型说明](https://github.com/Fission-AI/OpenSpec/blob/4c2da48f1e439ebb8666a2c13c96f7252a3b1cfb/SECURITY.md)
- [档案与版本信息](../../sources/repos/repo-fission-ai-openspec.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
