---
type: entity
status: complete
project_id: repo-cmjang-mjlab-skillkit
updated: '2026-12-10'
tags:
- repo
- github
summary: cmjang/mjlab-skillkit 的独立仓库级详情；面向 AI 编码助手的 IsaacLab 向 mjlab 迁移及 mjlab 原生任务开发技能包。
code: https://github.com/cmjang/mjlab-skillkit
repository_owner: cmjang
original:
- ../../sources/repos/repo-cmjang-mjlab-skillkit.md
sources:
- ../../sources/repos/repo-cmjang-mjlab-skillkit.md
related:
- ../methods/agent-tool-use-interface.md
- ../methods/coding-agent-verification-loops.md
---

# mjlab-skillkit 仓库详情 | cmjang/mjlab-skillkit

## 一句话定义

`cmjang/mjlab-skillkit` 是面向 AI 编程助手（Codex、Claude Code、Gemini CLI、Cursor、OpenCode）的技能规则包，用于指导将 IsaacLab 强化学习任务迁移至 `mjlab` 原生架构或从零编写原生 `mjlab` 任务。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| TUI | Text-based User Interface | `scripts/install.sh` 无参启动时的终端交互安装菜单 |
| CLI | Command-Line Interface | 支持 `--tool`、`--method` 与 `--project` 参数的脚本安装模式 |
| MDP | Markov Decision Process | `mjlab-mdp-builtins.md` 归纳的观测、奖励、终止与指令等环境项 |
| API | Application Programming Interface | `references/mjlab-api-*.md` 对照的仿真器与管理器编程接口 |

## 为什么重要

在机器人仿真从 IsaacLab 向基于 MuJoCo 的 `mjlab` 迁移时，仅靠大语言模型记忆容易产生兼容层补丁（shims）、遗漏 `time_out` 终止项或误改 `SceneEntityCfg` 正则绑定。该仓库把迁移规则、接口差异表、陷阱清单与逐工具适配器打包为可安装的工程规范集，降低多代理编码工具的上下文漂移。

## 核心机制与资料入口

仓库不包含仿真运行时代码，而是由「规范文档集 + 多助手安装器」两层构成：

1. **双技能入口与约束体系**：顶层 `SKILL.md` 与 `shared/mjlab-skillkit-rules.md` 定义两条路线——**IsaacLab 迁移技能**（要求保留奖励、观测、动作、事件与课程语义等价，并产出 `mjlab` 原生代码而非兼容垫片）和 **mjlab 原生开发技能**（覆盖 `EnvCfg`、管理器项、传感器、地形、RL 配置与网格导入）。
2. **领域参考包（`references/`）**：提供 `migration-rules.md`（目录布局选择 `preserve-layout` 或 `mjlab-layout`、不得修改 `mujocolab/mjlab` 上游源码）、`mapping.md`、`docs-interface-diff.md`、`migration-gotchas.md`（提示 `episode_length_s` 不会自动创建超时终止、`command` 需实现 `build(env)` 等）、`checklist.md` 及分模块的 `mjlab-api-*.md`。
3. **多助手安装与发布脚本（`scripts/` 与 `adapters/`）**：`scripts/install.sh` 支持交互菜单或 CLI 参数，将技能复制或软链接（`copy`/`symlink`）到 Codex、Claude Code、Gemini CLI 全局目录或 Cursor/OpenCode 项目目录；`scripts/package.sh` 用于打包发布压缩包。

### 项目流程

```mermaid
flowchart LR
    A["运行 scripts/install.sh (TUI 或 CLI)"] --> B["选择目标助手 (Codex / Claude / Gemini / Cursor / OpenCode)"]
    B --> C["按 copy 或 symlink 部署 SKILL.md 与适配器规则"]
    C --> D["编码助手执行迁移或原生任务开发"]
    D --> E["查阅 references/ 接口差异、陷阱清单与检查项"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "开发者终端"
    participant Script as "scripts/install.sh"
    participant FS as "目标工具规则/技能目录"
    participant Agent as "AI 编码助手 (加载规则后)"

    User->>Script: "执行 bash scripts/install.sh [--tool ...] [--method copy|symlink]"
    alt "未传参数"
        Script->>User: "启动 interactive_menu() TUI 选择工具与安装模式"
    end
    Script->>FS: "复制或软链接 SKILL.md / shared rules / cursor .mdc"
    FS-->>User: "输出 INSTALL_SUMMARY 目标路径清单"
    User->>Agent: "发起 IsaacLab 迁移或 mjlab 原生开发任务"
    Agent->>Agent: "依 references/migration-rules.md 先判定目录布局并校验接口差异"
```

> 图依据：`scripts/install.sh`、`README.md`、`SKILL.md` 与 `references/migration-rules.md`。

## 工程实践

- **优先本地文档真值**：`migration-rules.md` 规定当本地 `mjlab/docs` 与在线文档不一致时以目标仓库本地文档为准，先使用 `docs-interface-diff.md` 完成接口对比再改码。
- **高风险任务自查五项**：`migration-gotchas.md` 建议对包含 `episode_length_s`、复杂 `events` 调度、自定义 `command`、崎岖地形课程或 `SceneEntityCfg` 正则匹配的任务逐条核查。
- **安装方式选择**：规则迭代期可使用 `--method symlink` 软链接，Cursor 与 OpenCode 可结合 `--project` 限定到单个项目目录。
- **MIT 许可**：仓库根目录 `LICENSE` 声明采用 MIT 协议（`Copyright (c) 2026 xiangyk`）。

## 局限

本文档基于固定提交 `50da882` 对技能文档与安装脚本进行静态核对，未执行 `scripts/install.sh` 写入本地配置，也未实际运行 `mjlab` 或 IsaacLab 代码验证迁移规范在具体任务上的通过率；仓库本身不提供仿真器二进制或 Python 运行时包。

## 关联页面

- [agent-tool-use-interface](../methods/agent-tool-use-interface.md)
- [coding-agent-verification-loops](../methods/coding-agent-verification-loops.md)

## 参考来源

- [上游 GitHub](https://github.com/cmjang/mjlab-skillkit)
- [核对的 README](https://github.com/cmjang/mjlab-skillkit/blob/50da882cac069223dbd30fc60c15b1fd37b75dfb/README.md)
- [主技能入口 SKILL.md](https://github.com/cmjang/mjlab-skillkit/blob/50da882cac069223dbd30fc60c15b1fd37b75dfb/SKILL.md)
- [安装脚本 install.sh](https://github.com/cmjang/mjlab-skillkit/blob/50da882cac069223dbd30fc60c15b1fd37b75dfb/scripts/install.sh)
- [迁移规则 references/migration-rules.md](https://github.com/cmjang/mjlab-skillkit/blob/50da882cac069223dbd30fc60c15b1fd37b75dfb/references/migration-rules.md)
- [档案与版本信息](../../sources/repos/repo-cmjang-mjlab-skillkit.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
