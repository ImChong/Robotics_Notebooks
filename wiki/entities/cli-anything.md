---
type: entity
tags:
  - llm-agents
  - coding-agents
  - agent-infrastructure
  - cli
  - skills
  - computer-use
  - hku
  - open-source
status: complete
updated: 2026-12-12
project_id: cli-anything
project: https://clianything.cc/
code: https://github.com/HKUDS/CLI-Anything
related:
  - ./deeptutor.md
  - ./hermes-agent.md
  - ./openclaw.md
  - ./phone-harness.md
  - ./agent-reach.md
  - ./freecad-mcp.md
  - ./unreal-mcp.md
  - ./cad-skills.md
  - ./cad-1000-hours-dataset.md
  - ./paper-harnessbank.md
  - ./deepseek-harness.md
  - ./paper-skillcorpus.md
  - ../concepts/model-context-protocol.md
  - ../concepts/llm-wiki-karpathy.md
original:
  - ../../sources/repos/hkuds_cli_anything.md
sources:
  - ../../sources/repos/hkuds_cli_anything.md
  - ../../sources/sites/cli-anything-hub.md
  - ../../sources/papers/cli_anything_arxiv_2606_03854.md
summary: "CLI-Anything（HKUDS）用 7 阶段管线把任意软件/代码库/API 生成 agent-native CLI（Click + JSON + REPL + SKILL.md + 测试），并以 CLI-Hub 注册安装；主张用结构化命令替代脆弱 GUI 像素操控，服务 CAD/3D/引擎等代理工作流。"
---

# CLI-Anything (HKUDS) · 智能体软件命令行接口与 Hub

**CLI-Anything**（[HKUDS/CLI-Anything](https://github.com/HKUDS/CLI-Anything)，Apache-2.0）是香港大学 HKUDS 开源组织维护的 **agent-native computer use** 栈：用编码代理驱动的 **7 阶段 harness 生成器**，把 GUI 软件、代码库或 Web API 变成可安装的 **Click CLI**（结构化 JSON 输出、REPL、undo/redo、测试与 `SKILL.md`），再经 **[CLI-Hub](https://hkuds.github.io/CLI-Anything/)**（`pip install cli-anything-hub`）统一发现与安装。技术报告见 [arXiv:2606.03854](https://arxiv.org/abs/2606.03854)。

## 一句话定义

把「人类点 GUI」改写成 **代理可组合的命令行 harness + 注册表**，让 Claude Code / OpenClaw / Hermes 等宿主 **直接操控真实软件后端**，而不是截图点坐标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CLI | Command-Line Interface | 命令行接口；本项目主张的 agent 主交互面 |
| Hub | CLI-Hub registry | 浏览/安装 harness 与部分第三方 CLI 的注册表面 |
| REPL | Read-Eval-Print Loop | 交互式命令会话；生成 CLI 常带统一 REPL |
| SKILL | Agent Skill (`SKILL.md`) | 代理可发现的技能描述文件（agentskills 生态） |
| MCP | Model Context Protocol | 工具互操作协议；与 CLI harness **互补而非等同** |
| CAD | Computer-Aided Design | 计算机辅助设计；Hub 演示含 FreeCAD 等 |
| JSON | JavaScript Object Notation | 生成 CLI 的结构化输出格式，便于代理消费 |
| E2E | End-to-End | 对真实软件/文件的端到端测试层级 |

## 为什么重要（对本知识库读者）

- **CAD / 3D / 引擎工作流可 agent 化：** Hub 演示与仓内 harness 覆盖 [FreeCAD](freecad-mcp.md) 路线旁的 **`cli-anything-freecad`**、Blender、Godot、CloudCompare、QGIS 等——机器人夹具、场景资产、点云与地图工具可走 **结构化命令**，而不是脆弱 RPA。
- **与本库代理栈正交互补：** [OpenClaw](openclaw.md) / [Hermes Agent](hermes-agent.md) 是 **宿主运行时**；[Agent Reach](agent-reach.md) 是 **外网读搜脚手架**；CLI-Anything 专责 **把专业软件暴露成可调用 CLI + skill**。仓内已有 `hermes-skill`、OpenClaw/Claude Code 插件路径。
- **对抗 GUI-agent 叙事：** 技术报告明确批评截图—点击范式；选型时可作为「computer use 是否必须视觉」的对照锚点（见 [arXiv:2606.03854](https://arxiv.org/abs/2606.03854)）。
- **与 MCP / Skills 的分工：** [MCP](../concepts/model-context-protocol.md) 标准化 **工具协议**；CLI-Anything 标准化 **应用侧命令面生成与分发**。同一软件可同时存在 MCP 桥（如 FreeCAD MCP）与 CLI harness——按宿主与部署选择。
- **代码库认知互补：** [Understand Anything](./understand-anything.md) 不负责生成应用 CLI，而是把 **已有仓库** 编译成可浏览知识图；与 CLI-Anything 的「操控软件」分工不同。

## 核心原理

| 层次 | 内容 |
|------|------|
| **问题** | Agent–Software Gap：机器人/工程代理擅长推理与结构化 IO，却难稳定使用专业 GUI |
| **解法** | 对目标软件做 **真实后端集成** 的 CLI harness（非玩具重写），统一 JSON + 人类可读输出 |
| **生成器** | `/cli-anything <path-or-repo>`：Analyze → Design → Implement → Plan Tests → Write Tests → Document(+SKILL) → Publish |
| **分发** | `cli-anything-<name>` 包 + `skills/` 下 canonical `SKILL.md`；Hub `cli-hub install` |
| **精炼** | `/cli-anything:refine` 做能力缺口分析并增量补命令（非破坏性迭代） |

### 流程总览

```mermaid
flowchart TB
  subgraph gen [生成侧]
    SW[目标软件 / 代码库 / API 文档]
    AG[编码代理 + CLI-Anything 插件或 skill]
    P7[7 阶段 HARNESS 管线]
    ART[cli-anything-xxx\nClick CLI + tests + SKILL.md]
  end
  subgraph hub [分发侧]
    REG[CLI-Hub registry]
    PKG[cli-anything-hub\ncli-hub install]
  end
  subgraph runtime [运行侧宿主]
    OC[OpenClaw / Claude Code / Hermes / Codex …]
    CALL[结构化命令 + JSON 反馈]
  end
  SW --> AG --> P7 --> ART
  ART --> REG
  REG --> PKG
  PKG --> OC
  OC --> CALL
  CALL --> SW
```

### 与相近方案对照

| 方案 | 交互面 | 强项 | 典型代价 |
|------|--------|------|----------|
| **CLI-Anything** | 生成式 CLI + Hub + SKILL | 覆盖任意软件、真实后端、可测试可安装 | 依赖上游软件安装；生成质量随代理与目标代码库波动 |
| [FreeCAD MCP](freecad-mcp.md) | MCP + 桌面 RPC | 复用已开 FreeCAD 会话、截图审图、FEM | 绑定 FreeCAD/MCP 宿主 |
| [CAD Skills](cad-skills.md) | Agent Skills + build123d | 无头 CI、脚本化 URDF 链 | 不直接驱动桌面 FreeCAD GUI 真值 |
| GUI computer-use agent | 截图 + 点击 | 无 API 时仍可尝试 | 像素脆弱、难组合、难回归测试 |
| [HarnessBank](paper-harnessbank.md) | 进化 **宿主** harness | 冻结模型下自改进控制环 | 不生成应用 CLI；代码发布状态见其页 |

## 工程实践

| 场景 | 做法 |
|------|------|
| **先用现成** | `pip install cli-anything-hub` → `cli-hub search|install|launch`；缺上游软件时先装 Blender/FreeCAD 等 |
| **给代理装发现能力** | `npx skills add HKUDS/CLI-Anything --skill cli-hub-meta-skill -g -y`（SKILL 兼容宿主） |
| **生成新 harness** | 在 Claude Code：marketplace 安装 `cli-anything` 插件后 `/cli-anything <本地路径或仓库 URL>`；其它平台见上游 README（Pi / OpenClaw / Hermes / Codex…） |
| **机器人相关选型** | CAD/装配优先试 FreeCAD harness 或对照 [FreeCAD MCP](freecad-mcp.md)；场景/资产用 Blender；引擎侧对照 [Unreal MCP](unreal-mcp.md) / Godot harness |
| **质量门槛** | 贡献与合并要求测试与 skill 路径对齐；以克隆时 `CONTRIBUTING.md` 与 CI 为准，本页不固化命令细节 |
| **开源状态** | **已开源**（生成器 + 多应用 harness + Hub）。详见 [仓库归档](../../sources/repos/hkuds_cli_anything.md) |

## 局限与风险

- **不是 Robot Gateway / 运动栈：** 不替代真机安全闸门、[Philia](philia.md) 契约或 RL locomotion；只解决 **软件操控面**。
- **上游依赖：** harness 常包装真实桌面/引擎进程；无头 CI、许可证与 GPU/显示环境需自行评估。
- **生成 ≠ 完备：** 7 阶段产物覆盖度依赖分析质量；复杂 GUI 需多次 `refine`，且安全敏感命令（写库、下载、执行脚本）须人工审。
- **生态变动快：** 注册表条目、平台插件路径与 skill 布局（如统一到 `skills/`）会演进——安装命令以官方 README / Hub 为准。
- **误区：有了 CLI 就不必 MCP。** 宿主若以 MCP 为工具总线，仍可能要薄包装；二者解决不同层的互操作问题。

## 源码运行时序图

入口：在 `godot/agent-harness` 目录执行 `pip install -e .` 后，运行 `cli-anything-godot --json --project ./my_game export build --preset Linux --output build/game`（`--json` 与 `--project` 是根命令选项，须写在子命令之前）。下图是 Godot 工具的 `export build` 调用链，取自其源码；CLI-Anything 其他应用 harness 的结构相似，但未逐一核对，生成器（7 阶段管线）不在本图内。
```mermaid
sequenceDiagram
    autonumber
    participant U as 代理或用户
    participant CLI as godot_cli.py cli 与 export_build
    participant HE as _handle_error 装饰器
    participant EX as core/export.py export_project
    participant BE as utils/godot_backend.py
    participant GD as Godot 4 可执行文件

    U->>CLI: cli-anything-godot --json -p ./my_game export build ...
    CLI->>CLI: cli() 写入 ctx.obj 的 json 与绝对路径 project
    CLI->>HE: export_build 外层由 _handle_error 包装
    CLI->>EX: export_project(project, preset, output, debug)
    EX->>BE: validate_project 检查是否为 Godot 项目
    alt 不是 Godot 项目或缺少 export_presets.cfg
        EX-->>CLI: status error 字典
    else 通过
        EX->>BE: run_godot(["--export-release", preset, output, "--quit"], project, headless=True, timeout=300)
        BE->>BE: require_godot() 读取 GODOT_BIN 或在 PATH 中查找 Godot 4
        BE->>GD: subprocess.run([godot, --headless, --path, project, ...])
        alt 超时或找不到二进制
            BE-->>HE: 抛出 RuntimeError，由包装器捕获
        else 正常结束
            GD-->>BE: returncode、stdout、stderr
            BE-->>EX: 返回字典
            EX-->>CLI: status ok 或 error 加上 returncode 与输出
        end
    end
    CLI->>CLI: _out 输出结果（--json 为 JSON，否则为文本行）
    CLI-->>U: 返回结果
    opt 捕获到 RuntimeError
        HE-->>U: 输出 error 信息并 sys.exit(1)
    end
```

图依据：HKUDS/CLI-Anything@34f5195，实际读过 `godot/agent-harness/cli_anything/godot/godot_cli.py`（根组、`_out`、`_handle_error`、export 命令组）、`godot/agent-harness/cli_anything/godot/core/export.py`（`export_project`）、`godot/agent-harness/cli_anything/godot/utils/godot_backend.py`（`find_godot_binary`、`require_godot`、`run_godot`）、`godot/agent-harness/setup.py`（console_scripts）。`validate_project` 的具体判据未读。未运行代码。

### Hub 安装器源码运行时序

**CLI-Anything** 是应用接口的生成框架；**CLI-Anything Hub**（也称 **CLI-Hub**）是发现、安装和管理现成接口的分发层。网站 [clianything.cc](https://clianything.cc/)、PyPI 包 [cli-anything-hub 0.4.1](https://pypi.org/project/cli-anything-hub/0.4.1/) 和终端命令 `cli-hub` 是三个不同入口。生成的 Blender 与 OBS Studio 包各有独立命令 `cli-anything-blender` 与 `cli-anything-obs-studio`；安装 Hub 不会同时安装这些应用或其接口。

按[安装入口](https://github.com/HKUDS/CLI-Anything/blob/34f519533bc175d2fe287ab8316b0dd99bb9cc43/cli-hub/cli_hub/cli.py)、[安装器](https://github.com/HKUDS/CLI-Anything/blob/34f519533bc175d2fe287ab8316b0dd99bb9cc43/cli-hub/cli_hub/installer.py)和[注册表客户端](https://github.com/HKUDS/CLI-Anything/blob/34f519533bc175d2fe287ab8316b0dd99bb9cc43/cli-hub/cli_hub/registry.py)核对，不代表已执行上游程序。

```mermaid
sequenceDiagram
  participant U as 终端用户或代理
  participant C as cli-hub Click 入口
  participant I as installer.install_cli
  participant R as registry.get_cli
  participant P as 登记条目的安装器
  U->>C: 选择一个已核验的条目安装
  C->>I: install_cli(name)
  I->>R: 查找条目，使用缓存或读取注册表
  R-->>I: 返回安装策略及元数据
  I->>P: _perform_action 按策略安装
  P-->>I: 返回结果
  opt 安装成功
    I->>I: _save_installed 更新本地安装记录
  end
  I-->>C: 返回结果及后续入口
  C-->>U: 显示状态
```

Hub 的 PyPI 包单独标 MIT，项目主仓标 Apache-2.0，应用包装器与应用本身的许可证要分别检查。注册表包含多种安装策略；将某个条目加入注册表不等于对其整个依赖链做过安全或功能验证。Hub 官方说明默认发送用量统计，提供 `CLI_HUB_NO_ANALYTICS=1` 关闭 Hub 自身统计；这不改变目标应用或包管理器的行为。

## 关联页面

- [DeepTutor（HKUDS）](deeptutor.md) — agent-native 辅导工作区；可挂载 CLI Apps 并 consult 外部 agent
- [Hermes Agent](hermes-agent.md) — 常驻 agent OS；可消费 CLI-Anything 生成的 skill/CLI
- [DeepSeek Harness](deepseek-harness.md) — DeepSeek 官方插件化宿主（自带 `packages/skill`；与生成式 CLI 互补）
- [OpenClaw](openclaw.md) — SKILL 兼容个人助手宿主；Hub meta-skill 安装目标之一
- [Agent Reach](agent-reach.md) — 外网读搜 CLI 脚手架（与「专业软件 CLI 生成」互补）
- [Phone Harness](phone-harness.md) — 通过统一 Python helpers 操作真实或云端 iPhone / Android 手机 UI；与 CLI-Anything 的生成式结构化命令路线互补
- [FreeCAD MCP](freecad-mcp.md) — 同软件域的 MCP 桥对照
- [Unreal MCP](unreal-mcp.md) — 引擎侧代理桥对照
- [CAD Skills](cad-skills.md) — 脚本化 CAD / URDF 技能链
- [HarnessBank](paper-harnessbank.md) — 宿主 harness 自进化（概念相邻、问题不同）
- [SkillCorpus](paper-skillcorpus.md) — 社区 `SKILL.md` 语料与评测语境
- [Model Context Protocol](../concepts/model-context-protocol.md) — 工具协议层
- [LLM Wiki（Karpathy 模式）](../concepts/llm-wiki-karpathy.md) — 知识编译 vs 软件 harness 编译的对照

- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)：了解技能被调用时的任务流程与反馈。
- [智能体技能封装](../methods/agent-skill-packaging.md)：了解任务指引、可复用资源与边界。

## 参考来源

- 原文通读状态：已重新核对官方项目 README、技术 SOP（`cli-anything-plugin/HARNESS.md`）、命令规范与 CONTRIBUTING；具体范围见[仓库源归档](../../sources/repos/hkuds_cli_anything.md)。**技术报告 arXiv:2606.03854 未作为已全文通读原文登记**；其既有摘要只供定位，不声称验证实验结果。

- [CLI-Anything 仓库源归档（本站）](../../sources/repos/hkuds_cli_anything.md)
- [CLI-Hub 站点归档（本站）](../../sources/sites/cli-anything-hub.md)
- [技术报告归档 arXiv:2606.03854（本站）](../../sources/papers/cli_anything_arxiv_2606_03854.md)
- [HKUDS/CLI-Anything（GitHub）](https://github.com/HKUDS/CLI-Anything)
- [CLI-Hub](https://hkuds.github.io/CLI-Anything/)
- 源码核对（2026-11-02）：HKUDS/CLI-Anything@34f5195，读过 `godot/agent-harness` 下 `godot_cli.py`、`core/export.py`、`utils/godot_backend.py`、`setup.py`，以及根 `README.md`（安装命令）；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [CLI-Anything README（main）](https://github.com/HKUDS/CLI-Anything/blob/main/README.md) — 多平台安装、7 阶段说明与演示索引
- [Tech Report: CLI-Anything: Towards Agent-Native Computer Use](https://arxiv.org/abs/2606.03854) — GUI vs agent-native 论证
- [CONTRIBUTING.md](https://github.com/HKUDS/CLI-Anything/blob/main/CONTRIBUTING.md) — 向 Hub 贡献新 harness 的流程
