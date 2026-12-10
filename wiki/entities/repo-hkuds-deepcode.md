---
type: entity
status: complete
project_id: repo-hkuds-deepcode
updated: '2026-12-10'
tags:
- repo
- github
summary: HKUDS/DeepCode 的仓库级技术档案；共享本地后台服务驱动的多客户端智能体编码系统，覆盖 TUI/Web/Desktop、持久目标循环与审批流。
code: https://github.com/HKUDS/DeepCode
repository_owner: HKUDS
original:
- ../../sources/repos/repo-hkuds-deepcode.md
sources:
- ../../sources/repos/repo-hkuds-deepcode.md
related:
- ../methods/agent-tool-use-interface.md
- ../methods/coding-agent-verification-loops.md
---

# DeepCode 仓库详情 | HKUDS/DeepCode

## 一句话定义

`HKUDS/DeepCode` 是面向长程编码与科研代码复现的开源智能体编码系统，围绕共享本地后台服务统一提供交互式 TUI、Desktop、Web 与无头 CLI（`exec`/`loop`/`automation`）客户端。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| TUI | Text User Interface | 终端字符交互界面（入口 `cli/tui/app.py`），通过事件流实时渲染工具调用与审批卡片 |
| MCP | Model Context Protocol | 模型上下文协议，代码中通过 `mcp.client`（stdio/SSE/streamable HTTP）挂载外部工具 |
| ACL | Access Control List | 访问控制列表，仓库 `core/private_storage.py` 用于加固本地私有存储权限 |
| REPL | Read-Eval-Print Loop | 交互式对话循环，`cli/tui/app.py` 维持多轮任务输入与状态恢复 |

## 为什么重要

多智能体代码生成与 Paper2Code 场景往往涉及跨多轮修改、外部工具授权以及长时间后台迭代，单轮一次性脚本容易丢失上下文或缺少权限隔离。`DeepCode`（PyPI 包名 `deepcode-hku`）通过本地后台服务与 SQLite 状态库（默认 `~/.deepcode/state/deepcode.sqlite3`）在多个客户端间共享项目、会话历史、Skills、权限审批队列与定时自动化目标，为研究智能体 harness 与长程执行循环提供了完整的开源工程样本。

## 核心机制与资料入口

根据 `setup.py`、`deepcode.py`、`app_server/` 与 `cli/` 源码，系统由四大层次构成：
1. **统一入口分发（`deepcode.py` & `app_server/__main__.py`）**：`setup.py` 注册了 `deepcode` 与 `deepcode-app-server` 两个控制台脚本。`deepcode.py` 自举项目路径与 UTF-8 stdio 后分发子命令：`deepcode` 默认启动 `cli.tui.app:main`；`exec`/`loop`/`schedule`/`automation`/`approvals`/`doctor`/`provider`/`service` 路由至对应无头或管理命令；`deepcode web` 或 `deepcode-app-server --serve` 通过 `app_server/service.py` 绑定 `127.0.0.1` 回环端口提供 HTTP/WebSocket 服务（macOS 上另由 `app_server/launchd.py` 适配 `LaunchAgent`）。
2. **共享应用内核与工作流（`core/` & `workflows/`）**：`DeepCodeApplication` 管理线程、项目信任状态（`TrustState`）、审批状态（`ApprovalStatus`）与持久目标循环（`TuiGoalController`）；`workflows/agent_orchestration_engine.py` 负责多智能体编排，`core/skills/builtin/` 随仓打包经 `UPSTREAM_SOURCES.json` 校验的内置技能。
3. **工具、文档解析与多模型接入（`tools/` & `core/providers/`）**：`requirements.txt` 包含 `anthropic`、`openai`、`google-genai`、`mcp>=1.29,<2`、`mcp-server-git` 与 `pypdf`/`reportlab`（可选 `docling` 扩展支持复杂论文 PDF 解析），配合 `cli/approvals_cli.py` 与 `cli/tui/approval_view.py` 对文件编辑和 Shell 命令执行可视化 diff 审查与授权。

### 项目流程

```mermaid
flowchart LR
    User["用户 (TUI / Web / Desktop / CLI)"] --> Entry["入口 (deepcode.py / app_server)"]
    Entry --> Service["本地回环服务 (ServiceHost / DeepCodeApplication)"]
    Service --> DB["SQLite 状态库 (~/.deepcode/state/)"]
    Service --> Orch["多智能体编排 (agent_orchestration_engine)"]
    Orch --> Providers["LLM 接口 (Anthropic / OpenAI / google-genai)"]
    Orch --> Tools["工具与 MCP (mcp-server-git / pypdf / Skills)"]
    Tools -->|需授权操作| Approval["审批队列 (approvals_cli / approval_view)"]
    Approval -->|允许/拒绝| Tools
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "用户终端"
    participant Entry as "CLI 入口 (deepcode.py)"
    participant TUI as "交互界面 (cli/tui/app.py)"
    participant Svc as "本地服务 (app_server/service.py)"
    participant App as "应用内核 (DeepCodeApplication)"
    participant Agent as "编排与审批 (workflows / approval_view)"

    User->>Entry: "启动 deepcode 或 deepcode-app-server --serve"
    Entry->>TUI: "默认无参路由至 cli.tui.app.main()"
    TUI->>Svc: "通过 ThreadClient 连接本地 ServiceHost (127.0.0.1)"
    Svc->>App: "打开项目并验证 TrustState 与 SQLite 会话"
    User->>TUI: "输入自然语言任务或触发 loop 目标"
    TUI->>App: "提交 Turn 请求并订阅 SQ/EQ 事件流"
    App->>Agent: "调度 LLM 与 MCP/代码工具执行"
    opt "命中文件修改或高危 Shell 命令"
        Agent-->>TUI: "approval_view 渲染命令或 diff 卡片等待 y/a/n"
        User-->>Agent: "确认批准并写入 ApprovalStatus"
    end
    Agent-->>TUI: "EventRenderer 流式输出进展并持久化会话"
```

图依据：基于提交 `9e32705` 下的 `deepcode.py`、`setup.py`、`app_server/__main__.py`、`app_server/service.py`、`cli/tui/app.py` 与 `cli/approvals_cli.py` 整理。

## 工程实践

- **Python 版本与包表面**：`setup.py` 要求 Python >= 3.12，正式打包仅包含 `app_server`、`cli`、`core`、`eval`、`prompts`、`tools`、`utils`、`workflows` 等 `PRODUCT_PACKAGES`；论文解析扩展可通过 `[advanced-documents]` 安装 `docling>=2.113.0`。
- **运行时自检**：可通过 `deepcode doctor --json` 或 `deepcode-app-server --verify-runtime`（调用 `app_server/runtime_probe.py` 中的 `verify_runtime()`）验证核心模块、内置 Skills 清单（`UPSTREAM_SOURCES.json`）及内置 MCP 预设是否正确就绪。
- **权限与安全机制**：`cli/tui/app.py` 在操作工作区前执行 `require_project_trusted` 信任校验，高风险工具调用经 `approvals_cli.py` 或 TUI 审批流记录 `approved_once` / `approved_session` / `denied`。

## 局限

- 本页是对固定提交 `9e327050cd7baab228b69ef82a0bb15fc3b8bf4d` 的静态源码与构建配置核对，未配置 Python 3.12 运行环境、API Key 或执行 `pytest` 端到端测试。
- README 与 `setup.py` 标明项目处于 Beta 阶段，实际编码质量与长程成功率高度依赖所配置的底层大模型能力、外部 MCP 工具环境及人工审批策略。
- 仓库整体以 MIT 许可发布，但 `pyproject.toml` 标注内置 Skills 与测试依赖（如 `pyte` LGPLv3，仅用于测试）存在独立上游来源，二次分发前须核对对应打包清单。

## 关联页面

- [agent-tool-use-interface](../methods/agent-tool-use-interface.md)
- [coding-agent-verification-loops](../methods/coding-agent-verification-loops.md)

## 参考来源

- [上游 GitHub](https://github.com/HKUDS/DeepCode)
- [核对的 README](https://github.com/HKUDS/DeepCode/blob/9e327050cd7baab228b69ef82a0bb15fc3b8bf4d/README.md)
- [CLI 主入口 deepcode.py](https://github.com/HKUDS/DeepCode/blob/9e327050cd7baab228b69ef82a0bb15fc3b8bf4d/deepcode.py)
- [本地服务实现 app_server/service.py](https://github.com/HKUDS/DeepCode/blob/9e327050cd7baab228b69ef82a0bb15fc3b8bf4d/app_server/service.py)
- [档案与版本信息](../../sources/repos/repo-hkuds-deepcode.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
