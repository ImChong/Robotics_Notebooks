---
type: entity
status: complete
project_id: repo-browser-use-browser-use
updated: '2026-12-10'
tags:
- repo
- github
summary: browser-use/browser-use 的独立仓库级详情；基于 Pydantic AI 与持久 Python REPL/CDP 的开源浏览器智能体与 MCP 工具基础设施。
code: https://github.com/browser-use/browser-use
repository_owner: browser-use
original:
- ../../sources/repos/repo-browser-use-browser-use.md
sources:
- ../../sources/repos/repo-browser-use-browser-use.md
related:
- ../methods/agent-tool-use-interface.md
- ../methods/coding-agent-verification-loops.md
---

# browser-use 仓库详情 | browser-use/browser-use

## 一句话定义

`browser-use/browser-use` 是基于 Pydantic AI 与持久 Python REPL 的开源浏览器智能体基础设施（v1.0.12），通过 `browser-harness` 与 Chrome DevTools Protocol（CDP）让大模型直接编写并执行 Python 控制本地或云端浏览器。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| CDP | Chrome DevTools Protocol | 浏览器底层调试协议，v1.0 引擎通过它直接控制标签页与交互 |
| REPL | Read-Eval-Print Loop | 持久 Python 执行环境，模型在独立子进程中逐步执行多行代码单元 |
| MCP | Model Context Protocol | 模型上下文协议，通过 `browser-use --mcp` 向外部编码代理暴露工具 |
| AX | Accessibility Tree | 浏览器无障碍树，`mode='ultrafast'` 下通过 `bu` 辅助模块按树 ID 操作 |

## 为什么重要

早期浏览器智能体多采用“每步截屏/导出 DOM → 选一个 JSON 动作”的固定步进范式，面对多步骤表单、局部 JS 抓取与反爬重试时上下文往返开销高。`browser-use` 在 1.0 版本将执行范式改为“持久 REPL + 原生 CDP + `browser-harness`”，同时保留 0.x 兼容入口（`Agent`、`Browser`、`Tools`），并统一支持 Python 库、CLI 与 `--mcp` 三种接入形态，是研究工具调用接口与浏览器执行环路的典型工程样本。

## 核心机制与资料入口

根据 `AGENTS.md`、`pyproject.toml` 与源码核对，1.0 架构由四个核心层次构成：

- **上层兼容 API 与配置（`browser_use/agent/service.py`、`browser_use/__init__.py`）**：保留 `Agent(task, llm, browser).run()` / `run_sync()` 入口；若传入已移除的 0.x 参数或导入 0.x 模块路径，由 `legacy.py` 与 `REMOVED` 映射在启动浏览器前直接抛出带迁移指引的错误。
- **浏览器后端路由（`browser_use/browser/browser.py`）**：`Browser()` 默认连接 Browser Use Cloud 托管浏览器；`Browser('chromium')` 拉起本地临时 Chromium；`Browser('chrome')` 通过远程调试端口附着用户当前打开的 Chrome；也可直连自定义 `cdp_url`。
- **Pydantic AI 与持久 REPL 环路（`browser_use/agent/loop.py`、`browser_use/repl/session.py`、`worker.py`）**：`build_agent` 与 `run()` 驱动 Pydantic AI 工具调用循环，模型输出 Python 代码块交给独立进程组的 `Repl` worker 执行（超时只杀子进程树并重启，保留浏览器与文件状态），`mode='ultrafast'` 时额外注入 `browser_use/ax.py` 无障碍树操作接口。任务结束且包含步数时可选执行一次终局 `judge_run` 核验并输出 `AgentHistoryList`。
- **CLI 与 MCP 服务（`browser_use/cli.py`、`browser_use/mcp/cli_mcp.py`）**：CLI 对接 `browser-harness` 守护进程与脱敏遥测；`browser-use --mcp`（别名 `--cli-mcp`）通过 stdio MCP Server 暴露 `browser_exec` 与 `browser_screenshot`，并用 50s 调用保护防止客户端超时断连。

### 项目流程

```mermaid
flowchart LR
    Entry["接入方式<br/>Python Agent / CLI / --mcp"] --> Resolve["模型与鉴权解析<br/>resolve_model + preflight"]
    Resolve --> BrowserStart["Browser.start()<br/>Cloud / Local Chromium / Chrome / CDP"]
    BrowserStart --> ReplSpawn["Repl 启动子进程 worker<br/>注入 browser-harness 与 ax"]
    ReplSpawn --> Loop["Pydantic AI 循环<br/>模型生成 Python -> REPL 执行 -> 截图/输出回传"]
    Loop --> Judge["可选 Judge 终局核验<br/>返回 AgentHistoryList"]
```

## 源码运行时序图

以下基于 `browser_use/agent/service.py` 与 `browser_use/agent/loop.py` 展示 `Agent(...).run()` 的核心执行时序：

```mermaid
sequenceDiagram
    autonumber
    participant Caller as "User Code (Agent.run)"
    participant Svc as "Agent._run() (service.py)"
    participant Br as "Browser.start() (browser.py)"
    participant Repl as "Repl / worker.py (repl/)"
    participant EventLoop as "loop.run() (loop.py)"

    Caller->>Svc: "Agent(task, llm, browser).run(max_steps, timeout)"
    Svc->>Svc: "_build() + preflight 校验模型与密钥"
    Svc->>Br: "await self.browser.start() 获取 CDP 环境"
    Br-->>Svc: "返回 env (CDP URL / 代理配置)"
    Svc->>Repl: "创建 Repl(...) 与 Session(repl, max_steps, timeout)"
    Svc->>EventLoop: "await loop.run(self._agent, self.task, session)"
    loop 模型多步执行直到 finish 或达到 max_steps
        EventLoop->>Repl: "python(code) -> Repl.call() 在 worker 进程执行 CDP 操作"
        Repl-->>EventLoop: "返回脱敏 stdout/stderr 与按需截图"
    end
    EventLoop-->>Svc: "返回 AgentHistoryList"
    Svc->>Svc: "可选 _final_screenshot() 与 judge 评审并清理浏览器"
```

图依据：`browser_use/agent/service.py`（`Agent.run`、`Agent._run`）与 `browser_use/agent/loop.py`（`build_agent`、`run`）。

## 工程实践

- **版本锁定要求**：`pyproject.toml` 与 README 均强建议精确锁定版本（如 `browser-use==1.0.12`），且依赖说明中显式将 `google-genai` 钉在 `<3`、`pydantic-ai-slim` 钉在 `<3` 以规避破坏性接口变更。
- **纯本地免费运行配置**：默认 `Agent(task)` 会使用 Browser Use 网关模型 `bu-4.0` 与云端浏览器并触发登录/密钥校验；纯本地离线或自有密钥复现时，须同时显式指定 `llm=...`（如 `ChatOpenAI` / `ChatAnthropic` / `ChatGoogle`）与 `browser=Browser('chromium')`。
- **安全与隔离边界**：`sensitive_data`（`type_secret`）与 `allowed_domains`/`prohibited_domains` 在文档中明确标注为“面向对齐模型的防线而非安全沙箱”——模型编写的 Python 仍可主动读取变量或发起标准库网络请求，不可信任务应运行在容器或隔离虚拟机中；`ANONYMIZED_TELEMETRY=false` 可关闭匿名统计。

## 局限

- 本页基于提交 `8e6a1c1` 的静态代码与文档核对，未启动浏览器、未连接 Browser Use Cloud 或执行 `tests/ci` 测试集。
- 代码库本身采用 MIT 许可证，但云端浏览器、网关模型（`bu-4.0` 等）及 `search()` 网页搜索均为计费托管服务（另有独立服务条款与隐私政策）。
- 从 0.x 迁移时大量参数（如 `use_vision=True`、`planner_llm`、`DomService`、`CodeAgent`）已被移除或改为警告忽略，旧代码不能直接零改动升级。

## 关联页面

- [agent-tool-use-interface](../methods/agent-tool-use-interface.md)
- [coding-agent-verification-loops](../methods/coding-agent-verification-loops.md)

## 参考来源

- [上游 GitHub](https://github.com/browser-use/browser-use)
- [核对的 README](https://github.com/browser-use/browser-use/blob/8e6a1c11b8f869f066a8331f6c53975480946aee/README.md)
- [AGENTS.md](https://github.com/browser-use/browser-use/blob/8e6a1c11b8f869f066a8331f6c53975480946aee/AGENTS.md)
- [browser_use/agent/service.py](https://github.com/browser-use/browser-use/blob/8e6a1c11b8f869f066a8331f6c53975480946aee/browser_use/agent/service.py)
- [browser_use/mcp/cli_mcp.py](https://github.com/browser-use/browser-use/blob/8e6a1c11b8f869f066a8331f6c53975480946aee/browser_use/mcp/cli_mcp.py)
- [档案与版本信息](../../sources/repos/repo-browser-use-browser-use.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
