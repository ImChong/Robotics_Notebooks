---
type: entity
project_id: cai-aa-cae-agent-hub
code: "https://github.com/Cai-aa/CAE-Agent-Hub"
tags:
  - engineering-tools
  - caa-cfd
  - engineering
status: complete
updated: 2026-12-12
summary: "CAE Agent Hub（Cai-aa/CAE-Agent-Hub）是面向工程仿真的代理工具集合，将 Skill 工作流与 MCP 软件接口分层"
original:
  - ../../sources/repos/next500-20261212-0119-cai-aa-cae-agent-hub.md
sources:
  - ../../sources/repos/next500-20261212-0119-cai-aa-cae-agent-hub.md
  - ../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md
  - ../../sources/repos/cai-aa-cae-agent-hub.md
---

# CAE Agent Hub（Cai-aa/CAE-Agent-Hub）

## 一句话定义

CAE Agent Hub（Cai-aa/CAE-Agent-Hub）是面向工程仿真的代理工具集合，将 Skill 工作流与 MCP 软件接口分层。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AI | Artificial Intelligence | 以代理调用工程工具的人工智能能力 |
| CAE | Computer-Aided Engineering | 计算机辅助工程工具与工作流 |
| API | Application Programming Interface | 软件之间调用功能的接口 |

## 为什么重要

对 CAE 自动化而言，代理能否稳定完成任务，取决于工程步骤是否清楚、工具边界是否明确、结果是否保留可审查证据。面向工程仿真的代理工具集合，将 Skill 工作流与 MCP 软件接口分层；覆盖 Abaqus、Fluent、Workbench、Ansys Electronics Desktop、Altair HyperWorks、LAMMPS、OVITO、CalculiX，以及 FreeCAD→Elmer FEM→ParaView 开源链路。

## 核心原理

**项目自身范围：** MCP 服务、可复用 Skill、求解器自动化流程与浏览器结果查看器。

**工作流：** 按“说明流程的 Skill”与“驱动软件的 MCP”分别选取；Abaqus 技能再分几何、材料、网格、接触、拓扑优化等阶段。

官方 README 还列出 Peridigm MCP 和 Adams MCP：前者标为原型并提供已验证配置，后者的实时集成尚未验证。FEP Agent Hub 协调 FreeCAD、Elmer FEM 与 ParaView，涵盖热、结构、电磁及层流配置。求解计算由对应工程软件或求解器执行，MCP 和 Skill 负责接口与流程。

## 工程实践

1. 从目标问题识别所需的 Skill、MCP、CLI 或软件接口，不把指导文件当成求解器。
2. 依照仓库 README 检查安装前提、软件/许可证、输入文件和输出证据。
3. 小规模运行并逐项核对几何、网格、边界、求解状态和物理量，再决定是否扩大任务。

文章所述的项目特征：面向工程仿真的代理工具集合，将 Skill 工作流与 MCP 软件接口分层；覆盖 Abaqus、Fluent、Workbench、ANSYS EDT、Altair HyperWorks、LAMMPS、OVITO、CalculiX，以及 FreeCAD→Elmer FEM→ParaView 开源链路。

## 局限与风险

工业软件桥接依赖本机软件安装及许可证；仓库中工具覆盖与成熟度需按具体模块检查。

源码状态核验：该 GitHub 仓库于 2026-10-07 可公开访问。仓库标注许可证为 MIT；具体模块的运行状态和验证范围以各自文档为准。 涉及商业软件时，安装包和有效许可证需由使用者自行提供。

## 源码运行时序图

本仓库是多软件适配器集合（`MCP/ANSA`、`MCP/Ansys`、`MCP/CST`、`MCP/COMSOL` 等各自独立启动），下图仅取其中 `MCP/ANSA` 一个适配器的实际调用链作代表，其余适配器未逐一核对。

入口：外部 MCP 进程 `python -m ansa_mcp`（或 `python server.py`，`pyproject.toml` 中 `ansa-mcp = "ansa_mcp.__main__:main"`）；ANSA 内由用户加载 `ansa_plugin/start_ansa_mcp.py`。

```mermaid
sequenceDiagram
    participant C as MCP 客户端 (Codex / Claude 等)
    participant S as src/ansa_mcp/server.py<br/>FastMCP 工具
    participant L as bridge_client.py<br/>LiveBridgeClient
    participant R as ansa_plugin/ansa_mcp_bridge/runtime.py<br/>BridgeRuntime
    participant H as handlers.py<br/>HandlerRegistry
    participant A as ANSA Python API / 数据库

    Note over R: ANSA 内运行 start_ansa_mcp.py → ansa_mcp_bridge.start()；GUI 定时器 _poll_network 轮询 server.poll()（127.0.0.1）
    C->>S: python -m ansa_mcp → __main__.main() → mcp.run() (stdio)
    C->>S: 调用工具，如 get_live_entity / run_live_model_checks
    S->>L: live.call(method, params)
    L->>L: 读 bridge.json（host/port/token），socket.create_connection
    L->>R: 经 HMAC 互认证的换行 JSON 请求
    R->>R: dispatch(method, params)：monitor.begin，必要时取模型快照
    R->>H: registry.dispatch(method, params)
    H->>A: 调用 ANSA API 读取/检查
    A-->>H: 结果
    H-->>R: 结果 (JSON 化)
    R->>R: monitor.finish、refresh_session、刷新仪表盘
    R-->>L: 响应
    L-->>S: 返回
    S-->>C: 工具结果
    opt 写操作：execute_live_ansa_operation / execute_live_ansa_python_step
        S->>L: live.call_persistent_write(method, params, operation_id)
        L->>R: 同上，带 expected_database / session_nonce / deck / confirm 校验参数
    end
```

图依据：Cai-aa/CAE-Agent-Hub@56705e0，读过 README.md（根）、MCP/ANSA/README.md、MCP/ANSA/pyproject.toml、server.py、src/ansa_mcp/__main__.py、server.py（部分工具）、bridge_client.py（call / call_persistent_write / _call 开头）、ansa_plugin/start_ansa_mcp.py（开头）、ansa_plugin/ansa_mcp_bridge/runtime.py（dispatch、_poll_network）；HMAC 握手细节、handlers.py 内部与 ANSA 侧 API 具体调用未读。

## 关联页面

- [CAE / CFD 代理工具项目总览](../overview/cae-cfd-agent-skills-landscape.md)
- [Abaqus Agent Skills](./1348109517-abaqus-agent-skills.md)

- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)：了解技能被调用时的任务流程与反馈。
- [智能体技能封装](../methods/agent-skill-packaging.md)：了解任务指引、可复用资源与边界。

## 参考来源

- [固定原文核对](../../sources/repos/next500-20261212-0119-cai-aa-cae-agent-hub.md)：Adams 验证页仅报告两个受限原生批处理样例，四杆与驱动箱体分别导出 51 与 101 个力值采样（包含初始点）；live listener 不可用，工具把结果导出不等于已验证在线集成。

- [公众号文章原始资料归档](../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub 仓库资料归档](../../sources/repos/cai-aa-cae-agent-hub.md)
- [Cai-aa/CAE-Agent-Hub 官方仓库](<https://github.com/Cai-aa/CAE-Agent-Hub>)
- 源码核对（2026-11-02）：Cai-aa/CAE-Agent-Hub@56705e0，读过根 README.md 与 MCP/ANSA 下 README.md、pyproject.toml、server.py、src/ansa_mcp/{__main__,server,bridge_client}.py、ansa_plugin/start_ansa_mcp.py、ansa_plugin/ansa_mcp_bridge/runtime.py；时序图仅覆盖 MCP/ANSA 适配器，依据以上文件，未运行代码。

## 推荐继续阅读

- [项目 README](<https://github.com/Cai-aa/CAE-Agent-Hub/blob/main/README.md>)
