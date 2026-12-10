---
type: entity
tags: [software, cad, mcp, llm-agents, freecad, parametric-modeling, open-source, hardware, fem]
status: complete
updated: 2026-12-10
related:
  - ./freecad.md
  - ./cad-skills.md
  - ./multi-agent-cad.md
  - ./cli-anything.md
  - ./step2urdf.md
  - ./urdf-studio.md
  - ./3dgenstudio.md
  - ./drawio-scientific-illustrator.md
  - ../concepts/model-context-protocol.md
  - ./unreal-mcp.md
  - ../concepts/text-to-cad.md
  - ../concepts/urdf-robot-description.md
  - ../concepts/remote-procedure-call.md
  - ./grpc.md
  - ../queries/simulation-physics-fidelity.md
original:
  - ../../sources/repos/freecad-mcp.md
sources:
  - ../../sources/repos/freecad-mcp.md
  - ../../sources/repos/3dgenstudio.md
  - ../../sources/papers/birrell_nelson_implementing_rpc_tocs_1984.md
  - ../../sources/sites/modelcontextprotocol-io.md
  - ../../sources/sites/unreal-mcp-in-unreal-editor.md
summary: "FreeCAD MCP（neka-nat/freecad-mcp）用 Addon RPC + PyPI MCP server 把桌面 FreeCAD 暴露给 Claude 等代理：建改对象、执行 Python、截图审图、插标准件与 CalculiX FEM，是机器人硬件链路中「自然语言驱动已有 CAD」的轻量桥接。"
---

# FreeCAD MCP

**FreeCAD MCP** 是 [neka-nat/freecad-mcp](https://github.com/neka-nat/freecad-mcp) 开源的 **Model Context Protocol（MCP）桥接栈**：在已安装的 [FreeCAD](./freecad.md) 内加载 **MCP Addon 工作台** 并启动 **RPC 服务**，同时用 PyPI 包 **`freecad-mcp`**（`uvx freecad-mcp`）向 Claude Desktop 等 MCP 宿主注册工具，使编码代理能以自然语言 **创建/编辑 CAD 对象、执行 FreeCAD Python、截取视图、插入标准件、触发 CalculiX FEM**——无需另起 build123d 或商业 CAD 会话。

## 一句话定义

FreeCAD MCP 用桌面 Addon RPC 服务与 `freecad-mcp` MCP Server 把本地 FreeCAD 桌面会话直接暴露给编码代理，实现对话式建模、截图审图与 CalculiX FEM 结构初评。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MCP | Model Context Protocol | 代理与外部工具/数据源的开放互操作协议；见 [MCP 概念页](../concepts/model-context-protocol.md) |
| CAD | Computer-Aided Design | 计算机辅助设计，硬件结构建模 |
| RPC | Remote Procedure Call | 远程过程调用；Addon 在 FreeCAD 内暴露 Python API（概念见 [RPC](../concepts/remote-procedure-call.md)） |
| FEM | Finite Element Method | 有限元法，结构应力/变形分析 |
| URDF | Unified Robot Description Format | ROS 生态统一的机器人连杆/关节描述格式 |
| STEP | Standard for the Exchange of Product model data | 工业 B-rep 零件/装配交换格式 |
| LLM | Large Language Model | 大语言模型，常作自然语言 CAD 接口 |

## 为什么重要（对机器人栈）

1. **复用桌面 CAD 真值：** 机器人夹具、法兰、支架常在 [FreeCAD](./freecad.md) 中参数化建模并导出 **STEP/STL**；本桥让代理直接操作 **同一 FreeCAD 会话**，而不是在 headless 脚本栈与 GUI 真值之间漂移。
2. **与 Text-to-CAD 路线互补：** [文字生成 CAD](../concepts/text-to-cad.md) 强调 **LLM + 参数化脚本**；FreeCAD MCP 走 **「已有专业 CAD + MCP 工具」**——适合工程师本机已装 FreeCAD、希望用 Claude/Cursor 等 **对话式改模型** 的场景（README 演示含法兰、玩具车、**2D 工程图转 3D**）。
3. **视觉审图闭环：** `get_view` 返回活动视图截图，代理可据图迭代——对齐 CAD Skills 的 **snapshot 校验** 思想，但宿主是 **FreeCAD 原生渲染**。
4. **结构初评入口：** `run_fem_analysis` 对接 **FEM 工作台 + CalculiX**，可粗评支架刚度；进入 RL/MPC 前仍须按 [仿真物理保真度](../queries/simulation-physics-fidelity.md) 核对 **惯量、碰撞简化与接触动力学**（FEM ≠ 仿真器）。
5. **下游 URDF 链不变：** 建模完成后仍可导出 STEP → [step2urdf](./step2urdf.md) / 社区 **CROSS/RobotCAD** 插件 → [URDF（统一机器人描述格式）](../concepts/urdf-robot-description.md)。

## 核心架构

| 组件 | 角色 |
|------|------|
| **FreeCAD Addon**（`addon/FreeCADMCP`） | 安装到各 OS 的 `Mod/`；工作台内 **Start RPC Server**；可选 **Auto-Start**、**Remote Connections** + IP 白名单 |
| **MCP Server**（`freecad-mcp` on PyPI） | `uvx freecad-mcp` 启动；在宿主 `mcpServers` 注册；将 MCP tool call 转为 RPC |
| **FreeCAD Python API** | `execute_code` 等工具的最终执行面；可调用 Part Design、Assembly、Robot 等工作台 |

## MCP 工具一览

| 工具 | 机器人相关用法 |
|------|----------------|
| `create_document` / `create_object` / `edit_object` / `delete_object` | 参数件、支架、法兰等迭代建模 |
| `execute_code` | 批量改尺寸、导出 STEP/STL、驱动装配约束 |
| `insert_part_from_library` / `get_parts_list` | 插入螺钉、轴承等 **FreeCAD-library** 标准件 |
| `get_view` | 代理视觉反馈与审图 |
| `get_objects` / `get_object` | 读取文档树，核对 link 划分前的几何 |
| `run_fem_analysis` | CalculiX 应力/位移摘要（悬臂等结构件粗评） |

## 流程总览

```mermaid
flowchart LR
  subgraph host["MCP 宿主"]
    CL[Claude Desktop / Cursor 等]
    MCP[freecad-mcp\nPyPI MCP server]
  end
  subgraph desktop["本机 / 远程"]
    ADDON[FreeCAD MCP Addon\nRPC Server]
    FC[FreeCAD\nPython API]
  end
  subgraph down["机器人下游"]
    STEP[STEP / STL]
    URDF[URDF / 仿真]
  end
  CL --> MCP
  MCP -->|RPC| ADDON
  ADDON --> FC
  FC -->|导出| STEP
  STEP --> URDF
```

## 源码运行时序图

以下时序图依据 `neka-nat/freecad-mcp`（`main` 分支）源码核对绘制，核对路径：`src/freecad_mcp/server.py`、`src/freecad_mcp/operations/core.py`、`src/freecad_mcp/freecad_client.py`、`addon/FreeCADMCP/rpc_server/rpc_server.py`、`addon/FreeCADMCP/rpc_server/gui_dispatch.py`（另提供 `execute_code_headless` 通过 `src/freecad_mcp/headless.py` 直接调用 `freecadcmd` 子进程，不经 GUI RPC）。

```mermaid
sequenceDiagram
  autonumber
  participant Host as "MCP Host (Claude / Cursor)"
  participant MCP as "FastMCP Server (server.py)"
  participant Ops as "operations/core.py"
  participant Client as "FreeCADConnection (freecad_client.py)"
  participant RPC as "FilteredXMLRPCServer / FreeCADRPC (rpc_server.py)"
  participant Disp as "dispatch_to_gui (gui_dispatch.py)"
  participant GUI as "FreeCAD GUI 主线程"

  GUI->>RPC: start_rpc_server(): 监听 127.0.0.1:9875，init_waker() + start_heartbeat()
  Host->>MCP: 启动 server.py (stdio / streamable-http / sse)
  MCP->>Client: server_lifespan() -> get_freecad_connection() 探测 get_rpc_status

  Host->>MCP: 调用工具 (create_object / edit_object / execute_code / run_fem_analysis)
  MCP->>Ops: anyio.to_thread.run_sync 分发至对应 *_operation()
  Ops->>Client: 调用 create_object() / execute_code() / run_fem_analysis()
  Client->>RPC: XML-RPC HTTP POST (_TimeoutTransport + Bearer/Basic Auth)
  RPC->>RPC: validate_allowed_ips 与 auth_token 校验
  RPC->>Disp: dispatch_to_gui(task, timeout, queue_timeout)
  Disp->>GUI: 写入 _rpc_request_queue 并触发 Qt _WakeSignal
  Note over Disp,GUI: process_gui_tasks() 受鼠标拖拽保护(MOUSE_DEFER_MAX_S=5s)与卡死熔断约束
  GUI->>GUI: 在 FreeCAD.ActiveDocument / CalculiX 上执行并写入 response_queue
  Disp-->>RPC: 返回执行结果字典
  RPC-->>Client: XML-RPC 响应
  Opt include_screenshot=True 且非 --only-text-feedback
    Ops->>Client: _optional_screenshot() -> get_active_screenshot()
    Client->>RPC: XML-RPC 请求 view_manager.save_active_screenshot()
    RPC-->>Ops: Base64 PNG 截图
  end
  Ops-->>MCP: TextContent / ImageContent / ErrorResponse
  MCP-->>Host: CallToolResult
```

## 与相近方案的对照

| 方案 | 几何宿主 | 代理接口 | 强项 |
|------|----------|----------|------|
| **FreeCAD MCP** | 桌面 **FreeCAD** | MCP + RPC | 零脚本栈迁移、GUI 真值、FEM/Robot 插件生态 |
| [CLI-Anything](./cli-anything.md) `cli-anything-freecad` | 桌面 **FreeCAD**（生成式 harness） | Click CLI + SKILL + Hub | 结构化命令/JSON、可 Hub 安装、可 refine；非 MCP 会话桥 |
| [CAD Skills](./cad-skills.md) | **build123d**（OCP） | Agent Skills + CLI | 无头 CI、`gen_urdf()`、制造/打印 skill 链 |
| [Draw.io Scientific Illustrator](./drawio-scientific-illustrator.md) | 桌面 **draw.io** | Codex Skill + MCP | 可见逐步科研插图、可编辑 `.drawio` |
| [Unreal MCP](./unreal-mcp.md) | **Unreal Editor**（官方内嵌） | HTTP+SSE loopback | UE 场景/资产 Tools、Tool Search；非机械 CAD |
| [文字生成 CAD](../concepts/text-to-cad.md) 商业路线 | Zoo / Fusion 等 | 厂商 API | 制造向 B-rep、企业工作流 |
| 纯 OpenSCAD/CadQuery + LLM | 脚本执行 | 终端/代码 | Git 友好、参数化极强 |

**推荐心智：** 本机已深度使用 FreeCAD 做硬件且宿主走 MCP → **FreeCAD MCP**；要可安装 CLI + Hub/SKILL 生态 → [CLI-Anything](./cli-anything.md)；从零脚本化、要 URDF skill 与切片链 → **CAD Skills**；可 **串联**（MCP/CLI 出 STEP → step2urdf）。

## 工程实践与部署要点

- **Addon 路径（因 OS/发行版而异）：** Linux `~/.FreeCAD/Mod/` 或 `~/.local/share/FreeCAD/v1-1/Mod/`；macOS `~/Library/Application Support/FreeCAD/v1-1/Mod/`；Windows `%APPDATA%\FreeCAD\Mod\`。
- **宿主依赖：** [uv](https://docs.astral.sh/uv/) / `uvx`；Python **≥3.12**。
- **远程：** Addon 侧开启 **Remote Connections** 并配置 **Allowed IPs**；MCP server 加 `--host <FreeCAD机器IP>`。
- **Token 节省：** `--only-text-feedback` 跳过图像类反馈。

## 常见误区或局限

- **不是 URDF 生成器：** 本体不导出 URDF；需依赖 FreeCAD **Robot/CROSS/RobotCAD** 插件或 **STEP → step2urdf** 下游。
- **需要 GUI FreeCAD 常驻：** 与 headless build123d 不同；不适合纯 CI 无人值守批量（除非远程桌面/容器化 GUI）。
- **`execute_code` 风险：** 任意 Python 等同本机 FreeCAD 权限；应对不可信 prompt 保持警惕。
- **FEM 结果≠仿真动力学：** CalculiX 摘要用于结构粗评，不能替代 MuJoCo/Isaac 接触丰富仿真。
- **远程 RPC 安全：** 绑定 `0.0.0.0` 时必须配置 **IP 白名单**，避免内网未授权操控。

## 关联页面

- [FreeCAD（开源参数化机械 CAD）](./freecad.md)
- [CAD Skills（LLM 驱动 CAD 技能）](./cad-skills.md)
- [Multi-Agent CAD（MAC）](./multi-agent-cad.md) — 无头 build123d 四段编排；本页是 GUI FreeCAD 真值
- [CLI-Anything（HKUDS）](./cli-anything.md) — 含 `cli-anything-freecad` 生成式 CLI harness；与本页 MCP 桥对照
- [step2urdf（STEP→URDF 浏览器转换）](./step2urdf.md)
- [URDF-Studio（URDF/MJCF 设计工作站）](./urdf-studio.md)
- [3D Gen Studio（ComfyUI 网格生产 + MCP）](./3dgenstudio.md) — 同属 MCP 自动化，但目标是 **mesh 管线** 而非 FreeCAD B-rep
- [Draw.io Scientific Illustrator](./drawio-scientific-illustrator.md) — **桌面 draw.io** 的 live MCP 科研插图；同属「代理驱动本机 GUI」，目标是 2D 矢量框图而非 CAD
- [Unreal MCP](./unreal-mcp.md) — **UE 编辑器内嵌**官方 MCP（HTTP）；同属「代理驱动专业软件」，目标是实时 3D 场景而非 FreeCAD B-rep
- [文字生成 CAD（Text-to-CAD）](../concepts/text-to-cad.md)
- [URDF（统一机器人描述格式）](../concepts/urdf-robot-description.md)
- [Model Context Protocol（MCP）](../concepts/model-context-protocol.md) — 协议层 Host/Client/Server 与传输
- [远程过程调用（RPC）](../concepts/remote-procedure-call.md) · [gRPC](./grpc.md)
- [仿真物理保真度链路](../queries/simulation-physics-fidelity.md)

- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：对照工具契约、执行与反馈。
- [参数化 CAD 建模](../methods/parametric-cad-workflow.md)：了解几何参数、约束与可编辑模型。

## 参考来源

- [freecad-mcp 仓库源归档](../../sources/repos/freecad-mcp.md)
- [FreeCAD MCP GitHub README](https://github.com/neka-nat/freecad-mcp)
- [RPC 概念源头（Birrell & Nelson）](../../sources/papers/birrell_nelson_implementing_rpc_tocs_1984.md)
- [MCP 官方文档归档](../../sources/sites/modelcontextprotocol-io.md)
- [FreeCAD 用户 Wiki](https://wiki.freecad.org)

## 推荐继续阅读

- [neka-nat/freecad-mcp](https://github.com/neka-nat/freecad-mcp) — 安装、Claude Desktop 配置与 demo GIF
- [Model Context Protocol 文档](https://modelcontextprotocol.io) — 协议一手入口
- [FreeCAD-library](https://github.com/FreeCAD/FreeCAD-library) — `insert_part_from_library` 标准件来源
- [galou/freecad.cross](https://github.com/galou/freecad.cross) — FreeCAD 内 ROS URDF/xacro 工作台
