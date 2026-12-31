---
type: method
tags: [agent, tools, interfaces]
status: complete
updated: 2026-12-31
summary: "为智能体访问外部程序、数据或服务定义可调用接口和结果反馈。"
sources:
  - ../../sources/sites/method-agent-tool-use-interface-primary-20261126.md
  - ../../sources/blogs/openai_harness_engineering_2026-02-11.md
original:
  - ../../sources/sites/method-agent-tool-use-interface-primary-20261126.md
related:
  - ../entities/ultralytics-mcp.md
  - ../entities/paper-obs2act.md
  - ../entities/paper-miniskydive.md
  - ../entities/cmu-11768-assignment-1-harness.md
  - ../entities/nvidia-auto-ontology.md
  - ../entities/humanoit.md
  - ../entities/talos-engine.md
  - ../entities/kawaii-physics.md
  - ./agent-skill-packaging.md
  - ../entities/interoperable-context-letter.md
  - ./coding-agent-verification-loops.md
  - ../concepts/agentic-software-factory-harness.md
---

# Agent Tool-use Interface · 智能体工具调用接口

## 一句话定义

定义模型与执行器之间可检查的名称、参数、权限、结果和失败契约。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MCP | Model Context Protocol | 定义服务端工具发现与调用 |
| RPC | Remote Procedure Call | 以请求身份将调用与响应关联 |
| API | Application Programming Interface | 执行器供调用方使用的功能边界 |

## 为什么重要

参数合法与获得授权属于不同层；成功响应也未必表示任务所需状态已落地。可校验的返回字段与错误类别让使用方区分请求错误、业务失败和完成。

## 主要技术路线（核心机制）

MCP 的工具列表接口可分页；调用携带工具名和参数。输出同时可能包含供人阅读的内容、供机器校验的结构化结果。将 JSON-RPC 协议错误与结果里标记的执行错误分开统计。

```mermaid
flowchart LR
  N0["发现工具并读取参数契约"]
  N1["模型提出调用"]
  N2["校验参数与实际授权"]
  N3["执行受控操作"]
  N4["验证返回和业务状态"]
  N0 --> N1
  N1 --> N2
  N2 --> N3
  N3 --> N4
```

## 工程实践

只读机器人运行记录的示例返回 run_id、输出工件与观测时间；无记录应返回可识别的结果；如果接口涉及状态变更，应在执行前确认对象和动作，并核验真实状态，而不是只依赖成功字串。

## 局限与风险

工具注解不是可靠的授权证明；外部返回是数据而非指令。客户端应限制细粒度超时和副作用，写入结果不确定时先查询状态，不盲目重试。

## 关联页面

- [Ultralytics MCP](../entities/ultralytics-mcp.md) — 将视觉模型开发任务封装为权限受限的工具；区分异步作业提交、完成和费用。

- [Obs2Act](../entities/paper-obs2act.md)：结构化证据与工具进化的实例。

- [Unity-MCP：AI Game Developer 编辑器桥接](../entities/unity-mcp-ivanmurzak.md) — Unity 编辑器 RQL 查询、C# 执行、截图及测试工具；支持本地或云端 MCP，由 CLI 或技能编排。
- [Godot-MCP：Godot 编辑器与运行时工具](../entities/godot-mcp-ivanmurzak.md) — Godot C# addon 与共享 MCP server 将 RQL、脚本构建、截图及 playtest 接入 Agent；提供本地和云端模式。
- [MCP for Blender：Blender 双向工具桥](../entities/mcp-for-blender.md) — 原 blender-mcp，以 Python MCP stdio 服务与 Blender 内 TCP addon 连接模型和实时场景，支持 Python、视觉反馈和可选外部资产服务。
- [GamRef MCP：游戏界面设计参考服务](../entities/gamref-mcp.md) — 面向 Agent 的游戏 UI 参考检索服务，返回模式摘要、层级树、设计 tokens、九宫格及状态机；非编辑器控制器，未确认开源。

- [Context Mode](../entities/context-mode.md)：工具结果可先本地索引再给 Agent 短指针；工具执行与授权并未消失。

- [CMU 11-768 作业 1：工具调用和上下文压缩](../entities/cmu-11768-assignment-1-harness.md)

- [Brainμ-MCP](../entities/brainmu-mcp.md)：跨领域工具接口实例，对照本地权限、只读过滤与事件对齐验证。

- [NVIDIA Auto Ontology](../entities/nvidia-auto-ontology.md)：将经过审核的业务概念映射到表列与 SQL，通过只读 MCP 白名单返回答案、SQL 和行；数据语义不等于机器人动作授权。
- [Freefall：语音桌面智能体](../entities/freefall.md)：对照模型发出逐行动作、客户端检查并执行，再从新画面获得反馈的桌面闭环。

- [PdfCraft](../entities/pdfcraft.md)：本地 PDF 操作封装为结构化 CLI 工具和可选 MCP，而非让智能体直接操控界面。

- [OpenUI](../entities/thesys-openui.md)：把工具结果渲染为可交互界面；不代替工具执行与授权层。
- [Logto](../entities/logto.md)：在与机器人任务服务对接时分开应用身份、API 权限与组织归属。

- [Freehand](../entities/paper-freehand.md) — 比较少预设的通用工具与不同模型规模，明确外部权限边界不随接口简化而取消。

- [Interoperable Context 公开信](../entities/interoperable-context-letter.md)：跨工具共享上下文的行业倡议；能读到相同资料不等于获得相同的工具权限。
- [SALMONN-duo](../entities/paper-salmonn-duo.md)：全双工语音前端持续互动，异步后端按需执行工具任务。

- [Obscura](../entities/obscura-browser.md)：浏览器作为 Agent 工具运行时，需分别核对协议接口和真实页面行为。
- [PraisonAI](../entities/praisonai.md)：本地推理不自动约束工具出站，仍需逐个验证工具端点和权限。
- [智能体技能封装](agent-skill-packaging.md)
- [Agent Skill 封装 vs MCP 工具契约 vs CLI/SDK 调用接口](../comparisons/agent-skill-packaging-vs-mcp-cli-tool-interfaces.md)
- [验证闭环](coding-agent-verification-loops.md)
- [nanolize](../entities/nvlabs-nanolize.md)：在编码智能体重写仓库前冻结原实现的验收检查。
- [智能体软件工厂 Harness](../concepts/agentic-software-factory-harness.md)

- [MiniSkydive](../entities/paper-miniskydive.md)：桌面异步感知、动作后复核和可中断共享上下文，非机器人低层控制验证。

## 参考来源

- [Model Context Protocol：Tools（2025-06-18） 核读归档](../../sources/sites/method-agent-tool-use-interface-primary-20261126.md)
- [原页面关联资料](../../sources/blogs/openai_harness_engineering_2026-02-11.md)

## 推荐继续阅读

- [Model Context Protocol：Tools（2025-06-18）](https://modelcontextprotocol.io/specification/2025-06-18/server/tools)

## 角色和游戏编辑器中的工具边界

[Humanoit](../entities/humanoit.md) 使用本地配对与编辑权限；[Talos Engine](../entities/talos-engine.md) 将场景编辑和自测回放分开；[Kawaii Physics](../entities/kawaii-physics.md) 的工具用于编辑器调参与采样，不参与逐帧动画求解。
