---
type: entity
project_id: blender-skills
project: https://github.com/arjun988/blender-skills
code: https://github.com/arjun988/blender-skills
tags: [blender, coding-agents, mcp, 3d-assets, asset-pipeline, open-source]
status: complete
updated: 2026-12-09
related:
  - ./blender.md
  - ./scenario-blender-plugin.md
  - ./paper-apollo-blender.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/blender-skills.md
  - ../../sources/sites/blender-skills-project.md
summary: "Blender Skills 是一套 MIT 开源的代理技能包，含 94 个 Blender 工作流技能和 175 个参考文件；它通过 Blender MCP 将自然语言任务路由到专业建模、动画、资产检查与导出流程。"
original:
  - ../../sources/repos/blender-skills.md
---

# Blender Skills

**Blender Skills** 是一个面向 Cursor、Claude Code、Kiro 与 Codex 的 Blender 技能仓库。它把建模、材质、动画、场景搭建、物理效果、资产优化和格式导出等操作整理成可组合的代理技能，通过 Blender MCP 与运行中的 Blender 交互。

## 一句话定义

Blender Skills 是一套 MIT 开源的代理技能包，含 94 个 Blender 工作流技能和 175 个参考文件；它通过 Blender MCP 将自然语言任务路由到专业建模、动画、资产检查与导出流程。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MCP | Model Context Protocol | 技能通过 Blender MCP 插件调用 Blender 场景工具 |
| DCC | Digital Content Creation | Blender 所属的数字内容创作软件类别 |
| USD | Universal Scene Description | 技能列出的通用场景交换与导出格式之一 |
| GLTF | GL Transmission Format | 面向 3D 场景和模型交换的导出格式之一 |
| QA | Quality Assurance | 资产交付前的检查技能与清单 |

## 为什么重要

机器人仿真与展示项目常需制作机械外观、测试场景、碰撞代理和可视化素材。该仓库提供按任务编排的 Blender 工作流，可以减少从空场景开始搭建资产管线的摸索成本；其输出可作为 [Blender](./blender.md) DCC 流程的参考，再交给机器人仿真与资产工具验证。

## 核心机制与技能组织

- **`blender-director`：** 根据任务类型选择后续技能，并串接建模、材质、优化、QA 与导出等步骤。
- **专业技能：** 包含 hard-surface、procedural-modeling、rigging、physics-sim、collision-proxy、asset-optimization、export-pipeline 等方向，也覆盖多种艺术风格与环境创作。
- **共享参考资料：** 仓库提供 175 个参考文件，包含通用资产流程、MCP 集成、命名规范和检查清单等内容。
- **执行接口：** 技能文件由 coding agent 读取；场景操作依赖单独安装并运行的 Blender MCP 插件。README 提供将技能目录复制或挂载到客户端技能目录的方式。

## 原文核对

技能由助手按任务读取，运行时通过另一个 BlenderMCP 项目连接 Blender。作者将 Director 用于多阶段任务，并列出按工作类型选择单项技能的入口。

[官方资料核对与版本](../../sources/repos/blender-skills.md)

## 源码运行时序图

**不适用**。项目交付 SKILL.md、工作流和参考资料。可选运行桥接由另一个 BlenderMCP 仓提供，当前条目以技能集合为范围。

> 核对依据（2026-12-09）：<https://github.com/arjun988/blender-skills/tree/904f095d8f36a6e72adaebb08d07f884a074743d>、<https://blender-skills.vercel.app/getting-started/>。

## 工程实践

先在空白 Blender 工程检查宿主连接，再在实际工程限制资产修改范围。

面向机器人资产时，可将仓库用于“需求拆分 → 网格/场景制作 → 碰撞代理与优化 → USD/GLTF 等格式导出”的人工审核工作流。导出后仍应检查单位、坐标系、比例、拓扑与碰撞形状；机器人关节、惯量、URDF/MJCF 语义及仿真可用性需要通过专用工具补齐和验证，不能由通用 DCC 技能默认保证。进入训练或部署前应按 [Sim2Real](../concepts/sim2real.md) 流程核对仿真资产与目标环境。

## 机制与架构图

```mermaid
flowchart LR
  Agent["Coding Agent（Cursor / Claude Code / Kiro / Codex）"] --> Dir["blender-director（路由 94 个工作流技能与 175 个参考文件）"]
  Dir --> Skills["专业技能（hard-surface / rigging / physics-sim / collision-proxy / optimization / export）"]
  Skills -->|"通过 Blender MCP 插件"| Blender["运行中的 Blender（DCC 场景搭建与 QA 检查）"]
  Blender --> Export["导出 USD / GLTF 等 3D 资产"]
  Export -->|"人工核对单位、坐标系与惯量并补齐 URDF/MJCF"| Sim["机器人仿真与 Sim2Real 流程"]
```

## 局限与风险

- 该仓库主要是代理技能说明和参考文档，不是 Blender 本体、MCP 服务或机器人仿真框架；MCP 集成需要单独配置。
- 技能覆盖通用 3D 生产流程，没有提供完整的 URDF/MJCF 机器人导入与语义校验管线。
- MIT 是该技能仓库声明的许可；Blender 本体、MCP 插件及第三方素材各自有许可边界，使用时需分别核对。

## 关联页面

- [Blender（开源 3D 创作套件）](./blender.md) — 技能包所操作的 DCC 与资产处理环境。
- [Scenario for Blender](./scenario-blender-plugin.md) — 通过 Blender 插件和 MCP 将生成式资产能力接入 DCC。
- [APOLLO Blender](./paper-apollo-blender.md) — 面向机器人 URDD/URDF 与论文级可视化的专用 Blender 工具链。
- [Sim2Real](../concepts/sim2real.md) — 检查导出资产进入仿真与真机流程时的差异。

- [智能体技能封装](../methods/agent-skill-packaging.md)：了解可复用任务指引和资源。
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：对照工具契约、执行与反馈。

## 参考来源

- [官方项目页核对](../../sources/sites/blender-skills-project.md)
- [Blender Skills 仓库归档](../../sources/repos/blender-skills.md)
- [Blender Skills README](https://github.com/arjun988/blender-skills/blob/main/README.md)
- [Blender Skills 技能索引](https://github.com/arjun988/blender-skills/blob/main/SKILLS_GUIDE.md)

## 推荐继续阅读

- [Blender Skills 安装与使用说明](https://github.com/arjun988/blender-skills)
- [Blender MCP](https://github.com/ahujasid/blender-mcp) — 技能包所依赖的 Blender 连接插件。
