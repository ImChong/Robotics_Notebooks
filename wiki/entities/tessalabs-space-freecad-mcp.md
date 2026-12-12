---
type: entity
project_id: tessalabs-space-freecad-mcp
code: "https://github.com/tessalabs-space/freecad-mcp"
tags:
  - engineering-tools
  - caa-cfd
  - cad
status: complete
updated: 2026-12-12
summary: "FreeCAD MCP（Tessalabs）（tessalabs-space/freecad-mcp）是提供 FreeCAD 工程 MCP，包括参数扫描、绘图/渲染和可选 CAE 交接"
original:
  - ../../sources/repos/rank500-20261212-418.md
sources:
  - ../../sources/repos/rank500-20261212-418.md
  - ../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md
  - ../../sources/repos/tessalabs-space-freecad-mcp.md
---

# FreeCAD MCP（Tessalabs）（tessalabs-space/freecad-mcp）

## 一句话定义

FreeCAD MCP（Tessalabs）（tessalabs-space/freecad-mcp）是提供 FreeCAD 工程 MCP，包括参数扫描、绘图/渲染和可选 CAE 交接。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CAD | Computer-Aided Design | 计算机辅助设计与几何建模 |
| MCP | Model Context Protocol | 代理调用 CAD/可视化工具的协议 |
| FEM | Finite Element Method | 结构有限元分析方法 |

## 为什么重要

对 CAE 自动化而言，代理能否稳定完成任务，取决于工程步骤是否清楚、工具边界是否明确、结果是否保留可审查证据。提供 FreeCAD 工程 MCP，包括参数扫描、绘图/渲染和可选 CAE 交接；交接可涉及 defeaturing、材料/边界标签以及 Elmer、CalculiX、OpenFOAM、DEM。

## 核心原理

Tessa Labs 作者在 PyPI 发布 freecad-mcp-whitelist 0.2.1，明确区分 MCP 服务及独立安装且运行的 FreeCAD addon；可选 CAE 输出在工具层单列。

**项目自身范围：** Engineering MCP for FreeCAD with parametric sweeps and optional CAE handoff.

**工作流：** 在 FreeCAD 中构建/扫描参数，再按需整理模型和边界条件并转交 CAE 后端。

```mermaid
flowchart LR
    Agent["代理 / 用户需求"] --> MCP["tessalabs-space/freecad-mcp"]
    MCP --> FreeCAD["FreeCAD 建模 / 参数扫描 / 绘图与渲染"]
    FreeCAD --> Prep["可选前处理 (Defeaturing / 材料与边界标签)"]
    Prep -->|"可选 CAE 交接"| Solvers["CAE 后端 (Elmer / CalculiX / OpenFOAM / DEM)"]
```

**仓库映射说明：** 文章未给出该项目完整的 owner/repository URL；此处按文章中的项目名/描述与公开 GitHub 仓库匹配。引用时请以本页链接的仓库 README 为准。

## 工程实践

1. 从目标问题识别所需的 Skill、MCP、CLI 或软件接口，不把指导文件当成求解器。
2. 依照仓库 README 检查安装前提、软件/许可证、输入文件和输出证据。
3. 小规模运行并逐项核对几何、网格、边界、求解状态和物理量，再决定是否扩大任务。

文章所述的项目特征：提供 FreeCAD 工程 MCP，包括参数扫描、绘图/渲染和可选 CAE 交接；交接可涉及 defeaturing、材料/边界标签以及 Elmer、CalculiX、OpenFOAM、DEM。

### 源码运行时序图

**不适用**：仓库 `tessalabs-space/freecad-mcp` 经 `git clone` 核对返回 HTTP 404（Repository not found），无法读取 MCP Server 源码。

## 局限与风险

只核对同作者同项目包版公开合同；现有 GitHub README 无法读取。服务发现工具并不等同于模型创建成功或有限元结果经过验证。

CAE 交接是可选能力且依赖外部软件；边界标签和缺陷简化需要领域专家确认。

源码状态核验：该 GitHub 仓库于 2026-10-07 可公开访问。仓库 API 报告许可证为 NOASSERTION。 涉及商业软件时，安装包和有效许可证需由使用者自行提供。

## 关联页面

- [CAE / CFD 代理工具项目总览](../overview/cae-cfd-agent-skills-landscape.md)
- [FreeCAD MCP（sandraschi）](./sandraschi-freecad-mcp.md)

- [参数化 CAD 建模](../methods/parametric-cad-workflow.md)：了解几何参数、约束与可编辑模型。
- [工程仿真建模与验证](../methods/engineering-simulation-workflow.md)：了解模型设置、求解与验证。

## 参考来源

- [固定版本原文核对](../../sources/repos/rank500-20261212-418.md)

- [公众号文章原始资料归档](../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub 仓库资料归档](../../sources/repos/tessalabs-space-freecad-mcp.md)
- [tessalabs-space/freecad-mcp 官方仓库](<https://github.com/tessalabs-space/freecad-mcp>)

## 推荐继续阅读

- [项目 README](<https://github.com/tessalabs-space/freecad-mcp/blob/main/README.md>)
