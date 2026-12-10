---
type: entity
project_id: shanputaoye-freecad-ai-skill
code: "https://github.com/shanputaoye/freecad-ai-skill"
tags:
  - engineering-tools
  - caa-cfd
  - cad
status: complete
updated: 2026-12-10
summary: "FreeCAD AI Skill（shanputaoye）（shanputaoye/freecad-ai-skill）是与 reyk 的同名项目独立"
sources:
  - ../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md
  - ../../sources/repos/shanputaoye-freecad-ai-skill.md
original: ../../sources/repos/shanputaoye-freecad-ai-skill.md
---

# FreeCAD AI Skill（shanputaoye）（shanputaoye/freecad-ai-skill）

## 一句话定义

FreeCAD AI Skill（shanputaoye）（shanputaoye/freecad-ai-skill）是与 reyk 的同名项目独立。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CAD | Computer-Aided Design | 计算机辅助设计与几何建模 |
| MCP | Model Context Protocol | 代理调用 CAD/可视化工具的协议 |
| FEM | Finite Element Method | 结构有限元分析方法 |

## 为什么重要

对 CAE 自动化而言，代理能否稳定完成任务，取决于工程步骤是否清楚、工具边界是否明确、结果是否保留可审查证据。与 reyk 的同名项目独立；仓库描述更偏 WorkBuddy、FreeCAD Python 脚本、插件开发和 PySide6 Copilot 集成。

## 核心原理

**项目自身范围：** WorkBuddy skill for FreeCAD modeling, scripting, and addon development.

**工作流：** 通过 WorkBuddy 技能把建模、脚本或插件开发任务指向 FreeCAD API 与 PySide6 工具链。

```mermaid
flowchart LR
    Task["CAD 建模 / 脚本 / 插件开发任务"] --> Skill["WorkBuddy Skill (shanputaoye/freecad-ai-skill)"]
    Skill --> FreeCAD["FreeCAD API (Python 脚本与几何建模)"]
    Skill --> PySide["PySide6 Copilot 工具链"]
    FreeCAD --> Check["小规模运行与核对 (几何 / 网格 / 边界 / 物理量)"]
    PySide --> Check
```

**仓库映射说明：** 文章未给出该项目完整的 owner/repository URL；此处按文章中的项目名/描述与公开 GitHub 仓库匹配。引用时请以本页链接的仓库 README 为准。

## 工程实践

1. 从目标问题识别所需的 Skill、MCP、CLI 或软件接口，不把指导文件当成求解器。
2. 依照仓库 README 检查安装前提、软件/许可证、输入文件和输出证据。
3. 小规模运行并逐项核对几何、网格、边界、求解状态和物理量，再决定是否扩大任务。

文章所述的项目特征：与 reyk 的同名项目独立；仓库描述更偏 WorkBuddy、FreeCAD Python 脚本、插件开发和 PySide6 Copilot 集成。

## 源码运行时序图

依据 `shanputaoye/freecad-ai-skill` `SKILL.md` 与 `scripts/ai_copilot_template.py`，展示 FreeCAD 1.1 PySide6 AI Copilot 面板从自然语言提问到执行建模脚本的交互路径。

```mermaid
sequenceDiagram
  autonumber
  participant User as "CAD 工程师 (FreeCAD Dock)"
  participant Panel as "QDockWidget (ai_copilot_template.py)"
  participant Worker as "QThread LLM 请求线程"
  participant FC as "FreeCAD / Part / PartDesign API"
  User->>Panel: 输入建模需求并可选附加 .md/.py 上下文
  Panel->>Worker: 拼接 SYSTEM_PROMPT (Qt6/PySide6 约束) 并调用 LLM API
  Worker-->>Panel: 返回流式回答与 ```python 代码块
  User->>Panel: 审核并点击执行代码块
  Panel->>FC: 在 FreeCAD 文档上下文执行参数化建模并导出 STEP/STL
```

## 局限与风险

与 reyk 的项目名称相同但代码仓不同；文章没有比较两者，不能假设支持范围一致。

源码状态核验：该 GitHub 仓库于 2026-10-07 可公开访问。仓库 API 报告许可证为 NOASSERTION。 

## 关联页面

- [CAE / CFD 代理工具项目总览](../overview/cae-cfd-agent-skills-landscape.md)
- [FreeCAD AI Skill（reyk）](./reyk-freecad-ai-skill.md)
- [Parametric CAD Workflow · 参数化 CAD 建模流程](../methods/parametric-cad-workflow.md)：该技能将 FreeCAD 建模、Python 脚本与插件开发指向参数化 CAD 建模流程，并强调在执行后核对几何与边界条件。
- [Agent Skill Packaging · 智能体技能封装](../methods/agent-skill-packaging.md)：其以 WorkBuddy Skill 形式封装 FreeCAD API 与 PySide6 工具链指引，是智能体技能封装在工程建模软件中的具体实践。

## 参考来源

- [公众号文章原始资料归档](../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub 仓库资料归档](../../sources/repos/shanputaoye-freecad-ai-skill.md)
- [shanputaoye/freecad-ai-skill 官方仓库](<https://github.com/shanputaoye/freecad-ai-skill>)

## 推荐继续阅读

- [项目 README](<https://github.com/shanputaoye/freecad-ai-skill/blob/main/README.md>)
