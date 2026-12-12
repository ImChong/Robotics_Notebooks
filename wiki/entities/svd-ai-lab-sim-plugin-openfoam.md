---
type: entity
project_id: svd-ai-lab-sim-plugin-openfoam
code: "https://github.com/svd-ai-lab/sim-plugin-openfoam"
tags:
  - engineering-tools
  - svd-ai-lab
  - caa-cfd
  - mcp
status: complete
updated: 2026-12-12
summary: "sim-plugin-openfoam（svd-ai-lab/sim-plugin-openfoam）是sim-cli 的 OpenFOAM 外置驱动插件，提供运行算例、检查结果和可回放 CFD 产物的代理接口"
original:
  - ../../sources/repos/rank500-20261212-416.md
sources:
  - ../../sources/repos/rank500-20261212-416.md
  - ../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md
  - ../../sources/repos/svd-ai-lab-sim-plugin-openfoam.md
---

# sim-plugin-openfoam（svd-ai-lab/sim-plugin-openfoam）

## 一句话定义

sim-plugin-openfoam（svd-ai-lab/sim-plugin-openfoam）是sim-cli 的 OpenFOAM 外置驱动插件，提供运行算例、检查结果和可回放 CFD 产物的代理接口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MCP | Model Context Protocol | 代理与工程软件工具的交互协议 |
| CAE | Computer-Aided Engineering | 计算机辅助工程软件与分析 |
| API | Application Programming Interface | 软件可供自动化调用的接口 |

## 为什么重要

对 CAE 自动化而言，代理能否稳定完成任务，取决于工程步骤是否清楚、工具边界是否明确、结果是否保留可审查证据。sim-cli 的 OpenFOAM 外置驱动插件，提供运行算例、检查结果和可回放 CFD 产物的代理接口；它与 sim-cli 主仓分属不同仓库。

## 核心原理

SVD AI Lab 作者在 PyPI 发布的 0.1.0 明确以 Python entry_points 作为 sim-cli 的外置 OpenFOAM 驱动入口，使用项目环境判定可用插件。

**项目自身范围：** OpenFOAM driver plugin for sim-cli that runs cases and inspects results.

**工作流：** sim-cli 发现插件后将 OpenFOAM 驱动注册为可用求解器；代理通过 CLI 发起运行并读取产物。

```mermaid
flowchart LR
    Agent["代理 / 用户通过 CLI 发起任务"] --> SimCLI["sim-cli 主工具"]
    Plugin["sim-plugin-openfoam (外置驱动插件)"] -->|"发现并注册为可用求解器"| SimCLI
    SimCLI -->|"运行算例"| OpenFOAM["本地 OpenFOAM 求解器"]
    OpenFOAM -->|"输出可回放 CFD 产物"| Inspect["结果检查 (几何 / 网格 / 边界 / 求解状态 / 物理量)"]
    Inspect --> Agent
```

**仓库映射说明：** 文章未给出该项目完整的 owner/repository URL；此处按文章中的项目名/描述与公开 GitHub 仓库匹配。引用时请以本页链接的仓库 README 为准。

## 工程实践

1. 从目标问题识别所需的 Skill、MCP、CLI 或软件接口，不把指导文件当成求解器。
2. 依照仓库 README 检查安装前提、软件/许可证、输入文件和输出证据。
3. 小规模运行并逐项核对几何、网格、边界、求解状态和物理量，再决定是否扩大任务。

文章所述的项目特征：sim-cli 的 OpenFOAM 外置驱动插件，提供运行算例、检查结果和可回放 CFD 产物的代理接口；它与 sim-cli 主仓分属不同仓库。

### 源码运行时序图

**不适用**：仓库 `svd-ai-lab/sim-plugin-openfoam` 经 `git clone` 核对返回 HTTP 404（Repository not found），无法读取插件源码与入口。

## 局限与风险

PyPI 作者发布说明可查但原 GitHub 本次无法取文件，未运行安装、求解器或验证其 CFD 数值。

插件不包含 OpenFOAM 许可证问题，但需安装兼容 OpenFOAM 与 sim-cli；测试与可重复性以插件仓库为准。

源码状态核验：该 GitHub 仓库于 2026-10-07 可公开访问。仓库 API 报告许可证为 Apache-2.0。 

## 关联页面

- [CAE / CFD 代理工具项目总览](../overview/cae-cfd-agent-skills-landscape.md)
- [sim-plugin-starccm](./svd-ai-lab-sim-plugin-starccm.md)
- [Engineering Simulation and Verification Workflow · 工程仿真建模与验证流程](../methods/engineering-simulation-workflow.md)：该插件配合 sim-cli 运行本地 OpenFOAM 算例并检查几何、网格与物理量产物，支撑可回放的工程仿真验证流程。
- [Agent Tool-use Interface · 智能体工具调用接口](../methods/agent-tool-use-interface.md)：其作为 sim-cli 的外置驱动插件，为智能体注册并提供了标准化调用 OpenFOAM 求解与结果检查的工具接口。

## 参考来源

- [固定版本原文核对](../../sources/repos/rank500-20261212-416.md)

- [公众号文章原始资料归档](../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub 仓库资料归档](../../sources/repos/svd-ai-lab-sim-plugin-openfoam.md)
- [svd-ai-lab/sim-plugin-openfoam 官方仓库](<https://github.com/svd-ai-lab/sim-plugin-openfoam>)

## 推荐继续阅读

- [项目 README](<https://github.com/svd-ai-lab/sim-plugin-openfoam/blob/main/README.md>)
