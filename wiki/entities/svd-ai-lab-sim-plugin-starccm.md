---
type: entity
project_id: svd-ai-lab-sim-plugin-starccm
code: "https://github.com/svd-ai-lab/sim-cli/tree/main/plugins/starccm"
code_scope: "plugins/starccm"
project_distinction: "sim-cli 主仓下独立打包的 Simcenter STAR-CCM+ 求解器驱动"
tags:
  - engineering-tools
  - svd-ai-lab
  - caa-cfd
  - mcp
status: complete
updated: 2026-12-09
summary: "sim-plugin-starccm 是 sim-cli 的 STAR-CCM+ 插件，以 `starccm+ -batch` 单次执行 Java StarMacro"
sources:
  - ../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md
  - ../../sources/repos/svd-ai-lab-sim-plugin-starccm.md
original:
  - ../../sources/repos/svd-ai-lab-sim-plugin-starccm.md
---

# sim-plugin-starccm（svd-ai-lab/sim-plugin-starccm）

## 一句话定义

sim-plugin-starccm 是 sim-cli 的 STAR-CCM+ 插件，以 `starccm+ -batch` 单次执行 Java StarMacro。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MCP | Model Context Protocol | 代理与工程软件工具的交互协议 |
| CAE | Computer-Aided Engineering | 计算机辅助工程软件与分析 |
| API | Application Programming Interface | 软件可供自动化调用的接口 |

## 为什么重要

对 CAE 自动化而言，代理能否稳定完成任务，取决于工程步骤是否清楚、工具边界是否明确、结果是否保留可审查证据。sim-cli 的 STAR-CCM+ 外置驱动，使用 Java StarMacro 通过 `starccm+ -batch` 执行；插件同时注册驱动和技能目录，并含兼容性矩阵。

## 核心原理

**项目自身范围：** STAR-CCM+ driver plugin for sim-cli, using Java macros in batch mode.

**工作流：** 代理/CLI 生成或调用宏脚本，驱动以批处理运行 STAR-CCM+，再把场景与结果检查信息汇回工作流。

```mermaid
flowchart LR
    Agent["代理 / CLI 生成或调用 Java StarMacro"] --> SimCLI["sim-cli 主工具"]
    Plugin["sim-plugin-starccm (外置驱动 + 技能目录 + 兼容性矩阵)"] -->|"注册驱动与技能"| SimCLI
    SimCLI -->|"执行 starccm+ -batch"| StarCCM["主机 STAR-CCM+ (需自备软件与许可证)"]
    StarCCM -->|"输出场景与结果检查信息"| Verify["逐项核对几何 / 网格 / 边界 / 物理量"]
    Verify --> Agent
```

现行插件作为独立 Python 包发布，与 sim-cli 共用一个仓库。

## 原文核对

原独立仓已无法读取。维护方在 sim-cli 主仓的 plugins/starccm 子目录提供了同名可独立安装包，README、包元数据和 StarccmDriver 一致指向 Java 宏的单次批处理入口。

## 源码运行时序图

图覆盖 `sim run --solver starccm path/to/macro.java`。求解器退出后，CLI 将宏输出、运行记录和工作区变化整理为可回查的结果。

```mermaid
sequenceDiagram
    participant C as sim run
    participant P as 驱动注册表
    participant R as execute_script
    participant D as StarccmDriver
    participant S as STAR-CCM+ 批处理
    C->>P: get_driver 加载 starccm
    P-->>C: 返回已注册的 StarccmDriver
    C->>R: 提交 Java 宏与驱动
    R->>D: 记录工作区后调用 run_file
    D->>S: 查找本机求解器并启动 -batch
    S-->>D: 返回 stdout、stderr 与退出码
    D-->>R: 返回运行结果与错误分析
    R-->>C: 回传结果与工作区文件变化
    C->>C: 解析宏输出并持久化运行日志
```

- [固定版本的插件 README](https://github.com/svd-ai-lab/sim-cli/blob/7f43742a6f59bece1dee046700c4b040db3e024b/plugins/starccm/README.md) · [执行器](https://github.com/svd-ai-lab/sim-cli/blob/7f43742a6f59bece1dee046700c4b040db3e024b/src/sim/runner.py) · [批处理驱动](https://github.com/svd-ai-lab/sim-cli/blob/7f43742a6f59bece1dee046700c4b040db3e024b/plugins/starccm/src/sim_plugin_starccm/driver.py)

## 工程实践

在已安装并授权 STAR-CCM+ 的主机上用 `sim check starccm` 检查求解器。兼容性文件明确列出 21.02/2602。

1. 从目标问题识别所需的 Skill、MCP、CLI 或软件接口，不把指导文件当成求解器。
2. 依照仓库 README 检查安装前提、软件/许可证、输入文件和输出证据。
3. 小规模运行并逐项核对几何、网格、边界、求解状态和物理量，再决定是否扩大任务。

## 局限与风险

STAR-CCM+ 没有可 pip 安装的 SDK；软件和授权必须用户提供，端到端测试也要求主机真实安装。

当前 `StarccmDriver` 只支持单次批处理。主机检测到安装并不能确认许可证可用，宏执行可能因授权失败而退出。

## 关联页面

- [sim-cli 主工具](./svd-ai-lab-sim-cli.md) · 负责驱动发现、运行记录及子进程结果整理。
- [CAE / CFD 代理工具项目总览](../overview/cae-cfd-agent-skills-landscape.md)
- [AutoStar](./ouscar-ou-autostar.md)
- [Engineering Simulation and Verification Workflow · 工程仿真建模与验证流程](../methods/engineering-simulation-workflow.md)：该插件通过 Java StarMacro 批处理执行 STAR-CCM+ 算例并回传场景检查结果，服务于工程仿真建模与逐项验证流程。
- [Agent Tool-use Interface · 智能体工具调用接口](../methods/agent-tool-use-interface.md)：它将 `starccm+ -batch` 执行能力与兼容性矩阵封装为 sim-cli 驱动与技能目录，供智能体按标准接口调用。

## 参考来源

- [公众号文章原始资料归档](../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub 仓库资料归档](../../sources/repos/svd-ai-lab-sim-plugin-starccm.md)
- [官方插件子目录](https://github.com/svd-ai-lab/sim-cli/tree/7f43742a6f59bece1dee046700c4b040db3e024b/plugins/starccm)

## 推荐继续阅读

- [项目 README](https://github.com/svd-ai-lab/sim-cli/blob/7f43742a6f59bece1dee046700c4b040db3e024b/plugins/starccm/README.md)
