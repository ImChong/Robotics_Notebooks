---
type: entity
project_id: xiuyiw-cfd-scipaper-agent
code: "https://github.com/Xiuyiw/CFD-SCIPaper-Agent"
tags:
  - engineering-tools
  - caa-cfd
  - engineering
status: complete
updated: 2026-12-09
summary: "CFD SciPaper Agent（Xiuyiw/CFD-SCIPaper-Agent）是面向 CFD 研究者的作者在环工具，把成熟计算证据整理为可辩护研究方向、可复现图表和可追溯论文文字"
original:
  - ../../sources/repos/xiuyiw-cfd-scipaper-agent.md
sources:
  - ../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md
  - ../../sources/repos/xiuyiw-cfd-scipaper-agent.md
---

# CFD SciPaper Agent（Xiuyiw/CFD-SCIPaper-Agent）

## 一句话定义

CFD SciPaper Agent（Xiuyiw/CFD-SCIPaper-Agent）是面向 CFD 研究者的作者在环工具，把成熟计算证据整理为可辩护研究方向、可复现图表和可追溯论文文字。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CFD | Computational Fluid Dynamics | 计算流体力学证据或流程 |
| CAD | Computer-Aided Design | 参数化工程几何设计 |
| AI | Artificial Intelligence | 辅助设计或研究的人工智能能力 |

## 为什么重要

对 CAE 自动化而言，代理能否稳定完成任务，取决于工程步骤是否清楚、工具边界是否明确、结果是否保留可审查证据。面向 CFD 研究者的作者在环工具，把成熟计算证据整理为可辩护研究方向、可复现图表和可追溯论文文字。

## 核心原理

**项目自身范围：** Author-in-the-loop toolkit for CFD research synthesis and reproducible writing.

**工作流：** 从已完成的 CFD 证据出发，由工具辅助提出研究方向、组织图表并生成带来源的文本，作者负责选择和审阅。

```mermaid
flowchart LR
    Cases["既有计算资料"] --> Inspect["索引来源和变化"]
    Inspect --> Qualify["检查案例可比性、单位与证据"]
    Qualify --> Approval["作者确认选题及关注量"]
    Approval --> Analyze["只分析声明的离散案例"]
    Analyze --> Figure["交付源数据、图件和 caption"]
    Figure --> Text["数值回链验证的文本候选"]
```

## 工程实践

1. 从目标问题识别所需的 Skill、MCP、CLI 或软件接口，不把指导文件当成求解器。
2. 依照仓库 README 检查安装前提、软件/许可证、输入文件和输出证据。
3. 小规模运行并逐项核对几何、网格、边界、求解状态和物理量，再决定是否扩大任务。

文章所述的项目特征：面向 CFD 研究者的作者在环工具，把成熟计算证据整理为可辩护研究方向、可复现图表和可追溯论文文字。

## 局限与风险

索引资料不等于确认收敛或验证物理主张。官方合成层流管流例程有解析数值对照，没有外部验证数据，因此应停留在通过检查的数值观察，不上升为物理验证。作者须核对外推和结论范围。

源码状态核验：该 GitHub 仓库于 2026-10-07 可公开访问。仓库 API 报告许可证为 Apache-2.0。 

## 源码运行时序图

入口：`cfdpaper`（`pyproject.toml` 中 `cfdpaper = "cfdpaper.cli:app"`，Typer CLI；另有可选 `cfdpaper-mcp`），下图为 README 与 `cli.py` 中结构化记录主线 `init → inspect → qualify → plan → 批准关注量 → analyze → figure → write`。

```mermaid
sequenceDiagram
    participant U as 作者 / 宿主 AI
    participant CLI as cli.py (Typer app)
    participant ST as state.initialize_project / storage.ProjectStore
    participant IX as indexing.ProjectIndexer
    participant PL as planning.run_plan
    participant QS as qualification/service.py
    participant FG as publication/render_figure.py
    participant RP as publication/results_paragraph.py
    U->>CLI: cfdpaper init ROOT --project-id
    CLI->>ST: initialize_project（建 .cfdpaper/project.db 与 index_manifest.json）
    U->>CLI: cfdpaper inspect ROOT
    CLI->>IX: ProjectIndexer(store).inspect()
    IX->>ST: index_source / mark_stale_except，随后 set_stage("inspected")
    U->>CLI: cfdpaper qualify ROOT --records --observations --question
    CLI->>QS: run_qualify
    QS->>PL: run_plan 取选题指纹作为来源绑定
    QS->>QS: 核验案例并生成关注量候选
    U->>CLI: cfdpaper plan ROOT --candidates ... --approve-topic --author
    CLI->>PL: run_plan（排序候选并保存作者选择）
    PL->>ST: 保存选题结果
    U->>CLI: cfdpaper qualify ROOT --approve-qoi-contract ID --author
    CLI->>QS: approve_qoi_contract（lock_qoi_contract，写 locked-qoi-contract.json）
    U->>CLI: cfdpaper analyze ROOT
    CLI->>QS: run_analyze（analyze_qoi，assess_v03_claim_ceiling）
    QS-->>CLI: qoi-results.json / claim-ceiling.json / candidate-figure-contract.json
    U->>CLI: cfdpaper figure ROOT --approve-contract fig-1 --author
    CLI->>QS: approve_and_render_figure
    QS->>FG: build_figure_delivery（source data、绘图脚本、图件）
    U->>CLI: cfdpaper write ROOT --artifact results-paragraph
    CLI->>QS: run_write
    QS->>RP: render_results_paragraph（数字回链分析记录）
    U->>CLI: cfdpaper write ROOT --approve-final --author
    CLI->>QS: approve_final_artifact（校验指纹，stage=artifact-approved）
```

图依据：[固定源码](https://github.com/Xiuyiw/CFD-SCIPaper-Agent/tree/fc95edefb36972a312b22cb6e90e2441eb042e9d) 的 `README.md`、`examples/steady_laminar_pipe/README.md`、`cli.py` 和 `qualification/service.py`。`research` / `report` / `author` / `portable` / `mcp` 等扩展子命令及 `write --artifact results-section|manuscript` 路线未画。

## 关联页面

- [CAE / CFD 代理工具项目总览](../overview/cae-cfd-agent-skills-landscape.md)
- [SCI Mech Fluid Polishing](./flyingakai-sci-mech-fluid-polishing.md)

- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：对照工具契约、执行与反馈。
- [工程仿真建模与验证](../methods/engineering-simulation-workflow.md)：了解模型设置、求解与验证。

## 参考来源

- [公众号文章原始资料归档](../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub 仓库资料归档](../../sources/repos/xiuyiw-cfd-scipaper-agent.md)
- [Xiuyiw/CFD-SCIPaper-Agent 官方仓库](<https://github.com/Xiuyiw/CFD-SCIPaper-Agent>)
- [官方合成管流案例](https://github.com/Xiuyiw/CFD-SCIPaper-Agent/tree/fc95edefb36972a312b22cb6e90e2441eb042e9d/examples/steady_laminar_pipe)，未运行代码。

## 推荐继续阅读

- [项目 README](<https://github.com/Xiuyiw/CFD-SCIPaper-Agent/blob/main/README.md>)
