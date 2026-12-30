# wangyuchi369/CADFlow_Bench

- **类型：** repo
- **仓库：** <https://github.com/wangyuchi369/CADFlow_Bench>
- **项目页：** <https://cadflowbench.github.io/>（[站点归档](../sites/cadflowbench.md)）
- **论文：** <https://arxiv.org/abs/2612.41332>（[论文归档](../papers/cadflow_arxiv_2612_41332.md)）
- **数据集：** <https://huggingface.co/datasets/YuchiWang/CADFlow_Bench>
- **开源状态：** **已开源**（评测代码 MIT；原始基准数据与论文图 CC BY 4.0）
- **核验提交：** `968b13a`（default branch: `main`，核验日期 2026-12-31；GitHub 15 stars）
- **对应 Wiki：** [CADFlow 论文实体](../../wiki/entities/paper-cadflow.md)

## 核心入口与模块

| 路径 | 职责 |
|------|------|
| `cadflow/cli.py` | CLI 入口 `cadflow`，提供 `verify`、`list`、`prepare`、`init-review`、`accept`、`record`、`score`、`aggregate`、`export-harbor` 子命令 |
| `examples/evaluate.py` | 基于 Harbor 0.23.0 + Codex (`0.147.0`) 与 Docker (`cadflow-tools:1.0`) 的端到端生成 + 独立裁判评估示例 |
| `cadflow/evaluate.py` | 审评包初始化 (`init_review`)、固定程序化验收 (`accept`)、证据记账 (`record`)、单题打分 (`score`) 与汇总 (`aggregate`) |
| `cadflow/mcp.py` | 面向 FreeCAD 的 stdio MCP 适配器，暴露单一 `execute_code` 工具（可选回传 PNG 视图，限制 ≤ 20 MiB） |
| `cadflow/scoring/programmatic.py` | 候选目录 SHA-256 清单、`.FCStd` ZIP/`Document.xml` 预检、FreeCAD 原生几何探测 (`native_checks.py` + `geometry_checks.py`) 与 KiCad CLI (`sch export netlist` / `pcb export svg`) 探针 |
| `cadflow/scoring/protocol.py` / `observed.py` | 汇总 `Fun.` / `Eng.` / `Vis.` 得分并执行 `S = (F'/100) × (E'+V')/2` 耦合计算 |

## 说明

- 仓库不含模型权重（评测对象为外部 API / 自建 Agent）。
- 完整运行需要 `harbor`、`docker` 与 Hugging Face 数据集 `YuchiWang/CADFlow_Bench`；`cadflow verify` 检查 130 题与 5,173 条准则。
