---
type: entity
status: complete
project_id: repo-russtedrake-underactuated
updated: 2026-12-11
tags:
- repo
- github
summary: RussTedrake/underactuated 的独立仓库级详情；收录 MIT 6.832《欠驱动机器人》课程教材、Drake 配套 Python 工具库 `underactuated`、章节 Notebook 回归测试及 Dash/Streamlit 交互示例。
code: https://github.com/RussTedrake/underactuated
repository_owner: RussTedrake
original:
- ../../sources/repos/repo-russtedrake-underactuated.md
sources:
- ../../sources/repos/repo-russtedrake-underactuated.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# underactuated 仓库详情 | RussTedrake/underactuated

## 一句话定义

`RussTedrake/underactuated` 是 MIT 6.832《Underactuated Robotics》课程教材与配套软件仓库，基于 Drake 与 Python 提供欠驱动动力学、最优控制与轨迹优化的可执行 Notebook、辅助库 `underactuated` 及交互式图表示例。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MIT | Massachusetts Institute of Technology | 课程 6.832《Underactuated Robotics》的开设高校标识 |
| CI | Continuous Integration | 仓库中通过 GitHub Actions 自动执行 Notebook 与单元测试的流水线 |
| ROS | Robot Operating System | `underactuated/package.xml` 中采用 Catkin 格式声明包元数据所遵循的生态规范 |
| PEP | Python Enhancement Proposal | `pyproject.toml` 管理 Poetry 依赖与构建元数据遵循的 Python 打包规范 |

## 为什么重要

在机器人控制与动力学学习中，`RussTedrake/underactuated` 将数学讲义、可执行 Notebook 案例与工业级多体仿真优化框架 Drake 绑定在同一个版本化仓库中。按仓库实体归档可明确区分教材正文（`book/`）、通用辅助库（`underactuated/`）与各章节自动化测试入口，便于工程复现时锁定准确的 Python 与 Drake 依赖区间。

## 核心机制与资料入口

根据提交 `e0b1d087` 的 `pyproject.toml`、`underactuated/__init__.py` 与 `book/` 目录结构，该仓库由教材网页/Notebook 内容与可安装包两部分组成：

1. **`underactuated` Python 辅助库**：`pyproject.toml` 以 `poetry-core` 构建包（版本 `2026.9.8`），核心依赖包括 `python>=3.12,<4.0`、`drake>=1.58.0`、`numpy`、`matplotlib`、`scipy`、`pandas`、`ipywidgets` 等。`underactuated/__init__.py` 导出 `running_as_notebook`、`ManipulatorDynamics`、`plot_2d_phase_portrait`、`SliderSystem` 以及 `ConfigureParser`、`DrakeVersionGreaterThan`、`FindResource`、`GetDrakeVersion` 等工具函数。
2. **教材章节与 Notebook 测试体系**：各主题位于 `book/<chapter>/`（如 `acrobot/`、`contact/`、`dp/`），并配套 `test_notebooks_*.py` 测试文件（调用测试套件批量执行 `.ipynb` 单元并校验运行状态）；`.github/workflows/main.yml` 在 Ubuntu 24.04 上通过 `poetry install --all-extras --with dev` 后运行分批 `pytest` 任务。
3. **交互式图形与前端脚本**：`book/figures/` 包含 `autapse_dash.py`（基于 Dash 与 `dash_core_components`/`dcc.Slider` 实时绘制 Autapse 相图回调函数 `update_figure`）与 `autapse_streamlit.py` 等本地交互演示脚本。

### 项目流程

```mermaid
flowchart LR
    A["教材正文与 Notebook (book/)"] --> B["辅助库 underactuated (ManipulatorDynamics / FindResource)"]
    B --> C["底层仿真与优化引擎 (drake >= 1.58.0)"]
    A --> D["章节测试套件 (test_notebooks_*.py)"]
    D --> E["GitHub Actions CI (poetry + pytest)"]
    A --> F["交互图形脚本 (autapse_dash.py / streamlit)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    actor Dev as "开发者 / CI (GitHub Actions)"
    participant Poetry as "Poetry 环境 (pyproject.toml)"
    participant Pytest as "章节测试 (book/*/test_notebooks_*.py)"
    participant Pkg as "underactuated 模块 (__init__.py)"
    participant Drake as "Drake 求解与仿真后端"
    participant Dash as "Dash 交互示例 (autapse_dash.py)"

    Dev->>Poetry: "poetry install --all-extras --with dev"
    Poetry-->>Dev: "安装 python>=3.12 与 drake>=1.58.0 等依赖"
    Dev->>Pytest: "执行章节 Notebook pytest 套件"
    Pytest->>Pkg: "导入 ManipulatorDynamics / FindResource / plot_2d_phase_portrait"
    Pkg->>Drake: "构建多体模型、计算动力学并求数值解"
    Drake-->>Pytest: "返回仿真轨迹与求解状态校验结果"
    Dev->>Dash: "可选运行 python book/figures/autapse_dash.py"
    Dash->>Dash: "app.run_server(debug=True) 触发 update_figure(w, u) 回调"
```

图依据：`pyproject.toml`、`underactuated/__init__.py`、`.github/workflows/main.yml`、`book/acrobot/test_notebooks_acrobot.py`、`book/figures/autapse_dash.py`。

## 工程实践

- **环境版本约束**：`pyproject.toml` 在该提交下明确要求 `python >=3.12,<4.0` 与 `drake >=1.58.0`，并在 CI（`.github/workflows/main.yml`）中运行于 `ubuntu-24.04`；若旧版系统或老版本 Drake 运行本仓后续更新提交可能出现 API 不兼容。
- **许可条款**：仓库根目录 `LICENSE.TXT` 为 BSD 3-Clause 许可（允许在保留版权声明与免责条款条件下使用与再分发），`underactuated/package.xml` 亦声明为 `BSD`。
- **交互图依赖分组**：Dash 与 Streamlit 演示脚本（`book/figures/autapse_dash.py`）依赖开发/可选组件，使用本地交互图形需按 `pyproject.toml` 安装相应依赖组或扩展依赖。

## 局限

本文档是对提交 `e0b1d087`（完整哈希 `e0b1d087b81634216252814bfe8078a98c1231b8`）的静态核对记录，而非运行或基准测试报告；本次核对未在本地实际安装 `drake`、执行 `pytest` Notebook 回归或启动 Dash 服务，亦不构成法律层面的许可审计结论。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/RussTedrake/underactuated)
- [核对的 README](https://github.com/RussTedrake/underactuated/blob/e0b1d087b81634216252814bfe8078a98c1231b8/README.md)
- [pyproject.toml](https://github.com/RussTedrake/underactuated/blob/e0b1d087b81634216252814bfe8078a98c1231b8/pyproject.toml)
- [underactuated/__init__.py](https://github.com/RussTedrake/underactuated/blob/e0b1d087b81634216252814bfe8078a98c1231b8/underactuated/__init__.py)
- [.github/workflows/main.yml](https://github.com/RussTedrake/underactuated/blob/e0b1d087b81634216252814bfe8078a98c1231b8/.github/workflows/main.yml)
- [档案与版本信息](../../sources/repos/repo-russtedrake-underactuated.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
