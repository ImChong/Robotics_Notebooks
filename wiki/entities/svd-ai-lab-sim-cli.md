---
type: entity
project_id: svd-ai-lab-sim-cli
code: "https://github.com/svd-ai-lab/sim-cli"
tags:
  - engineering-tools
  - svd-ai-lab
  - caa-cfd
  - mcp
status: complete
updated: 2026-12-09
summary: "sim-cli（svd-ai-lab/sim-cli）是不直接启动求解器，而是将既有 `.mph`、`.inp`、`.cas.h5`、`.aedt`、`.mechdb`、`.tzr` 文件解析为结构化文本，提取材料、边界、网格和求解设置，并支持 lint、版本检测及会话功能"
original:
  - ../../sources/repos/svd-ai-lab-sim-cli.md
sources:
  - ../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md
  - ../../sources/repos/svd-ai-lab-sim-cli.md
---

# sim-cli（svd-ai-lab/sim-cli）

## 一句话定义

sim-cli（svd-ai-lab/sim-cli）是不直接启动求解器，而是将既有 `.mph`、`.inp`、`.cas.h5`、`.aedt`、`.mechdb`、`.tzr` 文件解析为结构化文本，提取材料、边界、网格和求解设置，并支持 lint、版本检测及会话功能。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MCP | Model Context Protocol | 代理与工程软件工具的交互协议 |
| CAE | Computer-Aided Engineering | 计算机辅助工程软件与分析 |
| API | Application Programming Interface | 软件可供自动化调用的接口 |

## 为什么重要

对 CAE 自动化而言，代理能否稳定完成任务，取决于工程步骤是否清楚、工具边界是否明确、结果是否保留可审查证据。不直接启动求解器，而是将既有 `.mph`、`.inp`、`.cas.h5`、`.aedt`、`.mechdb`、`.tzr` 文件解析为结构化文本，提取材料、边界、网格和求解设置，并支持 lint、版本检测及会话功能。

## 核心原理

**项目自身范围：** CLI for extracting structured information from CAE project files.

**工作流：** 读取现有工程文件并输出可供代理检查的结构化信息；也可运行 lint 或识别本机软件版本。

## 工程实践

1. 从目标问题识别所需的 Skill、MCP、CLI 或软件接口，不把指导文件当成求解器。
2. 依照仓库 README 检查安装前提、软件/许可证、输入文件和输出证据。
3. 小规模运行并逐项核对几何、网格、边界、求解状态和物理量，再决定是否扩大任务。

文章所述的项目特征：不直接启动求解器，而是将既有 `.mph`、`.inp`、`.cas.h5`、`.aedt`、`.mechdb`、`.tzr` 文件解析为结构化文本，提取材料、边界、网格和求解设置，并支持 lint、版本检测及会话功能。

## 局限与风险

离线提取只描述文件已经记录的元数据，不验证模型假设、边界设置或收敛。有部分失败时响应可能仍为退出码 0，应同时检查状态和诊断。可选的在线会话需要对应插件与授权环境，和离线 scan 分开评估。

源码状态核验：该 GitHub 仓库于 2026-10-07 可公开访问。仓库 API 报告许可证为 Apache-2.0。 

## 源码运行时序图

入口：`uv run sim --json scan ./historical-cases`（控制台脚本 `sim = sim.cli:main`，见 `pyproject.toml`；`python -m sim` 等价）。

说明：下图只覆盖 README 首推的只读解析路径 `scan`。解析由依赖包 `simparse`（当前 pyproject.toml 要求 `simparse>=0.5.0,<0.6`）完成。图仅核验外部 API 调用，不涵盖其原生格式解析；scan 不启动求解器。

```mermaid
sequenceDiagram
    participant A as 用户或代理
    participant C as cli.py main 命令组
    participant S as cli.py scan
    participant AS as assets.py scan_assets
    participant D as assets.py _iter_directory
    participant P as simparse.inspect 外部依赖
    participant R as 标准输出
    A->>C: sim --json scan PATHS
    C->>C: 写入 ctx.obj 的 json、host、port 等
    C->>S: 分派到 scan 子命令
    S->>AS: scan_assets(paths, recursive, include_paths, full, limit, format)
    AS->>AS: _load_simparse() 导入 simparse 并读取版本
    alt 导入失败
        AS-->>S: SIMPARSE_UNAVAILABLE 错误信封，退出码 3
    else 导入成功
        loop 每个输入路径
            alt 路径是文件
                AS->>P: inspect(file, format, include_paths, summary=not full)
                P-->>AS: 资产结果或异常
            else 路径是目录
                AS->>D: _iter_directory(root, recursive)
                D-->>AS: 文件列表与遍历错误
                loop 每个文件
                    AS->>P: inspect(file, auto, include_paths, summary=not full)
                    P-->>AS: 资产结果或异常
                end
            end
        end
        Note over AS: 捕捉单条解析异常并记录诊断；目录遍历遇不支持文件可跳过
        AS->>AS: 排序并汇总；按 limit 限制返回行；有失败时标 partial
        AS-->>S: payload 与退出码 0
    end
    alt --json
        S->>R: json.dumps(payload)
    else 文本
        S->>R: render_scan(payload)
    end
```

图依据：[固定源码](https://github.com/svd-ai-lab/sim-cli/tree/7f43742a6f59bece1dee046700c4b040db3e024b) 的 `pyproject.toml`、`src/sim/cli.py` 与 `src/sim/assets.py`；外部依赖参照 [simparse API](https://pypi.org/project/simparse/)。解析器是单独发布的原生依赖，许可随 wheel，不继承 CLI 的 Apache-2.0。只做静态核查。

## 关联页面

- [CAE / CFD 代理工具项目总览](../overview/cae-cfd-agent-skills-landscape.md)
- [CAD CAE Copilot](./armpro24-blip-cad-cae-copilot.md)
- [Engineering Simulation and Verification Workflow · 工程仿真建模与验证流程](../methods/engineering-simulation-workflow.md)：sim-cli 将既有 CAE 工程文件解析为包含材料、边界、网格与求解设置的结构化文本，服务于工程仿真建模流程中的前置审查与核对。
- [Agent Tool-use Interface · 智能体工具调用接口](../methods/agent-tool-use-interface.md)：其以 CLI 与 lint 工具接口形式向智能体暴露只读工程解析能力，明确区分结构检查与求解器执行边界。

## 参考来源

- [公众号文章原始资料归档](../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub 仓库资料归档](../../sources/repos/svd-ai-lab-sim-cli.md)
- [svd-ai-lab/sim-cli 官方仓库](<https://github.com/svd-ai-lab/sim-cli>)
- [官方 JSON 契约](https://github.com/svd-ai-lab/sim-cli/blob/7f43742a6f59bece1dee046700c4b040db3e024b/docs/agent-readability.md)

## 推荐继续阅读

- [项目 README](<https://github.com/svd-ai-lab/sim-cli/blob/main/README.md>)
