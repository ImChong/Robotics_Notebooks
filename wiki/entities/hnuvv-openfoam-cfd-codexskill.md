---
type: entity
project_id: hnuvv-openfoam-cfd-codexskill
code: "https://github.com/HNUVV/openfoam-CFD-codexskill"
tags:
  - engineering-tools
  - caa-cfd
  - cfd
status: complete
updated: 2026-12-12
summary: "OpenFOAM CFD Codex Skill（HNUVV/openfoam-CFD-codexskill）是文章将它作为中文 Codex Skill 入门模板"
original:
  - ../../sources/repos/next500-inbound-health-20261212-148.md
sources:
  - ../../sources/repos/next500-inbound-health-20261212-148.md
  - ../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md
  - ../../sources/repos/hnuvv-openfoam-cfd-codexskill.md
---

# OpenFOAM CFD Codex Skill（HNUVV/openfoam-CFD-codexskill）

## 一句话定义

OpenFOAM CFD Codex Skill（HNUVV/openfoam-CFD-codexskill）是文章将它作为中文 Codex Skill 入门模板。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CFD | Computational Fluid Dynamics | 计算流体力学计算流程 |
| MCP | Model Context Protocol | 让代理发现并调用外部工具的协议 |
| y+ | Dimensionless Wall Distance | 壁面网格分辨率相关的无量纲距离 |

## 为什么重要

对 CAE 自动化而言，代理能否稳定完成任务，取决于工程步骤是否清楚、工具边界是否明确、结果是否保留可审查证据。文章将它作为中文 Codex Skill 入门模板；仓库简介表明它提供 CFD 辅助技能说明，适合观察一个小型、单主题 Skill 的结构。

## 核心原理

**项目自身范围：** A Codex skill for computational fluid dynamics.

**工作流：** 将 CFD 任务约束和 OpenFOAM 相关步骤写入代理可读取的技能文件，再由用户在已有求解器环境中执行。

## 工程实践

1. 从目标问题识别所需的 Skill、MCP、CLI 或软件接口，不把指导文件当成求解器。
2. 依照仓库 README 检查安装前提、软件/许可证、输入文件和输出证据。
3. 小规模运行并逐项核对几何、网格、边界、求解状态和物理量，再决定是否扩大任务。

文章所述的项目特征：文章将它作为中文 Codex Skill 入门模板；仓库简介表明它提供 CFD 辅助技能说明，适合观察一个小型、单主题 Skill 的结构。

## 局限与风险

文章没有给出更细的验证数据；作为入门模板阅读时应自行检查边界、许可证、测试案例和版本覆盖。

源码状态核验：该 GitHub 仓库于 2026-10-07 可公开访问。仓库 API 未报告 SPDX 许可证，应检查仓库内 LICENSE 与依赖许可。 

## 源码运行时序图

本仓库本质是 Codex Skill（`SKILL.md` + `agents/openai.yaml` 提示词），自带两个辅助脚本；没有求解器，OpenFOAM 命令由用户本机环境执行。下图画的是仓库里真实存在的脚本调用链。

入口：`python scripts/setup_case.py <caseName> --solver simpleFoam`，之后 `python scripts/run_batch.py --base <baseCase> --params sweep.csv --solver simpleFoam`

```mermaid
sequenceDiagram
    participant U as 用户 / Codex 代理（读取 SKILL.md）
    participant SC as scripts/setup_case.py create_case()
    participant TPL as assets/templates/*
    participant RB as scripts/run_batch.py main()
    participant OF as OpenFOAM 求解器（simpleFoam 等，本机安装）
    U->>SC: python setup_case.py caseName --solver simpleFoam
    SC->>SC: 建 0/、constant/、system/ 三个目录
    SC->>TPL: 复制 controlDict、fvSchemes、fvSolution、fvOptions → system/
    SC->>TPL: 复制 transportProperties、turbulenceProperties → constant/；U、p → 0/
    SC->>SC: 把 controlDict 中的 REPLACE_SOLVER 替换为 --solver
    SC-->>U: 打印后续步骤（自行写 blockMeshDict，再 blockMesh && checkMesh && solver）
    U->>OF: blockMesh、checkMesh（SKILL.md 的手动步骤，脚本不调用）
    U->>RB: python run_batch.py --base baseCase --params sweep.csv
    RB->>RB: read_params 读 CSV（csv.DictReader）
    loop CSV 每一行
        RB->>RB: shutil.copytree(base → case_name)
        RB->>RB: 遍历文件，把 REPLACE_<列名大写> 替换为该行取值
        alt 无 --dry-run
            RB->>OF: subprocess.run([solver])（或 mpirun -np N solver -parallel），timeout 3600s
            OF-->>RB: returncode
            RB->>RB: 失败则写 error.log
        end
    end
    RB-->>U: 打印 Summary: N OK, M FAILED
```

图依据：HNUVV/openfoam-CFD-codexskill@0c65b4b，读过 README.md、SKILL.md、agents/openai.yaml、scripts/setup_case.py、scripts/run_batch.py，并 grep 了 assets/templates 中的 `REPLACE_*` 占位符。`scripts/of_postprocess_matlab.m` 未细读，图中未画。

### 原文核对：证据与适用边界

官方技能将结构网格和复杂表面网格归入不同入口；网格检查与随后求解是两个步骤。

项目的流程技能不代替网格独立性或物理准确度验证。

## 关联页面

- [CAE / CFD 代理工具项目总览](../overview/cae-cfd-agent-skills-landscape.md)
- [OpenFOAM Agent Skills](./twj011-openfoam-agent-skills.md)

- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)：了解技能被调用时的任务流程与反馈。
- [智能体技能封装](../methods/agent-skill-packaging.md)：了解任务指引、可复用资源与边界。

## 参考来源

- [固定版原文核对](../../sources/repos/next500-inbound-health-20261212-148.md)

- [公众号文章原始资料归档](../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub 仓库资料归档](../../sources/repos/hnuvv-openfoam-cfd-codexskill.md)
- [HNUVV/openfoam-CFD-codexskill 官方仓库](<https://github.com/HNUVV/openfoam-CFD-codexskill>)
- 源码核对（2026-11-02）：HNUVV/openfoam-CFD-codexskill@0c65b4b，读过 README.md、SKILL.md、agents/openai.yaml、scripts/setup_case.py、scripts/run_batch.py、assets/templates（仅 REPLACE_ 占位符）；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [项目 README](<https://github.com/HNUVV/openfoam-CFD-codexskill/blob/main/README.md>)
