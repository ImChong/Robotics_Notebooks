---
type: entity
project_id: soljourner-claude-engineering-skills
code: "https://github.com/Soljourner/claude-engineering-skills"
tags:
  - engineering-tools
  - caa-cfd
  - engineering
status: complete
updated: 2026-10-07
summary: "Claude Engineering Skills（Soljourner/claude-engineering-skills）是面向机械与航空航天的 100 多个 Skills，重点涵盖流体物性、材料与泵数据库、数值计算包、CAD/仿真对接、单位换算、结构分析和泵设计"
sources:
  - ../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md
  - ../../sources/repos/soljourner-claude-engineering-skills.md
original: ../../sources/repos/soljourner-claude-engineering-skills.md
---

# Claude Engineering Skills（Soljourner/claude-engineering-skills）

## 一句话定义

Claude Engineering Skills（Soljourner/claude-engineering-skills）是面向机械与航空航天的 100 多个 Skills，重点涵盖流体物性、材料与泵数据库、数值计算包、CAD/仿真对接、单位换算、结构分析和泵设计。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AI | Artificial Intelligence | 以代理调用工程工具的人工智能能力 |
| CAE | Computer-Aided Engineering | 计算机辅助工程工具与工作流 |
| API | Application Programming Interface | 软件之间调用功能的接口 |

## 为什么重要

对 CAE 自动化而言，代理能否稳定完成任务，取决于工程步骤是否清楚、工具边界是否明确、结果是否保留可审查证据。面向机械与航空航天的 100 多个 Skills，重点涵盖流体物性、材料与泵数据库、数值计算包、CAD/仿真对接、单位换算、结构分析和泵设计。

## 核心原理

**项目自身范围：** Collection of Claude skills for mechanical, aerospace, and general engineering tasks.

**工作流：** 将领域知识和流程封装成可路由的技能，再与 ANSYS、OpenFOAM、COMSOL、SolidWorks 等外部软件配合。

## 工程实践

1. 从目标问题识别所需的 Skill、MCP、CLI 或软件接口，不把指导文件当成求解器。
2. 依照仓库 README 检查安装前提、软件/许可证、输入文件和输出证据。
3. 小规模运行并逐项核对几何、网格、边界、求解状态和物理量，再决定是否扩大任务。

文章所述的项目特征：面向机械与航空航天的 100 多个 Skills，重点涵盖流体物性、材料与泵数据库、数值计算包、CAD/仿真对接、单位换算、结构分析和泵设计。

## 局限与风险

自身不含求解器；工程结论依赖输入数据、软件工具与使用者对单位和适用范围的核验。

源码状态核验：该 GitHub 仓库于 2026-10-07 可公开访问。仓库 API 报告许可证为 MIT。 

## 源码运行时序图

入口：`python skills/helpers/pump-selection-helper/selector.py`（交互模式；加 `--example` 运行内置三个示例）

说明：本仓库没有统一的程序入口，多数 Skill 由 Claude 读取 `SKILL.md` 后按需 import 辅助脚本。下图只覆盖仓库内唯一带 `main()` 命令行入口的 `pump-selection-helper/selector.py`，未覆盖其他脚本的调用链。

```mermaid
sequenceDiagram
    participant U as 用户终端
    participant M as selector.py main
    participant I as interactive_mode
    participant S as PumpSelector
    participant F as format_recommendations
    U->>M: python selector.py
    alt 带 --example 参数
        M->>U: 运行三个内置示例并打印（不进入交互）
    else 默认
        M->>I: interactive_mode()
        I->>U: input 输入流量 gpm、扬程 ft、粘度 cP、转速 rpm
        U-->>I: 数值字符串（空则取默认值）
        I->>U: input 腐蚀、磨蚀、剪切敏感、恒流 四个 y/n
        U-->>I: y 或 n
        I->>S: PumpSelector()
        I->>S: calculate_specific_speed(flow, head, rpm)
        S-->>I: 比转速 ns
        I->>S: select_pump(flow, head, 粘度, 转速, 各标志位)
        opt 粘度小于 1000 cP
            S->>S: evaluate_centrifugal(flow, head, 粘度, ns)
        end
        S->>S: evaluate_gear_pump(flow, head, 粘度)
        S->>S: evaluate_piston_pump(flow, head, 粘度)
        S->>S: evaluate_diaphragm_pump(flow, head, 腐蚀, 磨蚀)
        S->>S: evaluate_screw_pump(flow, head, 粘度, 剪切敏感)
        S->>S: 按 suitability_score 降序排序
        S-->>I: List of PumpRecommendation
        I->>F: format_recommendations(recs, flow, head, 粘度, ns)
        F-->>I: 格式化文本
        I->>U: print 选型结果
        opt 推荐列表非空
            I->>S: calculate_brake_horsepower(flow, head, 0.75)
            S-->>I: 轴功率 BHP
            I->>U: print 估算电机功率
        end
        Note over I,U: 输入非数字时捕获 ValueError 打印错误；Ctrl+C 打印已取消
    end
```

图依据：Soljourner/claude-engineering-skills@1c3340b，实际读过 `README.md`（前 150 行）、`skills/helpers/pump-selection-helper/selector.py`（完整）、`skills/helpers/fluid-property-calculator/SKILL.md` 与 `calc.py`（前段）。未运行代码。

## 关联页面

- [CAE / CFD 代理工具项目总览](../overview/cae-cfd-agent-skills-landscape.md)
- [Awesome AI CAE](./kimimgo-awesome-ai-cae.md)

- [智能体技能封装](../methods/agent-skill-packaging.md)：了解可复用任务指引和资源。
- [工程仿真建模与验证](../methods/engineering-simulation-workflow.md)：对照模型设置、求解与验证。

## 参考来源

- [公众号文章原始资料归档](../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub 仓库资料归档](../../sources/repos/soljourner-claude-engineering-skills.md)
- [Soljourner/claude-engineering-skills 官方仓库](<https://github.com/Soljourner/claude-engineering-skills>)
- 源码核对（2026-11-02）：Soljourner/claude-engineering-skills@1c3340b，读过 README.md（前 150 行）、skills/helpers/pump-selection-helper/selector.py、skills/helpers/fluid-property-calculator/SKILL.md 与 calc.py（前段）；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [项目 README](<https://github.com/Soljourner/claude-engineering-skills/blob/master/README.md>)