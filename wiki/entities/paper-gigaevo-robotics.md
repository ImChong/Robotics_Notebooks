---
type: entity
project_id: gigaevo-robotics
tags: [paper, robot-use-agent, mobile-manipulation, sim2real, evolutionary-search]
status: complete
updated: 2026-12-10
arxiv: "2612.02290"
project: "https://gigaevo-robotics.com/"
code: "https://github.com/CognitiveAISystems/GigaEvo-Robotics"
summary: "用相同的场景比较父子控制程序，把保留下来的行为、失败洞见和技能整理到持久库，供下一轮或新任务使用。"
original: ../../sources/papers/gigaevo_robotics_arxiv_2612_02290.md
sources:
  - ../../sources/papers/gigaevo_robotics_arxiv_2612_02290.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/sim2real-transfer-workflow.md
---

# GigaEvo-Robotics：从失败回合到可复用的长程机器人技能 | GigaEvo-Robotics: From Failed Rollouts to Reusable Skills for Long-Horizon Tasks in Simulation and on Real Robots

## 一句话定义

GigaEvo-Robotics 让编码智能体在开发环境中修改可执行的闭环控制器，再根据成对回合比较、行为多样性和可复用证据决定保留哪些版本。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| QD | Quality-Diversity | 同时搜索高质量与不同行为的候选 |
| MAP-Elites | Multi-dimensional Archive of Phenotypic Elites | 按行为特征入格，保留每格的优良策略 |
| RGB-D | Red, Green, Blue and Depth | 带深度的彩色观测 |
| SR | Success Rate | 给定任务协议下的成功率，区别于部分进展 |

## 为什么重要

长程任务中的某个动作改对了，并不意味着整体更可靠。同场景比较能暴露一项修复对已有成功轨迹的回归。对 [智能体操作策略](../methods/agentic-manipulation-policies.md)，它提供的是离线开发时的控制程序搜索，不要求每次部署都调用编码智能体来改代码；对 [仿真到真机工作流](../methods/sim2real-transfer-workflow.md)，则强调记录物理适配和评测是否使用过开发场景。

## 核心机制与流程

运行程序读取 RGB 或 RGB-D 与本体观测，调用底座、手臂和夹爪接口；允许的感知或运动规划服务按具体实验配置接入。仿真真值接触和目标谓词可以帮助开发侧诊断与打分，不能作为冻结程序运行的额外观测。候选程序在与父代匹配的开发回合比较，区分改善和回归，再竞争按子目标、抓取、移动等特征组织的档案单元。可挽救的办法可单独归纳为源任务、版本和证据可追溯的技能、文本洞见或完整规划器；新任务还需判断接口与安装环境是否兼容。

```mermaid
flowchart LR
    A["任务接口、已有规划器和库中经验"] --> B["编码智能体生成种子或变异"]
    B --> C["匹配布局的父子开发回合"]
    C --> D["比较改善、回归和子目标"]
    D --> E["主档案与新颖性缓冲"]
    E -->|选择父代| B
    E --> F["发布可复用技能、洞见及程序"]
    F --> A
    E --> G["验证后冻结并单独评测"]
```

## 工程实践

建议先用不依赖感知模型服务的 PointMassReach 测试 profile。dry-run 应看到明确的全部检查通过标志，不能把退出码零当通过。使用成熟任务时把首次开发集、候选选择集、最终留出集和真实硬件适配分开保存；评审候选可按运行目录追溯 evaluations、mutations、storage 和 memory_bank，而非只拿最高分模型。

### 源码运行时序图

**不适用**：官方入口 https://github.com/CognitiveAISystems/GigaEvo-Robotics 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 公开代码运行时序

依据固定提交的启动器与配对判定实现。下图区分预检和实际提交，不代表本条目发起过作业。

```mermaid
sequenceDiagram
    participant U as launch_evolution.sh
    participant P as profiles 与 launcher.cli
    participant S as launcher.start
    participant E as 演化协调器
    participant W as 回合工作池
    U->>P: 读取任务 profile 并检查依赖与预算
    alt dry-run
        P-->>U: 输出检查和计划，不提交回合
    else 通过检查且允许启动
        P->>S: 固定运行源码并准备工作池
        S->>E: 启协调器并等待运行事件
        E->>W: 下发匹配回合的候选和对照
        W-->>E: 返回布局、种子与执行指标
        E->>E: 成对判定并写入档案、评测与变异记录
    end
```

## 实验与评测

- **BEHAVIOR-1K：** 摘要给 14 个表列任务的开发面板平均 Q-score **0.689**，Q 是满足的目标条件比例，不是独立留出成功率。§4.1 叙文与表 1 行数存在不一致；以表列 14 行和摘要为该均值口径。正文称 20 项已尝试任务中，4 项有实际被档案保留的规划器在 10 个开发布局全成；表里“观察到”和“准入”分列，打开收音机的 10/10 观察成绩不能当作 10/10 准入成绩。
- **桌面记忆任务：** MIKASA-Robo-VLA 首次冻结评测 **4,426/4,500（98.36%）**；RoboMME Original 总体 **99.63%**。更严的 RoboMME-Plus demo-only 为 **14.00%**（800 测试槽），三组不能互当同口径成绩。
- **真实硬件：** Cobot Magic 果汁搬运 **9/10**，清理完整任务 **4/10**（单件为 13/20）；RoboChemist 的实机最好一条策略为适配后 **7/10**。SO-101 有成功片段，**96/96** 是留出仿真，未给真机汇总成功率。

## 对比与选型

论文把同配置父代与子代回放作为选择证据，避免把任务初始配置不同带来的差异当成策略改进。RoboMME Original 和 Plus 的记忆输入与难度不同，不能把两组分数直接当作单变量消融。

## 结论

最有用的工程产物是带回放证据的控制程序谱系与可复用技能，而不是只留下最高得分。泛化结论应优先看冻结之后的留出分布及有明示适配成本的实机试验。

## 局限与风险

开发期间允许对同一布局反复修复；库经验复用受场景、硬件接口、调用权限和技能依赖限制。外观、几何和任务变体仍可能导致显著回退。仓库主代码 MIT，第三方组件另计；多套任务仍依赖仿真资产、工作节点与可用的感知／规划服务，源码开放不等于各项结果已复现。

## 关联页面

- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [仿真到真机工作流](../methods/sim2real-transfer-workflow.md)

## 参考来源

- [原文和源码核对](../../sources/papers/gigaevo_robotics_arxiv_2612_02290.md)
- [官方固定提交的 Launcher 指南](https://github.com/CognitiveAISystems/GigaEvo-Robotics/blob/a17e222944011e20b37cdd7582ddb680a3fd27e1/docs/guides/LAUNCHER.md)

## 推荐继续阅读

先看附录 F 的成对准入和知识复用记录，再并读附录 A 与 C 的冻结评测口径，最后用官方 launcher 和结果索引定位可审计产物。
