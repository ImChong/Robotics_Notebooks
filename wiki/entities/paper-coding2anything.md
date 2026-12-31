---
type: entity
project_id: coding2anything
arxiv: "2612.11844"
code: https://github.com/OpenDCAI/Coding2Anything
tags: [paper, survey, coding-agent, robot-use-agent, simulation, verification, tsinghua, ruc, pku, fudan, uestc, zhongguancun-academy, casia]
status: complete
updated: 2026-12-31
summary: "Coding2Anything 将代码作为生成、环境构建和物理控制的可执行接口，综述七个领域、七类可组合机制和五类评测目标，区分执行成功、物理效果与需求留存。"
original: ../../sources/papers/coding2anything_arxiv_2612_11844.md
sources:
  - ../../sources/papers/coding2anything_arxiv_2612_11844.md
  - ../../sources/repos/coding2anything.md
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/robot-agent-harness.md
  - ../entities/paper-coding-wam.md
  - ../entities/paper-pai-2209-07753-codeaspolicies.md
---

# Coding2Anything：代码作为生成与控制的可执行接口

## 一句话定义

用模型生成的程序描述任务规则、操作顺序、约束及恢复逻辑，由已有领域执行器产生可观察的产物或物理效果；本工作是跨七个领域的综述，不是一套新的通用控制策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DSL | Domain-Specific Language | 领域专用可执行表示 |
| API | Application Programming Interface | 领域工具调用接口 |
| RUA | Robot-Use Agent | 使用机器人工具和环境反馈的智能体 |
| RL | Reinforcement Learning | 通过运行反馈更新策略 |
| CAD | Computer-Aided Design | 可编程参数化设计 |
| SFT | Supervised Fine-Tuning | 用训练目标监督微调模型 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 论文 | [arXiv:2612.11844v3](https://arxiv.org/abs/2612.11844v3)（2026-12-22） |
| 作者 | Ke Wang、Jingtong Tan、Chengyu Shen 等 |
| 机构 | 清华大学、中国人民大学、北京大学、复旦大学、电子科技大学、北京中关村学院、中国科学院自动化研究所 |
| 配套仓库 | [OpenDCAI/Coding2Anything](https://github.com/OpenDCAI/Coding2Anything)；文献浏览与证据目录，不是统一算法 |
| 范围 | 结构化叙事综述，以 2021 年至 2026-11-21 为主，含早期基础工作和后续定向补充；非穷尽系统综述 |

## 为什么重要

代码不仅能写软件，也能表示仿真规则、奖励、场景、示范生成过程或调用运动技能的程序。对机器人而言，模型可以改高层逻辑，实时执行器仍负责物理动力学、反馈控制和安全。可执行不代表正确，代码易复用也不意味着换机器后仍能执行。

## 核心原理与流程总览

论文 §2–3 将程序分为三种角色：直接交付内容（源码/证明）、生成中间规范（CAD、场景）、编排已有操作（API/技能）。模型根据请求和初态提出候选程序，运行时执行该程序并返回产物、实际状态及观测。随后独立核验当前请求以及仍有效的旧约束，必要时按反馈修订。图中七类机制可以组合，不是每次都需要训练或走完整循环。

```mermaid
flowchart TD
  A["用户需求 / 初始状态 / 权限"] --> B["理解任务与规划"]
  B --> C["选择程序表示"]
  C --> D["生成候选 / 搜索"]
  D --> E["领域执行器 / Harness"]
  E --> F["产物、真实状态和观测"]
  F --> G["独立核验新要求与保留约束"]
  G -->|通过| H["交付或冻结程序"]
  G -->|失败或未决| I["归因、有限修订或停止"]
  I --> D
  H --> J["复用经验或技能库"]
  J -.-> B
  F -.-> K["可选离线学习 / 更新模型"]
  K -.-> D
```

七个领域：软件工程，Web 与软件操作，文档/设计/数据，音视频，CAD/3D，游戏/具身/仿真，科研软件与科学工作流。

### 具身方向：四类代码用法

| 代码作用 | 运行者 | 验收 |
|---|---|---|
| 生成环境和规则 | 游戏/物理引擎 | 可达状态、环境玩法、可解性 |
| 世界转移、技能库 | 仿真环境与现有原语 | 预测与观察、未见状态复用 |
| 生成任务、示范、奖励 | 仿真及 RL/IL 训练器 | 冻结生成物后在留出任务评测下游策略 |
| Code-as-policy | 程序运行时、感知与低层控制器 | 实际状态、交互、失败恢复与安全护栏 |

冻结代码可以根据观测分支，不必等价于固定轨迹；在线 Agent 动态生成程序也不等于直接控制电机。生成、执行、观测与安全分层保持各自时间尺度。

## 源码运行时序图

官方仓库没有综述所描述的统一机器人训练、推理或部署实现，该类时序图不适用。唯一直接运行的配套入口是离线文献浏览器（固定仓库版本 `591eab07`，已阅读 HTML 中的实际 JS 入口）。

```mermaid
sequenceDiagram
  participant U as Reader
  participant H as reference-explorer.html
  participant N as normalize
  participant R as render
  participant X as exportCsv
  U->>H: Open local HTML
  H->>N: Read embedded domain, curated and bibliography JSON
  N->>R: Supply normalized records
  U->>R: Filter, sort or switch mode
  R-->>U: Paginated reference cards
  U->>X: Export CSV
  X-->>U: Escaped CSV download
```

## 实验评测与对比

综述整理图 1 中 92 项（39 系统/方法、53 基准），独立基准登记共 129 项，表 1 比较 32 篇综述。以下是其引用研究的条件化数字，并非新实验或本文统一排行榜。

| 对照 | 综述报告 | 应如何解读 |
|---|---|---|
| PyRUA-Lean | 700 仿真实例，成功率 63.1→71.7%；共同成功项调用 17.0→8.7 | 同规划器/原语/调用预算，调用减少不等于所有任务时延同比减少 |
| R2E-Gym | 26 候选的 oracle 覆盖 64.4%，混合选择 51% | 搜索能力和选优能力分别评 |
| CADAgentBench | 100 个设计可见验收 98%，留出验收 70% | 搜索中见过的测例不能代替独立验收 |
| PaperBenchX | 93 任务平均分 59.08，仅 13 个超过 90 | 部分产物复现与整篇结果复现不同 |
| ChatCFD | 315 案例成功运行 82.1%，物理保真 68.12% | 求解器收敛不代表模型边界正确 |

五类验收分别检查程序正确性、产物质量、交互成功、编辑一致性和长时程完成。报告全尝试成功率与成功条件质量两项。对同一批任务，用仅 B 成功的次数减去仅 A 成功的次数再除以总任务数得到配对成功率差。独立同概率候选的理论 oracle 覆盖为 `1-(1-p)^N`，不是验证器实际选中的成功率。

## 工程实践与局限

- 区分生成器、选择器、反馈、执行器、被控制状态，以及学习和记忆的作用。比较时固定任务、输入、工具/预算并报告失败。
- 比较代码接口与直接生成/GUI 控制，在相同验收标准下测生成成本、真实执行耗时与复用成本。若一次性编写成本为 S、每次复用净节省 d，则简化盈亏平衡次数为 S/d；质量与接口变化会改变结论。
- 独立核验目标状态和未修改约束。物理失败可能已经改变现场，先重新观测再决定恢复；不能假定任意代码可回滚。
- 公开仓库为文献配套资料。固定版本 71 个唯一目录项皆为 abstract_checked；历史 177 条参考文献快照不等于 v3 的 256 条参考文献。未见 LICENSE，不直接声称许可开放。没有发布一个可部署、统一七领域的模型或控制器。
- 研究覆盖由作者选定，跨研究协议和预算差别大，数字须回到各自原论文核对。有限二进制完全表示物理世界仍是开放猜想。
- 本次全文核读综述 74 页与官方配套资源，未独立复现引用实验。

## 结论

Coding2Anything 的关键是让生成程序成为可检查、可重放、可修订的任务接口，而非用代码取代一切模型和控制器。

- 优先对能表达明确不变量和依赖的任务尝试代码接口。
- 机器人可把慢速编程逻辑与快速反馈控制分层。
- 将候选搜索反馈与持久的独立验收分开。
- 每次修订验证目标效果以及非目标状态是否意外变化。
- 用全尝试分母、配对任务和固定预算比较可复用程序与在线 Agent。
- 将仿真通过、部署成功及真机物理验收分别记录。

## 关联页面

- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [Code as Policies](paper-pai-2209-07753-codeaspolicies.md)
- [Coding-WAM](paper-coding-wam.md)
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [论文 v3 全文核读归档](../../sources/papers/coding2anything_arxiv_2612_11844.md)
- [官方配套仓库核查归档](../../sources/repos/coding2anything.md)

## 推荐继续阅读

- [原文 §5.6 游戏、具身、仿真与 §6 研究问题](https://arxiv.org/html/2612.11844v3)
- [官方证据目录](https://github.com/OpenDCAI/Coding2Anything/blob/main/catalog-evidence.md)
