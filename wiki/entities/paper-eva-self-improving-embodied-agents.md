---
type: entity
project_id: eva-self-improving-embodied-agents
tags: [embodied-ai, sim2real, tsinghua, pku, hkust-gz, adelaide]
status: complete
updated: 2026-12-10
venue: "RoboProbe 官网综述 (2026-11)"
project: "https://roboprobe.org/blog/self-improving-embodied-agents/"
summary: "EVA 是一套从虚拟智能体走向真机的综述框架：先离线扩展仿真并验证冷启动，再把真机经验反馈给仿真和智能体；论文不宣称已跑通全闭环。"
original: ../../sources/papers/eva_self_improving_embodied_agents.md
sources:
  - ../../sources/papers/eva_self_improving_embodied_agents.md
  - ../../sources/sites/roboprobe-eva.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/embodied-agent-benchmarking.md
  - ./paper-real2worlds2real.md
  - ./paper-levels-of-embodied-intelligence.md
  - ./paper-roboevo2-2611-34675.md
---

# Self-Improving Embodied Agents: Making the Leap from Virtual to Real Worlds｜自我改进的具身智能体：从虚拟走向现实

## 一句话定义

EVA 将虚拟环境练习、真机冷启动和真机反馈回流组织成两阶段研究路线，并用能否改进下一轮的改进过程，区分自我改进与严格递归自我改进。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| EVA | Embodied Virtual-to-Real Agents | 本文提出的虚拟到现实具身智能体框架 |
| RSI | Recursive Self-Improvement | 严格意义下，改进过程本身也是下一轮的更新对象 |
| VLA | Vision-Language-Action | 可被高层智能体调用的视觉语言动作策略之一 |
| LLM | Large Language Model | 可提议技能、生成程序或直接提出动作 |

## 为什么重要

仿真能便宜地重复试验，却可能在接触、摩擦或复位上与真机偏离。单次部署成功也不能证明系统能持续改进。本文把“练什么”“动作由谁生成”“怎样验证并保留修改”拆开，使仿真资产、执行框架和策略的收益可以分别检验。

| 核心信息 | 内容 |
| --- | --- |
| 机构 | 清华大学、北京大学、香港科技大学（广州）、阿德莱德大学、RoboProbe |
| 署名角色 | Wenbo Zhang 为项目负责人；Mengdi Xu 为通讯作者；完整团队顺序见论文归档 |
| 材料 | 2026 年 11 月 RoboProbe 官网综述；未核实同名 arXiv 编号 |

## 核心原理

- **离线扩展到冷启动（§2.3、§3）。** 用离线现实数据校准仿真，再扩展资产、场景、物理参数和任务课程。冷启动指智能体不依赖既往真机交互经验；不等于仿真构建阶段没用现实数据。作者提出用成组任务的虚实表现一致性判断迁移条件，但没有给出通用阈值。
- **具身执行（§4）。** 基座模型、执行框架与本体共同作用。System 2 选择或监督已训练技能；Code as Policy 由模型生成程序或约束，求解器计算动作；LLM as Policy 则由模型直接提出动作，仍经工具接口下发。论文也讨论策略训练和多机器人协作。
- **在线回流与跨轮更新（§5）。** 将真机结果用于修仿真、训练基座、改记忆/工具/编排或附属策略，乃至改本体与工具。Eq. (3) 的强验收比较未用于形成修改的后续任务，未退化才保留；仅编译通过是较弱门槛。即使连续更新模型参数，只要改进器仍固定，就不构成严格 RSI 的证据。

```mermaid
flowchart LR
  data["离线真实数据"] --> sim["校准并扩展虚拟环境"]
  sim --> practice["虚拟任务练习与成组评测"]
  practice --> gate{"冷启动证据是否充分"}
  gate -->|"尚不充分"| sim
  gate -->|"逐步进入"| realtrial["受控真机试验"]
  realtrial --> logs["回流执行、失败与成本记录"]
  logs --> change["形成环境或智能体候选修改"]
  change --> holdout{"新任务验收与旧任务回归"}
  holdout -->|"通过"| sim
  holdout -->|"未通过"| baseline["保留上一版"]
  change -.-> improve["严格 RSI 另需验证改进器更新"]
```

## 工程实践

| 项目 | 建议 |
| --- | --- |
| 执行接口 | 把模型推理与实时控制分开；记录观测到动作的时延、动作取消、人工接管和恢复成本 |
| 验收指标 | 报告轨迹用时、失败类型、真实成功率、换布局泛化与安全停止，不能只看一个总分 |
| 源码运行时序图 | **不适用**：该文为综述；官方博客没有完整 EVA 实现入口。组织名下的 RoboDojo harness 不能代替两阶段流程 |
| 代码、数据与权重 | [官方入口核验](../../sources/sites/roboprobe-eva.md)；截至 2026-12-01 未见该综述的整套运行资源 |

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测证据与对比

| 证据 | 能说明什么 | 不能说明什么 |
| --- | --- | --- |
| EVA（§2.3、§6） | 框架定义了冷启动与虚实共同改进需要的证据 | 未给出统一冷启动阈值；综述没有报告完整两阶段系统的独立真机评测 |
| RoboDojo（§4.6 转述） | Astra 官方协议 2,100 次试验的平均成功率为 22.48%；DeepSeek-Flash 例子为 1.92% | 后者每项 10 次，前者每项 50 次；不是等预算对照，也不是 EVA 真机成绩 |
| [Real2Worlds2Real](./paper-real2worlds2real.md) 与 [RoboEvo²](./paper-roboevo2-2611-34675.md) | 前者便于对照造场景及迁移，后者便于对照执行框架与策略的跨轮更新 | 各自的部分闭环不等于同一系统验证了 EVA 的两阶段路线 |

## 结论

EVA 的用途是定义下一步该补什么证据，而不是为某个已部署系统背书。

- 先用同一任务和观测/动作接口跑虚实成对试验；区分视觉近似、动力学近似和任务结果一致性。
- 留出没参与修改的新任务，同时保留旧任务回归集；用实测成功与失败判据替代模型自报。
- 若主张严格 RSI，比较更新后的改进器和冻结改进器，匹配真机时长、模型调用与人工复位预算。

## 局限与风险

论文 §6 认为当下的关键缺口仍是控制延迟、接触与精细操作失败、训练/推理及真机复位成本，以及物理和信息安全。仿真可暂停等待推理，真机不可；重复用同一验证集筛选改动会让看似稳定的提升变成过拟合。上机测试需独立保护和可停止边界，不用模型评分替代硬件验证。

## 关联页面

- [LoEI 具身智能分级](./paper-levels-of-embodied-intelligence.md)：以冻结更新的匹配对照区分仿真扩展、运行中适配和部署后的持久学习。
- [机器人智能体执行框架](../methods/robot-agent-harness.md)：把提议、硬件控制与完成验证分离。
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：将冷启动拆成可诊断的迁移门槛。
- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)：设计外部成功判据、复测和比较预算。

## 参考来源

- [官方 PDF 与全文核验记录](../../sources/papers/eva_self_improving_embodied_agents.md)
- [RoboProbe 官方解读与代码状态](../../sources/sites/roboprobe-eva.md)

## 推荐继续阅读

- [RoboProbe EVA 官方博客](https://roboprobe.org/blog/self-improving-embodied-agents/)：从结构图快速进入论文对应章节。
- [RoboDojo 官方评测项目](https://robodojo-benchmark.com/leaderboard)：核对引用评测的分组与协议。
