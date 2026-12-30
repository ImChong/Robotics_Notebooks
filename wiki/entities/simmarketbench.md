---
type: entity
project_id: simmarketbench
code: https://github.com/TalkingData/SimMarketBench
repository_owner: TalkingData
tags: [repo, benchmark, agentic, evaluation, simulation, language-model]
status: complete
updated: 2026-12-30
summary: "SimMarketBench 用20项部分可观测经营任务检验冻结代码策略与逐轮智能体；6600局公开结果可复算，11模型综合分均负，尚不能推断真实市场收益。"
original:
  - ../../sources/repos/simmarketbench.md
sources:
  - ../../sources/repos/simmarketbench.md
related:
  - ../concepts/ai-agent-evaluation.md
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/robot-agent-harness.md
---

# SimMarketBench | 仿真竞争市场中的 AI 战略决策评测

## 一句话定义

让智能体在会响应自身行为的竞争环境中执行有限期经营任务，按最终结算的净贡献打分，而非评价文字方案；为机器人智能体的闭环评测和固定技能对比提供跨域方法参考。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 生成策略或者逐轮行动的模型 |
| POMDP | Partially Observable Markov Decision Process | 只能观察部分真实状态的序贯决策抽象 |
| ROI | Return on Investment | 投资回报率；此榜得分不是通用真实 ROI |
| CI | Confidence Interval | 本报告配对市场重采样区间 |

## 为什么重要

用户准备构建 Agent-training-friendly 仿真时，可借鉴其冻结题包、配对市场初态、策略与环境反馈闭环、独立审核和结果账本。商业经营模拟不是机器人动力学或真机评测；可迁移的是评测方法，而非任务成绩。

## 核心信息

| 项目 | 核查结论 |
|---|---|
| 团队 | 北京腾云天下科技有限公司（TalkingData） |
| 技术报告 | 2026-12-24，RC6 / v0.5 |
| 代码 | [MIT，固定版本](https://github.com/TalkingData/SimMarketBench/tree/376877e5d38201b162f9b5f0ad98783e5f4736e6) |
| 任务 | 20项，8类主体，单市场遍历20题为527决策轮 |
| 数据 | 220份冻结策略、6600局/600市场的公开分数与收支，非完整原始调用轨迹 |
| 逐轮榜 | 未发布 |

## 核心原理

```mermaid
flowchart LR
    F["冻结任务、种子和资金基数"] --> M["市场状态与公开观察"]
    M --> A["程序模式：冻结策略<br/>或逐轮模型"]
    A --> V["接口验证与资源约束"]
    V --> W["World 推进需求、竞争、供给、交易"]
    W -->|新报表和延迟反馈| M
    W --> C["期末履约清算"]
    C --> R["单局收益归一化"]
    R --> G["题内平均、20题等权及配对区间"]
```

两种入口共用任务规则，但考察不同层级：program 是任务前编程，冻结代码每局新进程执行；interactive 每轮调用模型，跨轮保留会话，模式分别排名。各模型独立在共享初态经营，对手为规则驱动的市场实体，并非11模型同时竞争。合法行动改变后续现金、库存、供需、竞争方反馈；同 seed 不代表后续观测完全相同。

单局评分为 $S=100P/(|P|+C)$（人民币分，P为已结清净收益/增量贡献，C为题目固定资金基数）。P=±C 得±50，先逐局非线性归一化而后平均。已归因模型无效局-100，系统故障、结果缺失和待审核不应当被记为策略亏损。每题等权，不同活动的金额基数和经营期限仍不相等。

## 评测

| 指标 | 作者发布 / 本地复算 |
|---|---|
| GPT-6.3 Astra | -2.342，225/600正收益，11/20题第一 |
| MiniMax M4 | -10.860，116/600正收益 |
| Seed Evolving | -12.145，99/600正收益 |
| 全部 | 6580有效/6600计划，1114正、18零、5448负、20无效；全部11模型综合分负 |
| 市场覆盖 | 304/600至少一份正收益，296个未观察到正收益（非无解判据） |
| Astra 相对 M4 | 差8.518分；95%配对市场重采样区间 [7.755,9.306] |

同题共享30个市场，每模型每题只有一份选定策略，220份交卷；另440局检查不入总榜。20份生成超时有可运行代码，区别于20个无效经营局（第04题支出超过现金）。11题按净收益，9题按增量净贡献，负增量未必代表亏损。区间固定任务与策略，不能说明重复生成策略的稳定性。27份已知补跑、175份补跑状态未知、24份输出限制未核，因而不当作等计算预算下的模型能力因果对比。

制题者校准以可重放盈利路径与固定策略对照任务难度；同广告支出48组中使用回单方案42组更优、平均+824元，但听众召回120组中持续反馈方案并未显示稳定优势。这种对照思路可以用于机器人相同资源预算下的感知/反馈消融，不能直接外推成功率。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant O as Organizer
    participant H as Harbor ProgramAgent
    participant V as Trusted episode_runner
    participant P as StrategyProcess
    participant W as Session and World
    participant R as evaluation rank
    O->>O: evaluation.export and freeze
    O->>H: task bundle and 5400s deadline
    H->>V: frozen strategy.py
    loop Every planned seed
        V->>W: new_session
        V->>P: fresh worker
        loop Enabled operating round
            W->>V: observe
            V->>P: decide observation
            P->>V: JSON action
            V->>W: step
        end
        V->>W: finish and settle
        V->>R: per-market result
    end
    O->>R: capture and reviewed adjudication
    R->>R: official_score and rank
```

依据代表任务20的 `tests/verify.py` → `benchmarks/episode_runner.py::grade_batch/grade` → StrategyProcess 和 Session/World，以及 evaluation/export.py、rank.py、score.py。逐轮模式另由 `run.py` 调用 `InteractiveAgent` 和受保护的 episode_live 服务，一轮只有一次成功提交，不复用上一市场会话。

## 工程实践与复现

- 官方离线复算：`python experiments/program/analysis/annotate.py`、`render.py`、`verify.py`，Python3.12；无需模型 API。固定版本实际执行上述三脚本，220份策略哈希与6600局账目/分数、220次逐题剔除、55配对区间、1320源码摘录及图表均验证通过。另做 Decimal 逐局独立检查、22项评分/排名/运行时题包单测和3856个Python AST检查通过。
- 公开 SHA256SUMS 实测273/277，4个报告/渲染或校验脚本条目不匹配；生成清单30/32，两份HTML不匹配。固定 HEAD 数值复算通过，并非发布清单全字节复现。详情见来源归档。
- 新模型评估需 Harbor0.27.0、Docker Compose、隔离容器与凭据；程序禁网络、子进程和跨局状态。作者ARM64验证代表任务，AMD64原生尚未验证；不能关闭隔离检查规避故障。本次未启动容器、模型或执行策略运行。

## 局限与风险

经济行为是简化规则与人工校准，未用独立真实业务数据验证；不是现实财务预测。已有数据仅支持固定选定策略及公开收支的复算，并非重新调用 LLM、重新生成策略、独立运行600市场或真实环境；制题者参考控制/逐局校准数据未公开。未发布逐轮模式排名，不能宣称程序模式代替真正连续模型推理。

## 关联页面

- [AI Agent 评测](../concepts/ai-agent-evaluation.md) — 固定任务、可核查结果与失败归因。
- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md) — 配对初态、受控对照与轨迹证据。
- [Robot Agent Harness](../methods/robot-agent-harness.md) — 约束工具接口和执行反馈。
- [智能体机器人纵深 Stage 5](../../roadmap/depth-agentic-robotics.md) — 跨域评测方法参考。

## 参考来源

- [官方报告、执行源码与离线复算记录](../../sources/repos/simmarketbench.md)

## 推荐继续阅读

- [官方原始仓库](https://github.com/TalkingData/SimMarketBench)
- [固定版本实验结果与数据](https://github.com/TalkingData/SimMarketBench/tree/376877e5d38201b162f9b5f0ad98783e5f4736e6/experiments/program)
