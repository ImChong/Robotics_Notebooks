---
type: entity
project_id: levels-of-embodied-intelligence
arxiv: "2612.05701"
doi: "10.48550/arXiv.2612.05701"
project: https://roban-ai.github.io/blog/levels-of-embodied-intelligence/
code: https://github.com/Roban-AI/levels-of-embodied-intelligence
tags: [paper, embodied-ai, rsi, continual-learning, benchmark, tsinghua, pku, cmu, hku, uc-berkeley]
status: complete
updated: 2026-12-08
summary: "LoEI 用 L0–L5 描述机器人从固定控制到改进学习程序的证据，把任务广度与学习自主性分开；作者审计的 24 个系统均无完整 L3 公开证据。"
related:
  - ./paper-eva-self-improving-embodied-agents.md
  - ./paper-compounding-physical-rsi.md
  - ../concepts/recursive-self-improvement.md
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/enpire.md
  - ../overview/hub-embodied-eval-benchmark.md
sources:
  - ../../sources/papers/loei_arxiv_2612_05701.md
  - ../../sources/sites/roban-ai-loei.md
  - ../../sources/repos/roban-ai-loei.md
original:
  - ../../sources/papers/loei_arxiv_2612_05701.md
---

# 具身智能分级 LoEI：迈向自进化机器人｜Levels of Embodied Intelligence: A Vision and Roadmap toward Self-Evolving Robots

## 一句话定义

LoEI 判断整个部署系统能否从实际工作中保留可归因的能力增益，并把任务、机器人本体和环境的覆盖面另行报告。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| LoEI | Levels of Embodied Intelligence | 针对部署系统学习能力的六级框架 |
| RSI | Recursive Self-Improvement | 改进学习程序本身，而不只是把现有策略训得更好 |
| VLA | Vision-Language-Action | 能广泛执行多类任务的模型不一定在服役中学习 |
| CI | Confidence Interval | 用于量化更新组相对冻结对照的增益不确定性 |

## 为什么重要

同一条操作演示可能来自固定脚本、预训练策略，或跨班次保留下来的改进。三者即使成功率相同，也不能算同一种学习证据。观察对象应包含策略、记忆、技能库、工具与本体，不只检查是否改了模型权重。

| 核心信息 | 内容 |
| --- | --- |
| 论文 | Shiyu Huang 等 57 位作者，arXiv:2612.05701v2；2026-12-03 UTC 首次提交，12-04 修订 |
| 机构 | Roban AI、清华大学、北京大学、卡内基梅隆大学、加州大学伯克利分校、香港大学等；完整署名见原文首页 |
| 研究类型 | 分级框架、公开证据审计、评估协议和实验路线；不发布一个新的机器人策略 |

## 核心原理

| 级别 | 判别看什么 |
| --- | --- |
| L0 Scripted | 行为由固定程序或控制律规定；有反馈不等于学习。 |
| L1 Specialist | 学会一个有界任务族；在同一族内适配新物体不代表能处理新任务族。 |
| L2 Generalist | 预训练得到跨任务能力，但部署后能力库固定；重规划或短时上下文不代表持久学习。 |
| L3 Self-Practice | 运行经验形成可留存的权重、记忆、技能或代码更新，后续未见试验显示有归因的提升，且人工帮助有记录和上限。 |
| L4 Lifelong Intelligence | 系统自己发现学习需求并发起周期，持续增加技能族，并独立复测原有技能。 |
| L5 Embodied AGI | 修订的是学习程序；新学习者在未见故障上受益，且由独立真机测试确认。级别名不是通用智能认证。 |

## 流程总览

```mermaid
flowchart LR
  start["同一已能工作的系统版本"] --> learn["更新组：运行经验形成并保留候选更新"]
  start --> frozen["对照组：只冻结被检验的更新"]
  learn --> verify["跨班次交错运行不参与练习的评估任务"]
  frozen --> verify
  verify --> card["比较增益差并登记来源、成本、人工帮助"]
  card --> gate{"达预登记的提升与安全门槛？"}
  gate -->|"是"| retain["按适用条件保存版本并复测旧技能"]
  gate -->|"否"| revert["保留或回滚到已有版本，记录失败"]
```

## 源码运行时序图

此图是已公开的**资料校验流程**，不是论文设想的机器人训练闭环。

```mermaid
sequenceDiagram
  autonumber
  participant U as 维护者
  participant V as scripts/validate.py
  participant D as data CSV 与 JSON
  participant M as 矩阵清单
  participant G as generate_public.py --check
  U->>V: sh scripts/validate.sh
  V->>D: 解析表格，核对审计和广度记录与目录的一致性
  V->>M: 比较 systems.csv 哈希并检查图文件存在
  V->>G: 校验生成的双语 README 与徽章
  G->>D: 读取目录、主题和元数据，渲染后比较现存文件
  G-->>V: 返回同步状态
  V-->>U: 报告通过或逐项错误
```

## 评测协议与证据

| 条目 | 按原文的读取方式 |
| --- | --- |
| P1：运行期间提升 | 附录 B 的审计设置为 8 周、至少 20 个任务、每项每次评测至少 20 次；跨任务族主张至少覆盖 3 个任务类别。目标增益为 10 个百分点；基线介于 90%（含）与 100%（不含）时可用剩余错误减半。人工纠正上限为每 100 回合 10 次；操作员主导的重训及新人工演示不计入该审计条件。 |
| P2：更新来源 | 权重更新须有来自运行的自主经验或运行时更新过的模型样本；记忆和代码则要标记真正留下了什么、后来帮助了什么。重新看一眼得到物体新位置只是状态刷新。 |
| P3：旧任务保留 | 自主新增至少 5 个技能族后，对正基线旧任务计算新旧成功率之比，上限取 1；宏平均至少 95%，每项至少 80%，零基线单列。 |
| P4：能力广度 | 单独报告任务族、本体及环境；跨本体时对照零样本与目标本体微调，不能用总任务数量替代。 |
| P5：归因 | 两组同起点、同条件、同帮助规则；只切换目标持久更新。对两组的增益差按任务做配对 bootstrap，95% 区间下界须大于零。 |

附录 F 的 **24 个样本**以 2026-10-13 公开证据为初始审计窗口：**0 完整通过、23 候选、1 个设置未满足审计条件**。85 个系统与 17 个组件是另一个口径；基准成绩汇编也不是长期实验。AutoRT 收集 7 个月与后续策略在挑选、擦拭测试上的成绩不是同一个观察窗口；HIL-SERL 的小时级真机增益也不证明跨周保留。不能把证据不足解释成系统一定没有能力，更不能外推出截至今日全行业没有 L3。

## 对比：真机自练与部署期持续学习

[ENPIRE](../methods/enpire.md) 展示自动复位、结果验证和真机策略迭代能怎样接起来；LoEI 附录 F 将它列为 L3 候选。作者的审计指出，小时级的真机改进尚不能验证跨班次保留；还需有冻结被检验更新的匹配对照。两者回答的是「怎么做」和「什么证据算数」两个不同的问题。

## 结论

LoEI 最有用的是把“部署后自己变好”变成能被对照实验检验的说法，而不是再做一张通用机器人排行榜。

- 对同一个已经能工作的系统做对照，隔离更新本身，不把复标相机、任务变简单或操作员更熟练当成收益。
- 把成功率、任务覆盖、运行时间与人工开销分开报；一次 Demo 的好坏不足以判级。
- 若主张终身学习，要追踪系统是否主动发起新周期，以及原有技能是否持续有效。
- 若主张改进了学习方法，让新学习者使用旧、新程序，在可比资源和独立判据下复测。

## 工程实践

- **从一个反复出现的故障起步。** 目标挪动先重观测；反复打滑才检查是否有必要练新抓法。提前划出练习任务、未见验收集与旧任务回归集。
- **量化机会成本。** 在持续更新组、冻结对照组之外，配一个等资源离线训练组；同时记录 GPU 时间、机器人占用、布置、复位、人工接管及复核时间。L5 另比较新旧学习程序，不沿用已经受益的策略作为唯一起点。
- **分离评分与候选生成。** 验收依据独立物理结果；若修改了完成检查器，由外部判据复验。技能版本绑定本体、工具和标定，留可回退版本。
- **配套代码的边界。** 官方提供目录、审计数据、门槛和校验脚本，不提供一套 LoEI 真机系统。固定版本的校验在 CPU 上通过：102 条系统与组件、24 条系统审计、100 条广度记录，另有 12 类 256 项文献目录。目录更新不等于扩充论文审计样本；校验也没有重跑机器人实验。

## 局限与风险

8 周、任务数和人工预算是作者此次审计的操作门槛，不是所有场景通用的安全或商业上线标准。虚拟试验可按交互次数、更新轮次和算力描述，但不自动提供真机证据。目录按公开资料选样、设置不同，不适合把不同任务或来源的分数拼成一张榜。

## 关联页面

- [EVA：从虚拟到现实的具身智能体](./paper-eva-self-improving-embodied-agents.md)：EVA 讨论虚实循环怎么搭，LoEI 讨论部署后更新该怎样验。
- [Compounding Physical RSI](./paper-compounding-physical-rsi.md)：对照特定训练方案的累积增益与 LoEI 的运行期证据边界。
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)：补充独立成功判据与评测接口。
- [具身大模型评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)：区分单次基准成绩、真机回归与部署期增益归因。
- [RSI 纵深路线](../../roadmap/depth-rsi.md)：在边界判别阶段引入部署时间轴、可归因对照与人工预算。

## 参考来源

- [论文 v2 全文与版本核对](../../sources/papers/loei_arxiv_2612_05701.md)
- [作者项目页](../../sources/sites/roban-ai-loei.md)
- [配套仓库及固定版本验证](../../sources/repos/roban-ai-loei.md)

## 推荐继续阅读

- [作者公开审计账本](https://github.com/Roban-AI/levels-of-embodied-intelligence/blob/68c0125ba0cf25cd4688b12414922faf41c26b45/data/audit_decisions.csv)：看每个系统在哪一项缺证据。
- [论文证据卡与协议](https://arxiv.org/html/2612.05701v2)：将更新来源、对照策略与人工帮助写进试验计划。
