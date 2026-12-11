---
type: entity
project_id: worldaa-paper
tags: [paper, benchmark, world-model, evaluation, shanghai-innovation-institute, hku]
status: complete
updated: 2026-12-11
arxiv: "2612.13258"
project: https://worldaa.sii.sh.cn/
summary: "世界模型评测框架，将已评基准表现与任务覆盖分开解释。"
original: ../../sources/papers/worldaa_arxiv_2612_13258.md
sources:
  - ../../sources/papers/worldaa_arxiv_2612_13258.md
related:
  - ./worldaakit.md
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# WorldAA：世界模型统一评测与能力分析 | WorldAA: A Unified Framework for World Model Evaluation and Capability Analysis

## 一句话定义

WorldAA 给世界理解、生成预测、交互响应与任务执行制定统一分类，同时保留各基准原生接口、评分与覆盖范围。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WorldAA | World Artificial Analysis | 论文提出的框架与指数 |
| GWM | General World Model | 通用世界模型 |
| WAM | World Action Model | 世界动作模型 |
| VLA | Vision-Language-Action | 视觉语言动作策略 |

## 为什么重要

生成画面逼真不代表能完成连续操作；成绩高但覆盖窄，也不等于完整基准优胜。先找与你的任务一致的口径，再看汇总排名。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | MassLab@SII、上海创智学院、香港大学 |

## 核心原理

论文评测 20 个模型、24 个基准。按理解、生成与预测、交互响应、动作规划与任务效用分四类，再按八类能力（含控制遵循、时序、物理和任务效用）分解。Specialization 对已评基准做加权均值；Versatility 采用全量固定权重作分母；Balanced 取两者均值。后两项考虑覆盖，不是在同一任务上直接测出的成功率。工具会保留不适用与未评状态；附录 A 中的横线不是实测零分。能力组另有完整覆盖门槛（附录 D）：180 个模型–能力组组合中，只有 76 个齐备所需指标，另外 104 个不参与对应能力组排名。

## 流程总览

```mermaid
flowchart LR
    A["模型协议"] --> C["配对兼容任务"]
    B["基准协议"] --> C
    C --> D["运行原评测并记录覆盖"]
    D --> E["原始指标与逐样本证据"]
    E --> F["已评表现与全量覆盖分开汇总"]
```

## 工程实践

用 [WorldAAKit](./worldaakit.md) 保留配置、证据及原生参数。对比前核对版本、子集、随机化、输入和通过条件。长程任务分别报告首步通过、全链通过和逐阶段条件保持率。以 C8 闭环分组为例，使用 LIBERO、RoboTwin 2.0 Randomized/Hard 和 RoboDojo 仿真三项成功率，权重比为 2:8:7；CALVIN 链式指标单列，不重复计入该分组。

### 源码运行时序图

对应官方评估工具包 [`MassLab-SII/WorldAAKit@155be39`](https://github.com/MassLab-SII/WorldAAKit/tree/155be39)（CLI `worldaakit suite {plan|setup|doctor|run}`、套件调度 `worldaakit.suite.SuiteRunner` 及基准脚本 `examples/rbench/run_full.py`、`examples/libero/run_libero_openwam.sh`）。以下按核对入口展示标准化多后端评测流水线：

```mermaid
sequenceDiagram
    autonumber
    actor CLI as "examples/libero/run_libero_openwam.sh / run_full.py"
    participant Suite as "worldaakit.suite (load_suite / SuiteRunner)"
    participant Preflight as "协议兼容性与环境 Preflight"
    participant Backend as "隔离运行时 (LIBERO / RBench / Video Backend)"

    CLI->>Suite: 加载评测配置 YAML 并解析待测模型与基准协议 (T1–T4 / C1–C8)
    Suite->>Preflight: 校验模型-基准协议兼容矩阵与必需环境变量
    Preflight-->>Suite: 确认就绪并划分隔离执行阶段
    loop 逐基准任务/样本（支持断点续跑）
        Suite->>Backend: 在独立环境触发生成、策略交互或视频物理打分
        Backend-->>Suite: 回传带哈希校验的可追溯评测结果
    end
```

## 评测与结果

表 8 的 CALVIN 仿真中，InternW0-Δ 从第一步 99.6% 到第五步 76.4%，VPP2 从 67.5% 到 4.6%。它说明同一仿真协议中链式表现差距会扩大，不是真机验收。§4.3 也报告 π0.5 和 VPP2 在标准 LIBERO 只差约一个百分点，而在 RoboTwin 2.0 差距超过 29 个百分点。

## 局限与风险

附录 E 中四类各占 25%，类内权重参考引文与时间，不等于部署需求。原表涉及子集、引用的外部结果及不同评审配置。复用原生仿真器不代表已与原榜成绩对齐（附录 F.4）。附录 G.4 的基准微调策略与零样本视觉语言模型使用不同接口与预算；LIBERO 部分模型可查询仿真深度，不能认为各模型共用训练和观测条件。STEVO-Bench 改用 Qwen 评审而非官方 Gemini，仍以 221 个公开任务为分母；部分视频 API 的拒绝样本则按附录 G 所述排除。不要把不同评审器或分母下的分数直接合并。未运行基准或复算完整榜单。

## 对比与选型

与仅评视频质量的单一榜单不同，WorldAA 还单列交互、动作与任务效用；如果要做模型头对头比较，应在共享基准和预算上重跑，不把覆盖差异读成能力差异。

## 结论

适合定位某类任务的短板；报告时保留成功判据、指标分母、任务覆盖和真实运行条件，不以总分替代验收。

- 同一任务验收时先对齐协议与接口。
- 跨模型比较同时报告分数与任务覆盖。
- 用首步和全链通过率区分启动与持续执行能力。

## 关联页面

- [具身智能体评测](../methods/embodied-agent-benchmarking.md) · [生成式世界模型](../methods/generative-world-models.md)
- [WorldAAKit](./worldaakit.md) · [世界动作模型](../concepts/world-action-models.md) · [具身基准选型](../queries/embodied-eval-benchmark-selection-loop.md)

- [纵深路线](../../roadmap/depth-embodied-eval.md)

## 参考来源

- [原文核对](../../sources/papers/worldaa_arxiv_2612_13258.md)

## 推荐继续阅读

- [作者项目主页](https://worldaa.sii.sh.cn/)
