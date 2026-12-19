---
type: entity
project_id: paper-roboquiz-1
arxiv: "2612.25717"
status: complete
updated: 2026-12-19
tags: [paper, robotics, benchmark]
code: https://github.com/roboquiz/roboquiz
summary: "以匹配的仿真案例比较具身判断、动作条件视频与闭环政策，另用独立真机试验检查部署。"
original: ../../sources/papers/paper-roboquiz-1.md
sources:
  - ../../sources/papers/paper-roboquiz-1.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/ai-benchmark-evaluation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# RoboQuiz 1.0：具身判断、预测与部署四轨评测 | Towards General Physical Agents


## 一句话定义

同一道机器人题，从判断、预想后果和执行三面检查，再另做真机题，定位差距出在哪一环。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
| --- | --- | --- |
| VQA | Visual Question Answering | T1 中的能力探针 |
| TSR | Task Success Rate | 是否达到任务完成条件 |
| RUA | Robot-Use Agent | 通过接口使用机器人的智能体 |

## 为什么重要

能答对下一步不保证能做对；视频像真不保证能修复动作计划；仿真排序也未必等于真机排序。让测试案例可对应，才能比较这些差距。

## 核心机制

```mermaid
flowchart LR
    A["共享仿真任务与条件"] --> B["T1 具身决策与在线执行"]
    A --> C["T2 动作条件视频预测"]
    A --> D["T3 仿真部署"]
    E["独立硬件试验"] --> F["T4 真机部署"]
    B --> G["按各轨指标分别报告"]
    C --> G
    D --> G
    F --> G
```

## 实验与评测

表 3 为各轨登记 600/600/600/69 案例；T1 榜单分值采用其中 391 个诊断案例的复合分，独立的任务成功率用完整套件。T4 领先条目 π0.5 为 18/69，并非可和其他轨道分数求平均。按作者表 12，在 10 个接口修订任务上，固定的三个执行器从零成功升至 19%、11%、11%；这是接口修订并非重新训练权重。

## 与其他工作对比

[e2RUA](./paper-e2rua.md) 是 T1 诊断的前序论文；其 391 案例及固定模型换接口的结果不应被当成四轨总成绩。

## 结论

同一任务身份便于比较能力差距，不意味着四条轨道可以共用一个成功率。

- 将视频一致性、抓取条件和闭环结果分别报告。
- 同时留仿真和真机各自的试验清单。
- 检验接口迭代时冻结执行模型，并隔离修订与留出任务。

## 工程实践

官方仓库含评测、模拟器及基线适配；数据和第三方资产遵循各自许可。下图仅静态核对 [T3 CLI](https://github.com/roboquiz/roboquiz/blob/60591b2a6e4ed4bad01307470bfb124939cdc541/scripts/roboquiz_cli/track3.py)，不是已经运行的回放。

```mermaid
sequenceDiagram
    participant C as 统一 CLI
    participant T as T3 launcher
    participant P as 策略服务
    participant S as 仿真评测
    C->>T: 分派策略与任务配置
    T->>P: 使用既有服务或启动本地适配器
    T->>S: 启动指定任务与划分
    loop 闭环步进
        S->>P: 发观测
        P-->>S: 回动作
    end
    S-->>T: 写出执行与评分产物
```

## 局限

独立真机轨道不能用仿真上的单案例因果推断替代；预测与执行有相关性，也不保证把预测给模型就能修好失败计划。


## 关联页面

- [具身智能体评测](../methods/embodied-agent-benchmarking.md)：把能力、预测、执行和结果分开记。
- [AI 基准评测](../methods/ai-benchmark-evaluation.md)：保留分母、环境、评分器和试验条件。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照四轨匹配案例在具身基准选型中的评测维度与真机分工。

## 参考来源

- [论文与官方资料归档](../../sources/papers/paper-roboquiz-1.md)

## 继续阅读

- 对照[原文评测协议与结果表](https://arxiv.org/html/2612.25717v1)，不要只看总体分。
