---
type: entity
project_id: ruabench
arxiv: "2612.25287"
project: https://ruabench.github.io/
venue: "RUABench Team Technical Report"
code: https://github.com/RLinf/RUABench
repository_owner: RLinf
tags: [paper, benchmark, manipulation, real-time]
status: complete
updated: 2026-12-19
summary: "在 Isaac Sim 中让动态场景随推理的墙钟时间推进，用同一任务的离线与分档在线评测区分决策能力和响应速度。"
original:
  - ../../sources/papers/ruabench.md
sources:
  - ../../sources/papers/ruabench.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/agentic-manipulation-policies.md
  - ../overview/hub-embodied-eval-benchmark.md
---

# RUABench：面向机器人使用智能体的实时动态操作基准 | A Real-Time Dynamic Manipulation Benchmark for Robot-Use Agents

## 一句话定义

在动态操作任务中，比较同一个系统在“推理时世界暂停”和“推理时世界继续走”两种条件下能完成多少。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 通过机器人接口观察、决策和行动的智能体 |
| SR | Success Rate | 完整满足任务成功条件的比例 |
| AT-Score | Anytime Score | 在线时域内对已取得进展积分的归一化指标 |

## 为什么重要

离线能选中正确动作，不代表来得及接住移动目标。固定初始布局与仿真任务时限，只改墙钟节奏，能直接观察闭环响应变慢后丢掉了哪些进展。

## 核心机制

论文统计 57 种独立工作流、73 个任务与机体配置：42 个单臂夹爪、18 个双臂夹爪、8 个单臂灵巧手、5 个双臂灵巧手。此前代码快照盘点的 65 个任务 ID 是实现层键，不等于论文的独立工作流。仿真物理 200 Hz，控制与相机 20 Hz；控制步等于 50 ms 仿真时间，不等于所有模型每 50 ms 必须完成一次推理。离线等待推理时暂停仿真；三档在线分别以 0.125×、0.25×、1×推进，即每秒仿真给 8、4、1 秒墙钟时间。任务检查读仿真状态而非采信客户端的完成声明。

```mermaid
flowchart LR
    L["冻结布局及任务条件"] --> S["仿真与选定时钟模式"]
    S --> O["观测"]
    O --> P["策略或智能体"]
    P --> A["动作与时间约束"]
    A --> S
    S --> V["检查物理终态与里程碑"]
    V --> M["分别报告成功率、进度和在线进度曲线"]
```

## 实验与评测

论文表 2 中，GPT-6.2 Astra 从离线进度 23.45、成功率 9.77% 降至严格实时的 8.03、1.46%；Claude Opus 5.5 对应 22.32、10.96% 和 8.49、2.74%。Claude 受 API 限制每配置仅测一个代表布局，常规协议每配置 15 个，不宜把实时排名反转视作同等样本的稳定比较。进度分是 0–100，和成功率不是一个指标。论文按任务与机体配置等权汇总，评测是仿真而非真机。

### arXiv v1 附录补充

- **先验收时序再看策略成绩。** 附录 B 的峰值画面年龄和时钟滞后均须小于 500 ms，持续滞后须小于 250 ms（在 250 ms 窗口判定）。RTX 4090 单环境协议里，Astra 的 630 个单臂夹爪回合首轮均通过时序检查；这不是任务成功率。235 个回合用了已验证的配置覆盖，另外 395 个保持全精度，不应将吞吐外推到任意负载。
- **增加推理预算的收益受任务时钟约束。** 同一 Astra 从低档调到 xhigh，离线完整成功率 9.77%→22.10%，严格实时仅 1.46%→1.74%，实时进度 8.03→8.37。附录 E 的 10 个未见单臂组合及 5 个未见双臂任务中，三种微调端到端策略四档都没有完整成功，但仍可能有部分进展。
- **Anytime Score 不等于最终分。** 固定源码的步进积分初值为零，较早获得里程碑会累积更大面积；未成功的评估器曲线最高 99。超出时域的事件不产生额外面积。运行结果应同存时间戳、最终状态和时序有效性。

## 与其他工作对比

[具身智能体评测](../methods/embodied-agent-benchmarking.md)还需控制观测权限、布局与验收规则。这里的新增维度是将推理时间计入会继续演化的物理环境，不应拿离线排行榜替代线上排名。端到端基线按机体使用示范微调，文本智能体使用统一 RPent harness，比较的是整套系统，而非同训练数据的模型消融。

## 工程实践

先固定模型、布局、资产版本和时钟模式，再对照 `offline` 和 `realtime` 的动作时延及进度。代码将非法动作等方法错误记为失败，将仿真时钟或相机 SLA 问题记为无效基础设施试验；报告应同时保留无效与重试计数。基准是评测端，策略服务与权重需要另备。有关策略接入参见[智能体操作策略](../methods/agentic-manipulation-policies.md)。

### 源码运行时序图

以下是单回合 VLA 路径，依据 `runner/evaluation/launcher.py` 与 `runner/cli.py`，不代表 RPent 路径。

```mermaid
sequenceDiagram
    participant U as 评测命令
    participant L as Launcher
    participant W as Episode worker
    participant S as SimulationSession
    U->>L: eval vla 及任务与模式参数
    L->>L: 解析 PolicySpec 并生成 worker 命令
    alt dry run
        L-->>U: 输出命令，不启动仿真
    else 执行
        L->>W: subprocess.run
        W->>W: 解析并合并回合配置
        W->>S: run_environment 使用策略工厂
        S-->>W: 返回回合结果
        W-->>L: 输出结果与退出码
    end
```

## 局限与风险

作者结果绑定指定仿真、控制接口、布局与算力；不证明真实机械臂有同样的接触结果或节拍。此前版本记录人工审批；本次 Hugging Face 官方仓库元数据为公开且不门控，并实取了固定版本的资产清单。代码仓、数据仓和策略推理服务仍是独立依赖；没有验证所有文件下载或模型可运行。已通读 arXiv v1 正文及附录，静态核对源码和数据入口；未运行仿真。

## 结论

离线潜力和严格实时能力需要分别验收；进度、成功率与基础设施失败也不能混为一项。

## 关联页面

- [RUA-Arena](./paper-rua-arena.md) — 用练习后冻结的 harness 验证六轴迁移和墙钟效率，区别于动态时钟推进。

- [具身评测基准纵深](../overview/hub-embodied-eval-benchmark.md)
- [Robot-Use Agent](../concepts/robot-use-agent.md)

## 参考来源

- [官方报告、固定代码及数据归档](../../sources/papers/ruabench.md)

## 推荐继续阅读

先读报告 §4–6 与附录 B，再看在线文档的 Timing & Metrics；复现时从单回合开始，不把 dry-run 当成功轨迹。
