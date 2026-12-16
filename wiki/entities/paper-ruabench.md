---
type: entity
project_id: ruabench
project: https://ruabench.github.io/
venue: "RUABench Team Technical Report"
code: https://github.com/RLinf/RUABench
repository_owner: RLinf
tags: [paper, benchmark, manipulation, real-time]
status: complete
updated: 2026-12-16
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

官方代码列出 65 个唯一任务、73 个任务与机体配置，差额是 8 个在 FR3 加 Sharpa 手上复用的任务 ID。仿真物理 200 Hz，控制与相机 20 Hz；控制步等于 50 ms 仿真时间，不等于所有模型每 50 ms 必须完成一次推理。离线等待推理时暂停仿真；三档在线分别以 0.125×、0.25×、1×推进，即每秒仿真给 8、4、1 秒墙钟时间。任务检查读仿真状态而非采信客户端的完成声明。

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

作者结果绑定指定仿真、控制接口、布局与算力；不证明真实机械臂有同样的接触结果或节拍。数据集入口存在但下载需审批，作者没有在评测仓库内捆绑所有客户端权重与推理服务。本次只核对论文、文档与源码。

## 结论

离线潜力和严格实时能力需要分别验收；进度、成功率与基础设施失败也不能混为一项。

## 关联页面

- [具身评测基准纵深](../overview/hub-embodied-eval-benchmark.md)
- [Robot-Use Agent](../concepts/robot-use-agent.md)

## 参考来源

- [官方报告、固定代码及数据归档](../../sources/papers/ruabench.md)

## 推荐继续阅读

先读报告 §4–6 与附录 B，再看在线文档的 Timing & Metrics；复现时从单回合开始，不把 dry-run 当成功轨迹。
