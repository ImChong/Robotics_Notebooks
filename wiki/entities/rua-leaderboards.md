---
type: entity
project_id: rua-leaderboards
project: https://leaderboard.ieai.cc/
code: https://github.com/Littleor/RUA-Leaderboards
repository_owner: Littleor
tags: [benchmark, evaluation, robot-use-agent, real-time, repo]
status: complete
updated: 2026-12-29
summary: "用逐样本二值成绩、代理轨迹和3D回放记录不同机器人智能体及其 Harness，把暂停世界和实时动态赛道分开。"
original:
  - ../../sources/repos/rua-leaderboards.md
  - ../../sources/sites/rua-leaderboards.md
sources:
  - ../../sources/repos/rua-leaderboards.md
  - ../../sources/sites/rua-leaderboards.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/robot-agent-harness.md
  - ./paper-ruabench.md
  - ./robodojo.md
---
# RUA Leaderboards：逐样本机器人使用智能体榜单

## 一句话定义

把各机器人使用智能体及其执行框架在固定测试样本上的成败、逐轮工具调用和仿真状态关联起来，允许查看具体失败原因，而不仅是最后的一个成功率。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RUA | Robot-Use Agent | 基于视觉语言模型和机器人执行接口闭环决策 |
| SR | Success Rate | 通过仿真任务检查器的样本占比 |
| MCP | Model Context Protocol | 一类代理调用外部工具的接口 |
| USD | Universal Scene Description | 仿真场景描述，可配合录制状态回放 |
| NPZ | NumPy zipped archive | 保存状态数组的压缩格式 |

## 为什么重要

同一套测试中的平均成绩能掩盖具体难例；逐样本记录可以选定论文使用的初态子集、找两策略的互补错误。更重要的是明确运行时条件：慢推理在暂停世界评测中受到保护，动态场景中却会错过物体位置。该榜单为社区提交的结果及其 Harness，不能将不同预算、训练覆盖和 GPU 的成绩当作受控模型消融。

## 核心机制

```mermaid
flowchart LR
  A["固定基准任务及初态"] --> B["模型与 Harness 闭环执行"]
  B --> C["仿真检查器判定与逐步录制"]
  C --> D["results.jsonl 与 traces / states"]
  D --> E["check.py 完整性校验"]
  E --> F["逐样本 CSV 与提交元数据"]
  D --> G["数据集回放资源"]
  F --> H["分榜及成对差异"]
  G --> H
```

- LIBERO：40 任务 × 50 初态 = 2,000 样本。
- RoboDojo：42 任务 × 50 布局 = 2,100 样本（12 个泛化任务各 25 标准 + 25 随机布局，共 54 配置）。本榜总成功率包含 Open；RoboDojo 自有报告的平均口径排除 Open，并同时提供过程分，不可直接混用。
- RoboLab-120：120 任务 × 10 回合 = 1,200 样本；不足全量的预览单独标注。
- RoboDojo Real-time：上述 RoboDojo 中 5 个有独立运动物体/第二臂的任务 × 50 布局 = 250 样本；与完整 42 任务静态分榜、独立 [RUABench](./paper-ruabench.md) 均不是同一测试。

## 实时赛道：时间与状态

官方 [realtime.py](https://github.com/Littleor/RUA-Leaderboards/blob/043a582e2423024e46cd400d07c3b8bde63745de/submission/robodojo-realtime/realtime.py) 包装 RoboDojo 的动作接口。观测时暂停环境，测量模型或耗时工具等待，随后在回传动作之前按每秒 25 控制步推进对应仿真时长，向上取整、保持上一控制命令。首次等待维持复位关节/夹爪状态。等待期间可能完成或失败，过期回复不执行。等待步记录到 waiting 掩码但**不消耗代理动作步预算**；这是用测得延迟补进仿真时间，不等于实际异步真机闭环。例：0.81 s 计 21 步，1.8 s 计 45 步（单次等待示例，不将中位数当每次延迟）。检查器可验证等待标记与记录一致，但无法独立证明报告的真实墙钟延迟。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant H as Agent Harness
  participant R as Realtime.wait 与 spend
  participant M as 模型或工具
  participant E as RoboDojo take_action_batch
  participant S as Recorder
  participant K as check.py
  H->>R: 获取观测后进入等待计时
  R->>M: 调用模型或工具
  M-->>R: 返回结果
  R->>E: 25 Hz 推进等待步并保持旧命令
  E-->>S: 逐步记录 waiting 与状态
  H->>R: 未终止则执行新动作
  R->>E: 转发实际动作
  E-->>S: 记录非等待动作步
  S-->>H: 写入 NPZ 与 USD 场景
  H->>K: 逐样本结果 轨迹 状态 元数据
  K-->>H: 格式和全套样本检查通过才输出 CSV
```

公开入口为 `check.py`、`submission/robodojo/recorder.py` 与 `submission/robodojo-realtime/realtime.py`；该图表示作者提供的调用路径，并非站点前端渲染源码。一般赛道使用各自 recorder，不执行等待推进。

## 榜单快照与复核

固定仓库 043a582e（2026-12-29 核对），以下为社区提交数据的复算，不是重跑策略：

| 分榜 | 代理 | 成功数 / 样本数 | SR |
|---|---|---:|---:|
| LIBERO | SPAR-9B-RL-LIBERO-Fast | 1978/2000 | 98.9% |
| LIBERO | Native-RUA-9B | 1895/2000 | 94.8% |
| RoboDojo | Native-RUA-9B | 983/2100 | 46.8% |
| RoboDojo | PyRUA-Coder-1.0 | 700/2100 | 33.3% |
| RoboLab-120 | PyRUA-Coder-1.0 | 771/1200 | 64.3% |
| RoboDojo Real-time | Native-RUA-9B | 93/250 | 37.2% |
| RoboDojo Real-time | SPAR-9B-RL-RoboDojo | 1/250 | 0.4% |

LIBERO 两代理样本交集复核：双方成功 1878，仅 SPAR 成功 100，仅 Native 成功 17，双方失败 5。该配对表可定位分歧案例，但模型和 Harness 不同不推出训练方式的因果效果。实时栏中两代理硬件、模型服务与观测不同：Native 记录为四张 RTX 5090、单并行回合，中位每轮 0.81 秒；SPAR 为单张 A100 80GB、单回合，中位 1.8 秒，渲染能力也有差别；不直接把成功差异归因于模型参数或推理算法。仓库公开 25 份逐样本 CSV 本地核对全部样本数、唯一性和二值字段；运行三个双样本官方示例的检查器均拒绝不完整提交，符合规则。另以模拟环境对象检查 Realtime 的等待推进与动作计数分离，7 项断言通过。未执行完整仿真、模型推理或真实硬件。

## 工程实践

- 先冻结基准版本、布局、视觉与本体输入、工具权限及动作/推理预算；上报权重训练是否覆盖评测初态。
- 逐样本记录结果、过程分、动作步、轨迹和状态；记录各工具时间、硬件及软件版本；分离同样本成绩与整体榜单快照。
- 对实时分榜，重新运行并录制等待状态，不可将延迟强行加到旧暂停世界回放。
- 仿真崩溃、布局不稳定和模型失败的处理随分榜不同。严格按各指南使用替补，普通失败不能挑最好结果。

## 局限与风险

榜单托管独立运行与社区提交，并非完全统一 Harness 的复现；个别论文转录条目无 CSV、一些预览并非完整测评。公开源码 Apache-2.0 许可不自动覆盖外部模型、回放数据或仿真资产。站点结果持续变化，本次仅核对固定快照；没有验证浏览器渲染、仿真物理、实际部署或每份回放的完整性。官方称需核对状态与分数，但本地结构检查和 CSV 复算不能证明每个提交的物理真实性。

## 结论

把这类榜单当作可追溯的测试证据索引，而不是直接挑选最高成功率的部署依据；实时版本同时呈现智能体延迟及物理变化，是检查观测过期和时钟契约的有效参考。

## 关联页面

- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 比较榜单前，核对任务分母、执行预算和计分层级。
- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [RUABench 实时动态操纵基准](./paper-ruabench.md)
- [RoboDojo](./robodojo.md)
- [智能体机器人纵深路线 Stage 5](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [固定源码与复算记录](../../sources/repos/rua-leaderboards.md)
- [官方网站及分榜入口](../../sources/sites/rua-leaderboards.md)
- [官方通用提交规则](https://github.com/Littleor/RUA-Leaderboards/blob/043a582e2423024e46cd400d07c3b8bde63745de/SUBMIT.md)
- [官方实时提交规则](https://github.com/Littleor/RUA-Leaderboards/blob/043a582e2423024e46cd400d07c3b8bde63745de/submission/robodojo-realtime/SUBMIT.md)

## 推荐继续阅读

[在线榜单](https://leaderboard.ieai.cc/) → [实时分榜](https://leaderboard.ieai.cc/robodojo-realtime/)；看分数前读官方提交规则和具体代理的运行备注。
