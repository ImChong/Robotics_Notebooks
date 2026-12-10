---
type: entity
project_id: robolivemem
arxiv: "2611.30047"
project: https://robolivemem.github.io/
code: https://github.com/RoboLiveMem/RoboLiveMem
status: complete
updated: 2026-12-04
tags: [paper, benchmark, memory, manipulation]
summary: "RoboLiveMem 让同一组记忆任务在暂停和继续运行的世界中成对复测，区分推理延迟、观测过时与跟踪隐藏状态的记忆失效。"
original:
  - ../../sources/papers/robolivemem_arxiv_2611_30047.md
sources:
  - ../../sources/papers/robolivemem_arxiv_2611_30047.md
  - ../../sources/repos/robolivemem.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/manipulation.md
---

# RoboLiveMem：世界不等待时，机器人记忆解决了吗？ / Is Robot Memory Solved When the World Does Not Wait?

## 一句话定义

RoboLiveMem 是动态机器人记忆仿真基准：机器人思考时保持静止，其他人、机器人或机器仍可改变任务状态，最终动作必须适用于它真正执行时的状态。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLM | Vision-Language Model | 接收图像和指令、选择动作的模型 |
| LM-U | Live Memory Update | 更新对物体位置或身份的记忆 |
| LM-W | Live Memory Write | 写入只出现一次的事件或线索 |
| LM-T | Live Memory Time | 依据已经过去的世界时间决定后续动作 |

## 为什么重要

以三个相同杯子为例，目标杯可能在模型推理时被换走。机器人摄像头录到了换位过程，但如果这些帧只在下一次调用才送到模型，它仍可能按旧位置拿杯子。这与收到完整换位过程后仍追错杯子，是两种不同的故障。

## 核心原理

### 方法：同种子配对与执行前复核

- **P（隐藏、暂停）**：模型思考不耗费世界时间；**L（隐藏、持续）**：世界时钟计入决策耗时；**V（可见对照、持续）**：保持同一事件和时间表，但通过贴纸或开盖等让决定性状态可直接看出。固定时钟额外允许按统一耗时控制延迟变量。
- 扰动由场景与种子调度，不由机器人主动触发；事件、诱饵、无变动混排。动作时需要恢复隐藏的关键状态，拥有真值的脚本用于检查可解性。
- 把成功率差 P−L 拆成 P−V（执行：延迟与观测缺口）和 V−L（可见对照下的记忆差）。该解释限于有可见对照的任务；对一次性线索首次出现的任务，暂停未必是干净的基线。
- 执行前检查比较目标区域的较新帧与决策用帧。观测显著变化就取消命令，不消耗该次操作预算，并交新帧重新决策。复核能发现画面变化，不能凭空找回同形物体身份。

```mermaid
flowchart LR
  seed["同任务、初态、种子与事件表"] --> p["P：暂停 / 隐藏"]
  seed --> l["L：持续 / 隐藏"]
  seed --> v["V：持续 / 显示关键状态"]
  l --> check["执行前选择性复核"]
  v --> check
  p --> d["成对比较 P−L、P−V 与 V−L"]
  check --> d
```

## 评测与对比

| 论文口径 | 作者报告 | 不宜外推 |
|---|---|---|
| 16 个模型，29 类任务；BEHAVIOR-1K / MuJoCo / ManiSkill | 正文报告共 34,176 回合 | 三层各有不同接口、观测和预算，跨 harness 排名不能只归因于模型 |
| BEHAVIOR-1K 决定性状态改变回合，8 个 Claude/GPT 平均 | 暂停 97%，持续 50%；Opus 5.5 单项 100%→43.8% | 不是全部任务的总成功率；固定 2 秒时钟仍落后暂停基线至少 36 点 |
| 表 5，适用复核的 13 个真实感仿真场景 | 复核后五个受测模型隐藏条件约 88%–97%，Opus 5.5 61.5%→97.1% | 13 场景子集不能与上一行的 43.8% 直接相减 |
| 复核后，受控多次换位 | 9 个模型的可见对照比隐藏条件高 12.5–57.5 点 | 是仿真中的配对结果，不是真机跟踪能力 |

## 工程实践

从官方仓的二维 tabletop 协议小样开始，不需 GPU 或在线模型；再选相应三维层级的服务和模型。记录最后观测、事件结束与命令生效三个时间戳，另报取消后成功和仍因目标身份错误失败的比例。参考[具身智能体评测方法](../methods/embodied-agent-benchmarking.md)及[机器人操作任务](../tasks/manipulation.md)的试验拆分。

## 源码运行时序图

官方仓（`RoboLiveMem/RoboLiveMem @ 7c5f2e3`）通过 `robolivemem.serve` 启动环境协议服务，并由 `robolivemem.eval`（`run_job`）按任务与时钟条件闭环调用环境与 Agent：

```mermaid
sequenceDiagram
  participant E as robolivemem.eval (run_job)
  participant S as robolivemem.serve / 层级环境服务
  participant A as Agent
  E->>S: reset（任务、种子、条件、时钟）
  S-->>E: 返回观测
  loop 直到完成或达到上限
    E->>A: act(obs)
    A-->>E: 命令与可选声明延迟
    E->>S: act(command)
    S-->>E: 返回新观测或结束状态
  end
  E->>S: 读取 result
  E->>E: 写出回合 JSONL
```

## 局限与风险

所有环境均为仿真，其他行动者按脚本运行，真实感层的模拟人物没有分节手臂；公共模型服务负载会影响实测延迟。官方已发布三层服务与评测框架，但论文完整日志、视频及若干分析脚本尚未发布。这里没有复跑官方基准。

## 结论

先排除由观测过时造成的失败，再用配对可见条件追踪剩余记忆差，比用暂停态成绩或单看推理延迟更有诊断价值。

## 关联页面

- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)
- [机器人操作任务](../tasks/manipulation.md)
- [具身大模型评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [arXiv v1 全文核对](../../sources/papers/robolivemem_arxiv_2611_30047.md)
- [固定代码版本与开放范围](../../sources/repos/robolivemem.md)

## 推荐继续阅读

- [论文 §3 协议、§5 结果及附录](https://arxiv.org/html/2611.30047v1)
- [官方环境协议](https://github.com/RoboLiveMem/RoboLiveMem/blob/7c5f2e3d5e6ba073b4e574df7746ae1ef9603fd7/PROTOCOL.md)
