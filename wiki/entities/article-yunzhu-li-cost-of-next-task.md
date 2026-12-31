---
type: entity
project_id: yunzhu-li-cost-of-next-task
project: https://x.com/i/article/2138314391401676801
status: complete
updated: 2026-12-31
tags: [robot-learning, evaluation, sim2real, agentic-robotics, imitation-learning, deployment]
summary: "Yunzhu Li 年终观点：机器人进步需衡量下一项任务达到固定成功率、真实吞吐与无干预交付门槛的时间、人力、算力和复用成本，而非只比较固定示范数下的成功率。"
original:
  - ../../sources/blogs/yunzhu-li-cost-of-the-next-task-20261230.md
sources:
  - ../../sources/blogs/yunzhu-li-cost-of-the-next-task-20261230.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/robot-agent-harness.md
  - ../methods/sim2real-transfer-workflow.md
---

# The Cost of the Next Task · 下一项机器人任务的成本

> [作者原帖](https://x.com/YunzhuLiYZ/status/2138344428666499232) · [全文文章](https://x.com/i/article/2138314391401676801) · [一手材料归档](../../sources/blogs/yunzhu-li-cost-of-the-next-task-20261230.md)

## 一句话定义

2026 年 12 月 30 日 Yunzhu Li 提议用 **time and effort to skill（达到技能交付阈值所需时间和投入）** 衡量机器人学习：在相同本体、预算和作业要求下，问下一个未见任务怎样最快且可靠地达到目标，而不是直接把单次演示成功或固定数据规模的排行榜当成生产可用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| WAM | World-Action Model | 世界与动作预测模型 |
| DAgger | Dataset Aggregation | 收集策略实际访问状态下的专家纠正 |
| R2S2R | Real-to-Sim-to-Real | 真机校准、仿真学习、真机再验证 |
| KPI | Key Performance Indicator | 工位质量与吞吐目标 |

## 为什么重要

论文常固定示范量或训练预算看成功率，工厂却固定交付门槛再求成本。换主板、机型或者模型升级之后，旧工序的适配工作能复用多少，比一次仿真实验的高分更能反映工程收益。作者举 99.5% 合格工件且达到人工节拍为说明性目标，并非所有机器人任务的通用标准。

## 核心原理与流程总览

| 路线 | 主要价值 | 需要计入的真实成本 |
| --- | --- | --- |
| VLA/WAM + DAgger | 大模型先验、在策略真实访问状态纠偏 | 示范及纠正、遥操作工时、后训练、部署调参 |
| Agent 写代码或直接闭环控制 | 主动探索接口、编写可重复程序、临场诊断 | LLM 推理 token、验证、修补和独立验收；低推理时延不等于廉价研发 |
| Real2Sim2Real | 稀有失败状态重置与参数扰动，扩大有效覆盖 | 资产建模、接触和动态校准、独立真机交叉验证 |
| 混合 | 以失败阶段决定数据、程序和训练资源 | 审计人力、跨模块集成、等待、回滚与换任务复用 |

```mermaid
flowchart TD
    A["新任务：固定质量、节拍、安全、预算"] --> B["同一本体与场景分布的基线"]
    B --> C{"失败类型"}
    C --> D["示范与策略访问状态纠正"]
    C --> E["代码 Agent 主动探索与验证"]
    C --> F["校准数字孪生并重置稀有失败"]
    D --> G["冻结版本、独立真机验收"]
    E --> G
    F --> G
    G -->|未达要求| C
    G -->|达标| H["记录时间、人时、计算、接管与合格产出"]
    H --> I["下一任务复用并重新验证"]
```

图为作者观点的工程化归纳，不是论文中的真实程序调用图。

## 工程实践与定量例子

- **稀有失败采集。** 一项装配瑕疵若平均每 200 件一次，稳定独立采样下 10 个事件的期待样本量为 2,000 件。应报告实际事件分布与不确定性；同一批次相关故障未必遵循独立假设。数字孪生可在失败前重置，但仿真是否能复制真实失败原因需另验。
- **开发成本 ≠ 控制周期。** 作者引用 Pixel Code Policy，每任务 50 条示范、每次策略调用低于 19 ms CPU；13 项 ALOHA 任务所选程序平均生成 3.8 小时和 112M token（作者文章注 [2]）。这两类时间指标不能相加为推理延迟，也不应省略开发期。
- **配对迁移**：训练/编程预算冻结，使用新工件、工位、不同班次作为留出条件；在相同成功定义下统计所有尝试，包括重新启动、人工救援、失败恢复与停机。合格产出率 = 合格件数 / 整班墙钟小时。
- **阈值验收**：若独立伯努利条件下观察到 n 次零失败，单侧 95% 精确成功率下界为 0.05^(1/n)；要证明下界至少 99.5%，需要至少 598 次独立成功（编辑者计算，不是原文数字）。不能把一次长视频、一次零失败运行或相似试次当成独立 598 次。
- **成本账本**：记录首达目标的墙钟时长、人工时、真实示范/纠正次数、GPU 时、LLM 用量、设备占用和风险；未达标记为未达/删失，不能只比较成功路线。换任务后测复用比例与重新校准成本。

## 局限

年终观点没有提供统一评测 harness、开源权重或生产通用实证；引用外部 GEN、Pixel Code Policy、World Labs 等案例属于各自的实验，不能外推所有部署。文中 99.5% 与工作站的故事是说明性目标；生产场景还受节拍、质量抽检、安全、容量和停机影响。没有全套可运行源码，源码运行时序图不适用。

## 关联页面

- [具身智能体评测](../methods/embodied-agent-benchmarking.md)：固定成功与预算、配对留出、进度和恢复统计。
- 在统一成功率、真实吞吐和干预门槛下，比较达到验收的时间和人力成本。[具身评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)
- [机器人智能体执行框架](../methods/robot-agent-harness.md)：接口契约、真实状态反馈与可取消执行。
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：物理校准与独立真机验证。
- [具身测评纵深](../../roadmap/depth-embodied-eval.md)：从能力分数转向可部署的验收。

## 参考来源

- [作者原文与出处归档](../../sources/blogs/yunzhu-li-cost-of-the-next-task-20261230.md)

## 推荐继续阅读

- [DAgger](https://proceedings.mlr.press/v15/ross11a.html) · [Pixel Code Policy](https://jianghanxiao.github.io/pixel-code-policy/) · [World Labs Real-to-Sim-to-Real](https://worldlabs.ai/blog/real-to-sim-to-real)（独立工作，另行阅读完整实验条件）。
