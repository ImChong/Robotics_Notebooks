---
type: entity
tags: [paper, robotics, agentic, harness, human-robot-interaction, galbot, tsinghua]
status: complete
updated: 2026-12-24
arxiv: "2612.30173"
project_id: astrabrain-agent-arxiv-2612-30173
summary: "AstraBrain-Agent 将即时交互与跨访客的持续职责拆成隔离的 S1/S2，以有界事件日志、可撤销输出租约和确定性技能契约保障时效、可审计与故障隔离。"
original:
  - ../../sources/papers/astrabrain_agent_arxiv_2612_30173.md
sources:
  - ../../sources/papers/astrabrain_agent_arxiv_2612_30173.md
related:
  - ./galbot-astrabrain.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-planning-feedback.md
  - ../methods/embodied-agent-benchmarking.md
---

# AstraBrain-Agent：面向并发人机交互与持续职责的实时机器人智能体

[论文](https://arxiv.org/abs/2612.30173) · [v1 全文](https://arxiv.org/pdf/2612.30173v1) · [ET1 官方产品页](https://galbot.com/et1/)

## 一句话定义

用相互故障隔离的交互与长期任务循环，将模型生成的提议经事件上下文、时效检查、输出授权与能力契约转为可取消、可验证的物理执行。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| S1 | System 1 | 即时多模态对话、安全停止及前台技能 |
| S2 | System 2 | 事件驱动的持续职责编排 |
| S0 | System 0 | 本体配置接口、底层实时控制及 I/O |
| OS | Operating System | 本文 Context OS 是有界事件上下文编译层 |
| RSS | Resident Set Size | 进程驻留内存 |
| RSI | Recursive Self-Improvement | 门控递归改进，论文列为以后扩展 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Wei Wang、Xinchen Yu、Junchen Zhu、Chunze Lin、Qing Luan、Li Yi |
| 机构 | 银河通用（Galbot）、清华大学（Tsinghua University） |
| 版本 | arXiv v1，2026-12-18，21 页 |
| 硬件及观察 | ET1 实物和 MuJoCo 仿真；RGB 与实时音频，评分可用仿真真值 |
| 开放状态 | 论文公开，未核实完整 Harness 源码、评测脚本与轨迹 |

## 为什么重要

迎宾和巡检不在每次用户询问后重置世界。交互过程中新的请求、拒绝或突发停止可能使旧计划失效。规划速度再快也不能代替确定性的过期检查；此前生成的“请继续购买”不应在客人已经下单时被播出。需区分模型完成推理、输出获准、实际播放开始及任务结果。

## 核心原理

1. **五项系统不变量。** I1 唯一物理输出的授权者；I2 拆分接收请求、生成响应、实际播放开始、确认完成四阶段；I3 单调时钟与观察游标阻断过期计划；I4 有界状态、丢弃和淘汰显式记为缺口；I5 前台交互和安全停止不依赖异步推理器在线。
2. **Context OS。** 追加的结构化事件日志 → 有序投影 → 一致不可变快照 → 无副作用选择器编译带内容摘要和来源的上下文。区分构造、尝试发送、传输结果、远端确认、请求时确实使用五种审计事实；不以本地“发送”推断远端接收。滑窗保护尚活跃任务，过载只可减载无状态高频流，部分损坏域独立隔离并重放；内容去重缩减静态重复说明。
3. **输出仲裁。** 安全优先，其次用户对话，再次主动角色输出。Output Arbiter 发放带 generation 的不可变租约，执行前复查。检测到用户语音时撤销主动角色租约；已有流须确认停止才开始另一条语音。输出回执分 completed/canceled/failed/unconfirmed，只有物理结束确认为 completed。窗口基于单调时钟；过期提议在推进读取游标前被拒绝。
4. **跨层接口。** S1 通过非阻塞工具转交长期请求给 S2；S2 按转交、场景变化、计时、能力完成等事件唤醒。Task Brief 在已确认的空闲轮次边界同步给 S1，Initiative Turn 向仲裁器申请主动回复，Atomic Capability 调确定性工具并返回结构化终态回执。问答旁路仅在 S2 等待明确答案时启用，watchdog 覆盖 S1 口头同意却漏掉取消请求的情况。
5. **角色约束。** Embodiment Profile 描述本体与传感器；Shared Capabilities 暴露通用能力；前台技能维护对话生命周期；声明式 Task Skill 保存领域指导、预算、互斥规则、权威事实和回归用例。允许的能力为 C_eff = C_body ∩ C_skill ∩ C_site，入场和真正执行前都复检。

## 流程总览

```mermaid
flowchart TD
  Obs["视觉与语音事件"] --> S1["S1 即时交互和安全停止"]
  Obs --> Log["Context OS 有界事件日志"]
  S1 -->|"非阻塞转交"| S2["S2 事件驱动职责 Reasoner"]
  Log --> Snap["不可变快照与上下文包"]
  Snap --> S2
  S2 -->|"Task Brief"| Idle["验证空闲对话边界"]
  Idle --> S1
  S2 -->|"Initiative Turn"| Arb["Output Arbiter 租约与时效"]
  S1 --> Arb
  Obs -->|"用户说话 撤销旧租约"| Arb
  S2 -->|"Atomic Capability"| Gate["能力范围交集与执行前检查"]
  Gate --> Body["本体能力与 S0 执行"]
  Arb -->|"复查租约后播放"| Body
  Body -->|"结构化结果与观测"| Log
```

## 源码运行时序图

不适用：本次公开材料给出架构与接口语义，但尚未核实对应 Harness 的可运行源代码、权重或机器人评测入口；上图是原文结构图，不代表代码级函数调用。

## 实验与评测

作者固定每个受控比较的基础模型（不同实验可选不同模型），S1 Qwen-Audio-3.1-Realtime-Plus，感知/旁路 Qwen3.6-Flash，S2 DeepSeek-V4.1-Flash 或预设脚本/像素试验中的 Qwen3.8-Max。

| 条件 | 原文结果 | 限制 |
|---|---|---|
| 开发主机 50,000 事件 | 构建 42.6→0.31 s，快照 p95 70.6→2.9 ms | 不是机器人动作推理 |
| Jetson Orin 8h 等效加速 423,531 事件 | RSS 712→68 MiB，磁盘 4.48→2.73GB，热身后斜率 84→1.1 MiB/h | 24h 约 86 MiB 是外推，不是实测 |
| Orin 2h 实时，105,878 事件 | 无丢失/缺口；120 个一分钟窗口中 captioner p95 均不超过 50ms | 仅该负载 |
| 实机 24 案例记录回放 | 1,096 感知调用；13 个举手案例中完整上下文无显式手势误检漏检，省略先前模型输出时 6–7 个误判 | 回放消融，非在线真机任务 SR |
| 路由两轮 | 普通问题 2/60 错转交；复杂新请求 2/26 漏转交；活跃角色跟进 14/18 召回 | 非统一三轴盲测 |
| ET1 全栈实时仿真，20 条配对话语 | S2 活跃/空闲语音结束至首声 p50 495/499ms、p90 1,140/1,508ms，配对差中位 −188ms，15/20 活跃更快 | 配对差不同于边际中位差；不是关节命令或电机频率 |
| 三组脚本指导消融 | 6/10→3/10、7/10→1/10、13/15→3/15 | 固定 Reasoner/能力，移除领域指导；完整迎宾指导组 21/25，无对应对照 |

## 与 ReAct 的比较协议

§6.4 固定三轴协议：主动社交（120 场景、至少 30 对最小差异对照；每场景三重复、每系统 360 次，F1 和静默合规）；持续职责（5 类，Macro TSR、pass3、事实获取）；并发扰动（暂停、取消、修改、观察年龄、冲突、耗时、token）。该协议对 ReAct 的盲测尚未完成。

## 结论

论文验证了持续角色型智能体的部分并发和审计机制，而不等价于完整系统的物理任务泛化或递归改进证明。

- 将“收到命令”“开始动作”“完成动作”设计为不同事件，不以模型回复替代完成确认。
- 保存 observation cursor、租约 generation、超时、上下文来源和中途取消的终态记录。
- 先用同一硬件模型、同一能力及相同观测下的前台响应和后台负载配对测试，再引入更多能力。
- 测强制停止、旧输出回收、推理后端故障和缺失记录时的系统可用性。
- VLA 操作、接触证据包和冻结权重的后续 Harness 更新须各自进行实证验证，不把路线图当结果。

## 工程实践

面向 SDK 的读法：工具契约至少明确时间戳/观察游标、可执行范围、所有权、终态回执；测量 observation age（物理作用发生时刻减观测采集时刻），不能只测单次模型调用。以状态变化后陡增的陈旧决策率、重复播报、取消漏转发来审查运行框架；本页不提供实际运行命令。

## 局限与风险

运动学行走与手臂交接测试在 MuJoCo，仍需物理本体的速度控制与灵巧操作执行器接入。密集多讲话人归属仍有限；看见人脸与听到话语是否属于同一人并非总能确定。论文未给出完整对照结果、统一真机成功率或源码。与 Galbot 已公开的 Humanoid-GPT/WBC 无法等同。

## 关联页面

- [银河通用 AstraBrain 模型族](./galbot-astrabrain.md)
- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [智能体规划与反馈](../methods/agent-planning-feedback.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [RSI 纵深：回归与验证锚](../../roadmap/depth-rsi.md)

## 参考来源

- [AstraBrain-Agent v1 原文全读记录](../../sources/papers/astrabrain_agent_arxiv_2612_30173.md)

## 推荐继续阅读

- [arXiv HTML，尤其 §3、§6](https://arxiv.org/html/2612.30173v1)
