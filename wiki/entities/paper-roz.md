---
type: entity
project_id: roz
title: "Roz: An Open-Source Robot-Use Agent"
code: https://github.com/AlvinAi96/Roz
paper_url: https://github.com/AlvinAi96/Roz/blob/main/docs/assets/roz-paper.pdf
tags: [paper, robot-use-agent, code-as-policies, manipulation, simulation, benchmark, open-source]
status: complete
updated: 2027-01-01
summary: "Roz 将 GPT-6.3 Astra 的可选规划、单工具、只读批量查询和受限 Python 程序放入统一操作执行器，隔离原生评分与任务级先验，四基准 134 次仿真评估。"
original:
  - ../../sources/papers/roz-open-source-robot-use-agent.md
sources:
  - ../../sources/papers/roz-open-source-robot-use-agent.md
  - ../../sources/repos/roz.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-tool-use-interface.md
  - ./paper-pai-2209-07753-codeaspolicies.md
  - ./paper-openrua.md
  - ./paper-worldrua.md
  - ./robodojo.md
  - ./robotwin.md
  - ./behavior-1k.md
  - ./libero-benchmark.md
---

# Roz｜不向决策层暴露仿真评分的机器人使用智能体

[官方论文](https://github.com/AlvinAi96/Roz/blob/main/docs/assets/roz-paper.pdf) · [代码](https://github.com/AlvinAi96/Roz) · [评测与录像](https://github.com/AlvinAi96/Roz/tree/main/docs/benchmarks)

## 一句话定义

Roz（Hongfeng Ai，独立研究者）用 RUA 通过受限程序与获准的工具执行机器人任务，以新观测和真实可测的信息指导反馈闭环，并令仿真裁判独立评分。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RUA | Robot-Use Agent | 用观测选择下一步机器人行为 |
| CaP | Code as Policies | 将程序作为策略，组合感知与控制 |
| RGB-D | Red Green Blue and Depth | 彩色及深度观测 |
| IK | Inverse Kinematics | 由末端目标求解关节配置 |
| VLA | Vision-Language-Action | 可选的动作模型，默认评测未启用 |
| SR | Success Rate | 成功率 |

## 为什么重要

如果智能体可以查询仿真器内部的物体位姿、抓牢标志或任务完成标志，评测的高成功率可能来自信息捷径而不是物理感知与规划。Roz 将工具与决策层的输入约束到实际机器人原则上可提供的传感器、标定和反馈，并把结果裁判隔开。它是可核查的工程方案，不等于已证明能够迁移到真机。

## 核心原理

作者另报告针对 LIBERO-PRO 的 987 次外层回执与 567 张图像进行了信息边界审查；完整原始日志未公开，本次不能独立复核这些记录。

**统一请求及有界执行。** 模型可选 `plan`（仅记录目标）、`observe`、`tool`、`batch`（最多六项已登记的只读查询）、`execute`（最多六次工具调用）、`finish`。批量查询是顺序执行，不等于并行加速；程序可使用以前的数值结果，需看图判断时返回模型。任务请求、内部操作和物理步的限额分别检查，拒绝一次请求也消耗外层请求数。受限解释器运行于单独子进程，不开放任意 import/属性访问，逐次 call 由宿主校验权限、数值及时间限额。执行失败或部分完成可提前停止程序；此设计不等于完整进程沙箱安全证明。

**信息来自哪里。**

| 决策 | 允许 | 不允许 |
|---|---|---|
| 目标定位 | 本轮图像、指令、可见区域或多视角对应点 | 内部物体 ID、隐藏几何和真值位姿 |
| 运动规划 | 可见深度、标定、关节读数、机器人几何 | 完整仿真场景与隐藏碰撞答案 |
| 抓住与否 | 夹爪实测、图像中随动、试提 | 原生接触/抓取标志 |
| 何时结束 | 可见结果、反馈、预算 | 奖励、原生 success flag 或成功触发提前停机 |
| 策略选择 | 通用及本体级技能说明、本轮观测 | 指定任务解法、演示轨迹、预写抓取点 |

LIBERO 使用 SAM 3 可见区域和 PyRoki；RoboDojo RGB-only 时用多视角点定位；BEHAVIOR 的底盘里程由指令速度估计，未用仿真坐标纠偏。独立裁判可以使用隐藏状态；其结果不反馈给策略。物理 checkpoint 属于宿主，恢复时继承剩余预算；诊断变体不覆盖正式成绩，柔性物体重放并非严格还原。

### 流程总览

```mermaid
flowchart TD
  Task["指令、传感器、标定"] --> Sag["GPT-6.3 Astra / 通用及本体 Skill"]
  Sag --> Req["observe / plan / tool / batch / execute / finish"]
  Req --> Gate["Policy 校验权限、预算、首帧"]
  Gate --> Op["Operations 逐项操作 / 受限解释器"]
  Op --> Robot["本体适配与传感器控制"]
  Robot --> Pub["公开回执和允许的图像"]
  Pub --> Sag
  Robot -.-> Record["日志、动作与宿主私有 checkpoint"]
  Record -.-> Judge["独立仿真裁判和离线回放"]
  Req -->|"finish 或预算用尽"| Judge
```

## 源码运行时序图

下图依据 `scripts/behavior/episode.py:policy`、`Policy.run/handle`、`Interface.dispatch`、`Operations.execute/invoke` 与 `program.run` 核实；各基准专有运动控制不完全相同。

```mermaid
sequenceDiagram
  participant Host as episode.py
  participant P as Policy
  participant C as ProductClient
  participant M as Model
  participant I as Interface
  participant O as Operations
  participant R as Restricted child
  participant B as Bridge handler
  Host->>P: session.run instruction
  P->>C: run with initial observation and handler
  C->>M: current sensor evidence and schema
  M->>P: robot command via client
  P->>I: validate command and dispatch
  I->>O: execute
  alt restricted execute
    O->>R: run program
    loop at most six tool calls
      R->>O: call operation
      O->>B: check and invoke
      B-->>O: public result, private record kept offline
      O-->>R: public JSON only
    end
    R-->>O: result
  else direct or read-only batch
    O->>B: validated operation(s)
    B-->>O: allowed feedback
  end
  O-->>P: response
  P-->>M: feedback through client
  P-->>Host: final policy result
  Host->>Host: separate witness scoring and archival
```

## 实验与评测

全部 134 个有效回合采用 GPT-6.3 Astra medium，首个有效终局；作者本地仿真结果，非真机。耗时含失败、环境、推理等待及执行。

| 评测条件 | 环境原判 | 人工复核后 | 平均耗时 | 平均总 token | 估算费用 |
|---|---:|---:|---:|---:|---:|
| LIBERO-PRO base，40 题各一次固定初态 | 36/40（90.0%） | 38/40 | 272.5 s | 674,758 | $0.505 |
| RoboTwin Clean，50 题各一次 | 36/50（72.0%） | 44/50 | 154.2 s | 276,040 | $0.262 |
| RoboDojo 34 题，seed 0 / layout 0 | 28/34（82.4%） | 30/34 | 571.8 s | 2,353,486 | $1.561 |
| BEHAVIOR 两个 pickup 子任务，各实例 1–5 | 10/10（100%） | 10/10 | 395.7 s | 354,046 | $0.357 |

LIBERO 的 Spatial/Object/Goal 各 10/10，Long 6/10；RoboDojo 四类别等权为 84.38%（原判，表 4），不能和 34 题等权直接混用。RoboDojo 部分布局开发时使用过，不是留出榜单成绩。BEHAVIOR 成功只要求夹持目标并相对初始高度升 ≥5 mm 至少一控制步，不含丢垃圾或操作收音机完整目标；也不是 BEHAVIOR Humanoid 基准。

复核仅对 24 个原判失败逐题观看：12 被接纳，另 12 仍失败；110 原判通过未人工复核，不能估计假阳性或据此宣称更高总体准确率。重算 PDF 134 行结果得 110/134 原判、122/134 复核后；不合并成单个跨基准排行榜分数。总 token 124,351,284（96.6% 缓存输入）；模型估价 $89.97，非账单，全程约 11.67 小时；单个录像不含模型等待。

## 结论

Roz 的主要价值是将信息隔离、统一操作执行和独立评估落实为可读的实际系统，而不是仅追求单一成功率。

- 对比其他 RUA 固定模型、任务、种子、可用信息和预算，禁止直接把不同评分规则/模型的差异归因于 Harness。
- 在修改工具时，对照仅改变隐藏真值和评分的反事实测试；检查最终动作、预算和终止时机是否相同。
- 既测成功率，也测失败恢复、原判与人工复核偏差、请求次数和墙钟耗时。
- 在物理部署前，独立检验传感器误差、标定漂移、未知障碍、接触和实时安全边界。

## 工程实践

官方包版本 1.1.0（MIT）；实测代码版本 LIBERO-PRO 为 7e4402d、其他三套为 c198b64；本次检出 bd1c137。离线核验：默认清单 174 条，取 BEHAVIOR 前 10 后 134 条，SHA-256 与报告一致；59 个无 socket 的指定 Python 测试通过（另外 2 个方法因本地 socket 受限出现 3 个错误），17 个 Web 测试通过。未运行在线模型或 GPU rollout。

RTX 4090 的作者单题显存峰值分别 7.1/8.9/10.1/13.5 GiB，建议预留 16/16/16/24 GiB，并非最小门槛。用户 8GB RTX 3070 优先离线测试或报告清单；实际仿真需单独核对 GPU、依赖和显存，不能把 7.1 GiB 的作者测量当保证。默认在线模型不占本地 GPU 显存，但需要访问权限与额度。建议先用官方 CPU 示例验证执行完成与物理任务成功的区别，再到仿真做信息边界对照，保持低层控制与高层请求独立。

## 与其他工作对比

比较 Roz 在不同基准上的结果时，LIBERO-PRO 的固定初态题要求完成完整操纵目标，本文 BEHAVIOR 回合的目标限于夹持并抬升。对照其他机器人使用智能体时应先对齐任务覆盖、终止条件和评分来源，再分别报告环境原判和人工复核。

## 局限与风险

当前作者仅仿真、小样本和有限初态，无真机、不提供完整原始私有复现包；不可宣称整个系统的绝对非特权属性已得到本次全面证明。作者报告的公开工具与测试验证了若干边界，未审计全部数据通路。本次只核查文档、源码、表格与选定测试；禁止把录像或独立终局评分当成在线执行代理的可见反馈。源码 MIT 不转移基础模型、服务、第三方许可。

## 关联页面

- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 按任务范围、观测边界和判分协议阅读代理成绩。
- [RUA](../concepts/robot-use-agent.md)、[Robot Agent Harness](../methods/robot-agent-harness.md)、[Agent Tool-use Interface](../methods/agent-tool-use-interface.md)：模型决策及工具权限与执行层分工。
- [Code as Policies](./paper-pai-2209-07753-codeaspolicies.md)、[OpenRUA](./paper-openrua.md)、[WorldRUA](./paper-worldrua.md)：代码策略与工具型代理的相关实现，评测协议需对齐。
- [LIBERO](./libero-benchmark.md)、[RoboTwin](./robotwin.md)、[RoboDojo](./robodojo.md)、[BEHAVIOR-1K](./behavior-1k.md)：具体任务和判分边界。
- [Agentic Robotics 纵深 Stage 2A](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [Roz 论文全文核验](../../sources/papers/roz-open-source-robot-use-agent.md)
- [官方源码与离线测试归档](../../sources/repos/roz.md)

## 推荐继续阅读

- [信息边界检查](https://github.com/AlvinAi96/Roz/blob/main/docs/development/information-access.md)
- [评测报告与费用口径](https://github.com/AlvinAi96/Roz/blob/main/docs/benchmarks/README.md)
