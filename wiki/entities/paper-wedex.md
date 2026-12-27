---
type: entity
project_id: wedex
title: WEDex
arxiv: "2612.40532"
project: https://worldengine.ai/wedex/
code: https://github.com/worldEngineDev/WEDex-Harness
tags: [paper, dexterous-manipulation, bimanual, robotics, agent-harness, benchmark, real-robot]
status: complete
updated: 2026-12-26
summary: "WorldEngine 对7种通用前沿模型做33项双7DoF机械臂+20DoF灵巧手任务评估，4305有效真机试验及另1045推理设置试验；统一工具harness、阶段人审、消融和成本分析，最强满配置45.2%，代码MIT开放。"
original: ../../sources/papers/wedex_arxiv_2612_40532.md
sources:
  - ../../sources/papers/wedex_arxiv_2612_40532.md
  - ../../sources/repos/wedex-harness.md
  - ../../sources/sites/wedex.md
related:
  - ./paper-aurorua.md
  - ./wuji-robotics.md
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/bimanual-manipulation.md
---

# WEDex：通用智能体能否直接控制两只真实灵巧手？

## 一句话定义

WorldEngine 使用相同 tool-call harness 将七个多模态通用模型接入双臂双五指手，在真实硬件对33项任务进行阶段级人工评分，分析模型、工具抽象、校准、推理时间和完成声明的影响。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RUA | Robot-Use Agent | 通过工具使用机器人的智能体 |
| RGB-D | Color and Depth | 彩色与深度观测 |
| IK | Inverse Kinematics | 逆运动学 |
| TCP | Tool Center Point | 手或工具参考点 |
| CI | Confidence Interval | 统计置信区间 |
| VLA | Vision-Language-Action | 学习视觉语言到动作的策略 |

## 为什么重要

灵巧手操作不是机械臂抓取的简单替换。插入、柔性物和双手细粒度协同受限于接触反馈、空间校准与推理往返时延。WEDex让每个模型使用同样的工具和预算、由独立人审核验，能分辨“偶尔做成”“稳定完成”和“自己宣称完成”。

## 核心原理

```mermaid
flowchart TD
    R["双七关节臂、双二十关节手、三相机"] --> P["当前RGB、标定几何、状态与上次报告"]
    P --> L["通用模型API，无机器人微调"]
    L --> T["1至6工具调用，最多1次实际运动"]
    T --> G["整批schema验证和运动前检查"]
    G -->|拒绝| F["记录拒绝原因，不执行该运动"]
    G -->|可执行| M["底层运动控制、关节与手形工具"]
    M --> F
    F --> P
    L --> E["done / give_up / 超时 / 停机"]
    E --> H["人工逐步评分与独立最终成功"]
```

- Marvin M6-S CCS-696 双7关节臂，Wuji Hand 2 双20关节手带针织手套；头D455 RGB-D、腕RGB，640×480与1280×720。向模型提供RGB而非原始完整深度，由工具转换三维点/测量。
- 15工具：观察测量（scan_scene, measure_object, locate, recall, posture_sheet），臂运动（move_palm, move_both, set_arm_joints），手（set_hand_shape, close_hand, set_hand_joints, move_fingertip），记忆与结束（note, done, give_up）。
- 底层IK、关节极限、桌面、相互碰撞、workspace和轨迹跟踪检查与对象深度建议不同；遮挡空间属于未知而非安全。控制器须具备独立安全限制和急停，harness文本检查不能替代硬件保护。
- 每3决策重建上下文保留文本日志与2000字符memo，旧图像通过recall恢复，模型旧内部推理状态不跨段，无跨试验记忆。

## 工程实践：真实代码与复现边界

```mermaid
sequenceDiagram
    participant E as loop.Episode
    participant B as Backend
    participant C as EpisodeContext
    participant P as Provider
    participant A as Executor
    E->>B: snapshot and camera contract
    E->>C: observe and begin or advance
    E->>P: complete with current context
    P-->>E: tool calls
    E->>E: validate whole batch
    E->>A: run calls in order
    A->>B: checked low-level motion or perception
    B-->>A: actual measured response
    A-->>E: tool results, trace
    E->>C: record and rotate each three decisions
    Note over E,B: Motion refusal skips remaining calls
```

实际 [MIT仓库](https://github.com/worldEngineDev/WEDex-Harness/tree/e3291b7e418788849176f5ae981e43bd624fcba2) v0.1.0；默认preset40min、无限决策、连续3次invalid结束、6请求尝试、独立10分钟API故障预算。源码PostureLibrary从18定义排除隐藏且只供gripper的pinch_pad，多指实际17（全18共524双侧关键帧）；README部分描述18，不等同多指可见18。任务JSON实际33/19核心/139步骤。默认joint mode 15工具，Cartesian mode13；键盘MuJoCo scripted demo不需API，模型模式才需付费API，且不是33项真机复现。真机须自备adapter、驱动、传感器与急停。原schema校验及人审计分函数9/9合成CPU检查通过；未接机器人、运行模型或加载大规模数据。

## 评测与结果

| 模型 | 满配置成功率 / 步骤率 | 至少1次 / 10次均成功任务 | 列表价成本每次 / 每成功 |
|---|---:|---:|---:|
| GPT-6.3 Astra | 45.2% / 61.5% | 22 / 5 | $25.09 / $55.57 |
| GPT-6.2 Astra | 35.5% / 49.9% | 21 / 3 | $17.11 / $48.27 |
| GPT-6.2 Sol | 20.3% / 39.5% | 14 / 1 | $6.24 / $30.74 |
| Claude Fable 5.2 | 17.9% / 32.9% | 12 / 2 | $7.04 / $39.37 |
| Gemini 4 Neon | 15.5% / 33.5% | 11 / 1 | $3.85 / $24.94 |
| Claude Opus 5.5 | 9.1% / 20.6% | 9 / 1 | $3.51 / $38.58 |
| Gemini 4 Carbon | 4.8% / 18.3% | 3 / 1 | $3.94 / $81.23 |

7×33×10=2310满配置，19核心×7模型×5次×3消融=1995；合计4305有效人审试验，另1045推理强度实验。每40min，2870小时为时间预算而非机械臂实际运动时间。无红球任务所有模型正确拒绝，贡献一个10/10；24项至少成功一次、9项无完整成功。Astra两代相差9.7pp但Holm校正p=.200，步骤率差11.6pp p=.003。

### 三消融（仅19核心任务、任务等权）

| 条件 | 总试验 / 成功 | 变化及95%CI |
|---|---:|---|
| Full | 1330 / 384 (28.9%) | 基准 |
| 去手形 | 665 / 147 (22.1%) | −6.8pp [−12.9,−1.9] |
| 去深度保留标定 | 665 / 207 (31.1%) | +2.3pp [−2.7,+6.8] |
| 去深度和标定 | 665 / 120 (18.0%) | −10.8pp [−16.6,−5.6] |

校准单独对比−13.1pp (p=.001)；无深度仍可三角测量与平面交点，且节省场景计算，不能说深度没有价值。Astra6.3去手形 +10pp（单独CI跨零），其他六平均−9.6pp，交互显著 p=.016。两阶段bootstrap+按任务paired sign-flip+Holm控制多比较。

### 难点、可靠性和延迟

- 965/2240（去掉红球题）无任何步骤；1821失败中979没完成第一步；已完成第一步却后续失败838中358卡在插接或工具作用。
- 在先决条件达标且剩余时间充足步骤上拟合Rasch，抓起58.3%、放置53.6%、插入18.2%、双手16.9%、柔性11.9%。这是难度调整条件估计，不是全任务成功率。
- 至少一次与所有重复成功两种指标不可互换：附D用组合分母无偏估计，最强pass@10=22/33、pass^10=5/33。
- 459次done有64次实际失败，Astra6.3 7/139，Opus14/33，Neon1/37，Carbon仅4次宣告done。24次真成功未宣告done，不能用模型自述替代独立评分。
- Astra6.3平均67.4决策，6.2 47.3，回复中位7.8/10s、拒绝5.4/14%、每100请求完成步骤6.40/6.45，相比6.2改善主要由更多决策，非每步更有效；若缩到30min，6.3仅28.8%。高推理有时占据执行时间：Fable低/高/max 9.5/25.3/9.5%，Neon低27.4→xhigh8.4%，Astra6.2 high 52.6%、max45.3%。列表价仅试验日期API成本、含失败，非实时价格或机器人总成本。

## 对比与选型

| 路线 | 优势 | 代价 |
|---|---|---|
| WEDex 通用模型工具调用 | 不需机器人后训练，显式工具协议、可解释拒绝与阶段诊断 | 秒级到分钟级决策、细接触反馈不足 |
| AuroRUA 反思微调 | 通过轨迹反思与工具学习强化机器人使用 | 需要训练数据与模型资源，评测本体不同 |
| 学习型 VLA | 端到端连续控制、可通过策略训练适配细接触 | 依赖任务/本体数据和独立闭环安全验证 |

## 结论

真正瓶颈不只是推理能力，而是在正确物理坐标系内，快速发出动作、感知接触、尝试失败恢复并独立判断完成。高层推理与低层实时反馈分开，以重复真机成功、人工或传感器判据验收。

## 局限与风险

单种双臂灵巧手、相机、固定harness与40min预算；每任务模型10次、消融5次，单任务差异不宜过度解释；评委人工打分有主观性；API成本非实时。完整物理站驱动及全体原始日志/全量录像尚未独立获得；公开键盘demo、任务rubric及图表不是大规模复现实验。独立硬件安全检查不可省略。

## 关联页面

- [AuroRUA](paper-aurorua.md) — 反思微调与工具任务代理对比。
- [Wuji Robotics](wuji-robotics.md) — 多指执行本体。
- [Robot Agent Harness](../methods/robot-agent-harness.md) — 状态、工具与独立安全边界。
- [Embodied Agent Benchmarking](../methods/embodied-agent-benchmarking.md) — 重复试验、任务等权及人审。
- 真机灵巧任务可按阶段表现、整任务成功率和成本选取指标。 [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)
- [Bimanual Manipulation](../tasks/bimanual-manipulation.md) — 双臂多指联动。

## 参考来源

- [论文完整精读](../../sources/papers/wedex_arxiv_2612_40532.md)
- [官方仓及实际接口核对](../../sources/repos/wedex-harness.md)
- [榜单与分析](../../sources/sites/wedex.md)

## 推荐继续阅读

- [原始技术报告](https://arxiv.org/abs/2612.40532)
- [官方交互榜单](https://worldengine.ai/wedex/)
- [开源实现](https://github.com/worldEngineDev/WEDex-Harness)
