---
type: entity
project_id: x-harness-robot-use-agents
arxiv: "2611.34778"
project: https://google-research.github.io/x-as-policies/
code: https://github.com/google-research/x-as-policies
tags: [paper, robotics, agentic, manipulation, vla, google]
status: complete
updated: 2026-12-03
summary: "通过 8 个仿真基准和 7 项控制研究比较机器人执行框架设计；X-Harness 冻结模型权重，演化闭环代码，并只在必要时触发多轮恢复。"
original:
  - ../../sources/papers/x_harness_arxiv_2611_34778.md
sources:
  - ../../sources/papers/x_harness_arxiv_2611_34778.md
  - ../../sources/sites/x_harness.md
  - ../../sources/repos/x_as_policies.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agentic-manipulation-policies.md
  - ../methods/embodied-agent-benchmarking.md
  - ./paper-solve-sparse-keyposes.md
---

# X-Harness：机器人智能体执行框架的大规模设计研究 / Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents

## 一句话定义

用分任务的实验选择机器人执行框架：让视觉语言模型编写可观察、可分支的策略代码，由代码调用感知、运动原语或冻结的动作模型；常规执行不必等待模型，长程失败再请求多轮恢复。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| VLM | Vision-Language Model | 解释任务、编写和修订代码，按需参与恢复 |
| VLA | Vision-Language-Action Model | 执行语言子目标，输出连续机器人动作 |
| WAM | World-Action Model | 部分实验作为可调用的冻结底层策略 |
| RGB-D | Red Green Blue and Depth | 为依赖空间坐标的运动原语提供度量深度 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 谷歌（Google）、埃默里大学、南加州大学、佛罗里达大学、芝加哥大学、加州大学圣塔芭芭拉分校、俄亥俄州立大学、阿拉巴马大学伯明翰分校 |
| 资料 | [arXiv:2611.34778v1](https://arxiv.org/abs/2611.34778v1)，2026-11-25；[官方项目页](https://google-research.github.io/x-as-policies/) · [官方参考实现（固定提交）](https://github.com/google-research/x-as-policies/tree/29737ac01459f2101ffd262fbf590317013e798e) |
| 规模 | 8 个仿真基准、267 个任务、6 个主要云端 VLM、15 个 VLA/WAM 检查点；4,025 个设置记录 489,380 次 rollout |

## 为什么重要

同一个动作模型遗漏历史或任务约定时，加训练并非唯一选项；而当它本来就可靠时，额外的高层介入反而可能破坏动作。把框架作为独立可消融的实验变量，才能区分收益来自感知、代码、强动作基座，还是更大的在线调用预算。

## 核心原理

1. **按能力分配动作接口。** 对精细接触优先尝试将带目标标记的语言子目标委托给动作策略。若 VLA 在域外失效、编码 VLM 较强且 3D 工具可信，可改用查询空间坐标的动作原语，而不是从图像直接猜末端位姿。
2. **在写代码前补足感知和上下文。** 视频历史保留遮挡前的线索，任务笔记消除坐标约定歧义，检测结果避免脆弱像素规则。精确深度对只用原语的路径更重要；模板有时帮助较弱编码模型，不应默认限制较强模型。
3. **把实时反馈写入代码，测试前再筛选。** 代码基于当前状态决定继续、重试或停止。VLM 根据训练失败修订代码，门控选择训练回合表现更好的版本。测试不再修订权重或选择版本。
4. **将昂贵推理留给真实困难。** Offline 模式每个测试回合零 VLM 调用，并不等于开发时没用 VLM；Semi-online 由失败信号触发多轮恢复。一次性夺取控制容易绕过已验证的分支，比逐次观察和纠正更脆弱。

```mermaid
flowchart LR
  C["任务、历史视频、视觉工具结果"] --> W["VLM 编写闭环策略代码"]
  W --> R["训练回合与失败诊断"]
  R --> G["回归门控：保留改进版"]
  G --> P["冻结策略接收实时观测"]
  P --> A["查询感知、调用运动原语或冻结动作模型"]
  A --> F["读取机器人执行反馈"]
  F --> P
  F --> T{"达到恢复触发条件？"}
  T -->|是| V["按需多轮 VLM 恢复并查看结果"]
  V --> F
```

## 工程实践与评测

| 对照 | 作者报告 | 对应口径 |
|---|---:|---|
| RoboMME，MME-VLA | 50.0% → 89.7% | 表 2 的 Rerun 用记忆版 MME-VLA；Harness 调用的是支持子目标标记的变体，不是只改框架的同检查点对照 |
| VLABench，π0.5 | 25.5% → 68.3% | +42.8 个百分点是该组结果，不是八个基准平均 |
| 标准 LIBERO，π0.5 | 97.2% → 96.1% | 高基线的域内任务没有获得提升，比较口径同上 |
| RoboCasa365，Awomo-0.5I | 65.6% → 77.3% | 同三模型池的 Offline 到故障触发多轮恢复；表 2 另以 64.4% 官方分数作参考 |

可先在同一动作基座、相同的留出种子和任务条件上做「无框架／闭环代码／按需恢复」三臂比较，再看任务成功是否值得等待时间、模型调用和误触发。测试时不要把仿真真值姿态、标签或掩码当感知输出。

## 源码运行时序图

代码按 Apache-2.0 发布。可先用 CPU `mock` 套件复测闭环，再考虑外部仿真或真机接口。公开产物包括部分任务表、[论文汇总 JSON](https://github.com/google-research/x-as-policies/blob/29737ac01459f2101ffd262fbf590317013e798e/results/paper_tables.json)、示例策略和项目页的配对回放。它们不是论文覆盖的完整逐回合日志或策略档案。固定提交的 CPU smoke 中，`button_unmask_swap` 在默认训练种子 1000–1009 上，纯策略 0/10、闭环参考程序 10/10（每回合 3 步）；这是自带合成环境的功能检查，不是论文仿真或真机结果。

[运行器](https://github.com/google-research/x-as-policies/blob/29737ac01459f2101ffd262fbf590317013e798e/x_harness/harness/runner.py) 和 [Program 接口](https://github.com/google-research/x-as-policies/blob/29737ac01459f2101ffd262fbf590317013e798e/x_harness/program/contract.py) 表明：`set_task` 在回合开始调用，`get_action` 返回的动作需通过结构校验，`update_step` 接收动作结果和新观测。Semi-online 的恢复模块可继续交还控制；Offline 没有这条在线 VLM 路径。Full-online 走独立的逐轮调用路径，不是给下图的程序增加一个额外调用。

```mermaid
sequenceDiagram
  participant R as Runner
  participant P as ProgramHost
  participant E as Episode
  participant W as Rescue
  R->>E: observe
  R->>P: set_task（指令、初始观测、视觉工具）
  loop 回合未结束且有预算
    R->>P: get_action
    P-->>R: 动作字典
    R->>R: 校验动作结构
    R->>E: execute 和 observe
    E-->>R: 执行结果和新观测
    R->>P: update_step
    opt Semi-online 且满足触发条件
      R->>W: take_over
      W->>E: 按预算执行恢复动作并观察
      W-->>R: 交还控制或结束回合
    end
  end
```

## 与其他工作对比

- [SOLVE](./paper-solve-sparse-keyposes.md) 用度量观测和稀疏关键位姿直接控制机械臂；X-Harness 的直接位姿实验不等于否定这种经过几何工具与低层规划协作的设计。两篇论文的模型、测试配置及预算并不一致。
- [Robo-Harness](./paper-robo-harness.md) 更聚焦执行记忆和适配机制；X-Harness 主要贡献是系统性比较编程形式、基座能力、训练前筛选和在线恢复的组合，而非一个固定的记忆架构。

## 局限与风险

- 大规模结果主要是仿真；双臂 YAM 补充实验仅两项，双箱记忆指标含离线回放，数灯舀豆才有现场完整运行示例。不能把动作块验证数当真机任务成功率。
- 训练布局仍要支持分任务代码修订；无权重更新不是零样本新任务。高成功仿真结果也不代表安全控制或接触鲁棒性得到验证。
- 完整日志、模型权重、外部仿真器和 YAM 硬件桥或策略服务未随仓库提供。官方说明仅 `mock` 在自带 CPU 套件里端到端运行；RoboDojo 提供协议规格，不是内置评测环境。`ProgramHost` 的接口保护不是操作系统级隔离。

## 结论

框架的价值取决于动作基座缺什么，并非编排越多越好。

- 保持同一动作模型和测试布局，重新评测无框架基线。
- 把高频重试留在闭环代码，给模型恢复设触发条件和退出预算。
- 按任务分报告成功、等待、调用数及回归，保留高可靠域内任务上的直接执行选项。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md) · [智能体机器人操作策略](../methods/agentic-manipulation-policies.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md) · [机器人操作任务](../tasks/manipulation.md)

## 参考来源

- [论文全文归档与发布状态](../../sources/papers/x_harness_arxiv_2611_34778.md)

- [官方项目页归档](../../sources/sites/x_harness.md) · [官方源码与复现范围](../../sources/repos/x_as_policies.md)

## 推荐继续阅读

- [论文 §3–6、附录 J](https://arxiv.org/html/2611.34778v1)
- [官方实现的开放范围和评测限制](https://github.com/google-research/x-as-policies/blob/29737ac01459f2101ffd262fbf590317013e798e/docs/results.md#scope-and-limitations)
