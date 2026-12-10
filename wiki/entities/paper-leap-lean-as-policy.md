---
type: entity
project_id: leap-lean-as-policy
arxiv: "2611.36564"
project: https://lean-as-policy.github.io/
code: https://github.com/WeichenFan/LEAP
code_scope: "官方占位仓，截至 2026-12-01 仅 README 和演示资产，无可运行实现或代码许可证。"
tags: [paper, ntu, manipulation, planning, safety, benchmark]
status: complete
updated: 2026-12-09
summary: "LEAP 用 Lean 4 动作族描述机器人操作任务的硬约束与不确定性，再优化选解并在执行前核验；证书只覆盖形式化模型和明确检查的点。"
original:
  - ../../sources/papers/leap_lean_as_policy_arxiv_2611_36564.md
sources:
  - ../../sources/papers/leap_lean_as_policy_arxiv_2611_36564.md
  - ../../sources/sites/leap-lean-as-policy.md
  - ../../sources/repos/leap-lean-as-policy.md
related:
  - ../tasks/manipulation.md
  - ../methods/agent-planning-feedback.md
  - ../concepts/kinematic-vs-dynamic-feasibility.md
  - ../concepts/safety-filter.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./robodojo.md
  - ./paper-safemanip.md
  - ./paper-pyrua-dex.md
---

# LEAP：用 Lean 定义和核验机器人动作 | Lean as Policy for Verifiable Robot Control

## 一句话定义

LEAP 让南洋理工大学 S-Lab 的机器人智能体先写 Lean 4 约束来定义**哪些动作可以做**，再交给求解器选一条轨迹，最后用同一份规范判断是否允许执行。

## 英文缩写速查

| 缩写 | 全称 | 本文中的用途 |
|---|---|---|
| LEAP | Lean as Policy | 以 Lean 4 动作族表达可行动作集合 |
| VLA | Vision-Language-Action | 与直接输出动作的策略范式对照 |
| CaP | Code as Policies | 让模型编写会执行的程序，而不是可检查的规格 |
| IK | Inverse Kinematics | 求解器生成候选关节角的方法之一 |
| SR | Success Rate | 基准任务成功率，不等于形式保证范围 |

## 为什么重要

在[机器人操作](../tasks/manipulation.md)中，抓住杯耳还是杯身可以是偏好，但完成抬杯、满足夹持摩擦和关节限位是硬条件。把二者分开，其他来源的候选（示教、学习策略、数值规划器）也可以用同一个规格筛选。与[智能体规划反馈闭环](../methods/agent-planning-feedback.md)互补：失败理由可以在动作执行前由具体约束返回。

## 核心原理与方法

这里的 [Lean 4](./lean4.md) 是规格与可选证据的基础工具，不负责求解器搜索效率或实机控制；检查的对象必须是同一份动作及其约束。

1. **观测：** 视觉深度、分割和机器人状态形成带出处、单位和范围的信念；没有观测到的量不填成确定值。形式化阶段将信念与机体模型写入 Lean。
2. **写规格：** 在 `Feasible.ActionRegion` 中把目标、物理关系和机体约束列为硬条件；速度、间隙等偏好放到目标函数。对容许场景和执行误差都成立的候选，才进入鲁棒可行集。
3. **找轨迹：** 编译后的条件用于局部搜索和候选过滤。IK 只负责提出候选，未找到不等同于无解；用区间能证明某一条件在全域必违反时，才可报告有依据的不可行。
4. **验后执行：** 整数区间算术按行给出保守下界；可选 Lean 求值或 kernel 定理。未能证明时，可给基于样本的概率估计及 Wilson 区间，但不得混标成确定证书；是否放行由该回合的准入规则决定。执行的关节命令绑定已经核验的候选，而不是再做一次可能换分支的 IK。

```mermaid
flowchart LR
  O["图像、机器人状态、任务指令"] --> B["带出处的区间信念"]
  B --> F["Lean 动作族：目标、物理、机体"]
  F --> S["编译约束并按偏好选候选"]
  S --> V["区间核验；可选 Lean kernel"]
  V --> A{"符合回合准入规则？"}
  A -->|是| E["执行绑定的关节命令一次"]
  A -->|否| B
  E --> B
```

## 工程实践

- 调试时分别记录每行规格、信念出处、容差、验证级别与真实执行反馈。先识别[运动学可行与动力学可行的差别](../concepts/kinematic-vs-dynamic-feasibility.md)，不要把末端到位当成接触安全。
- 论文 §4 描述了 `observe → instance → compose → solve → execute` 的接口。求解、核验和执行不需要语言模型生成关节数值；规划生成失败时先看导致不准入的行或信念范围，再决定是否补观测。
- §5.4 的 AgiBot 转换把观测及未完成子任务生成 Lean 目标，记录动作只用于核验；阈值校准、记录错误和跨物体变化会影响接纳率，拒绝不等于原任务做失败。

## 源码运行时序图

不适用：已检出 `WeichenFan/LEAP @ 30c0247`，仓库当前仅含 `README.md` 与 `docs/` 展示资源，尚未公布 Lean 法则库、求解器与机械臂部署适配器代码，前文流程图仅反映论文 §4 方法设计。

## 实验与评测

| 评测 | 作者报告 | 口径 |
|---|---|---|
| LIBERO-PRO | 直接 EEF 48.0%；PyRUA-Lean 87.0%；LEAP 开环 61.5%、一次重规划 95.0% | 四个 swap 套件，共 200 实例；同用 Claude Opus 5.5，但输出接口、程序与策略组件不同 |
| [RoboDojo-Sim](./robodojo.md) | 73.8% | 42 任务 × 10 回合、单种子；仅放行 kernel 认证计划，弃权计失败；榜单基线未重跑 |
| [RoboCasa365](./paper-notebook-robocasa365-a-large-scale-simulation-framework-f.md) | 全部 90.1%，未见组合任务 84.0% | 50 个目标任务，每项 50 回合；仍在预训练厨房环境，不能当成未见场景泛化 |
| 桌面真机 | LEAP 13/15，直接 GPT-6 Astra 5/15 | AgileX PiPER；三种球，先放入碗后移动碗，每项 5 回合；两组真机系统的模型不同 |
| 轨迹判别与人形演示 | 30/30 对 2/30；Marvin 双臂有定性案例 | 判别样本每任务一半成功，不是任务执行率；Marvin 未报告成功率 |

## 对比

- 与 CaP 或在线编程型智能体相比，LEAP 让候选、可检查规范、执行接口分开；例如 [PyRUA-Dex](./paper-pyrua-dex.md) 是程序策略的另一条路线，**不是**表 2 的 PyRUA-Lean 对照。
- 与 [SafeManip](./paper-safemanip.md) 的时序安全评估相比，LEAP 研究的是从规格生成到执行前准入；评估违规和证明一组已明确的条件是两个问题。
- LEAP 不等于实时[安全过滤器](../concepts/safety-filter.md)：应独立考虑连续轨迹、接触扰动、执行误差和超出规格的事件。

## 局限

证书只覆盖写入的约束、事实、误差范围及查验点。它不能证明真实世界落在信念区间、连续时间点间也满足约束、未建模的接触有效，或控制器实际遵循命令。杯子案例的数据不全是端到端认证：部分空杯抓法由操作者设定，满杯展示中最终抬高和夹爪开度有未经验证的人工设置。高层搜索与规范编译也不是实时低层闭环，不能据此推断落地安全认证。

## 结论

- 先给出可行动作的约束，再在其中优化偏好，比直接给一个动作更便于审计。
- 区分区间证书、概率估计和真实任务结果；三者不能互相替代。
- 采用一次重规划的 95.0% 不是开环成绩；单种子仿真和小规模真机不构成通用安全保证。
- 源码仍待发布，当前可依论文复核协议，不能按项目仓库直接复现。

## 关联页面

- [机器人操作](../tasks/manipulation.md) · [智能体规划与反馈](../methods/agent-planning-feedback.md)
- [运动学与动力学可行性](../concepts/kinematic-vs-dynamic-feasibility.md) · [具身评测选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)

## 参考来源

- [arXiv v1 全文归档](../../sources/papers/leap_lean_as_policy_arxiv_2611_36564.md)
- [官方项目页归档](../../sources/sites/leap-lean-as-policy.md) · [官方占位仓归档](../../sources/repos/leap-lean-as-policy.md)

## 推荐继续阅读

先用 [接触操作纵深路线](../../roadmap/depth-contact-manipulation.md) 理解接触约束，再看 [SafeManip](./paper-safemanip.md) 如何分别评价任务成功与违反时序安全条件。
