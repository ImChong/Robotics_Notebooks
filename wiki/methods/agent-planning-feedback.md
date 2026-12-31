---
type: method
tags: [agent, planning, feedback]
status: complete
updated: 2026-12-31
summary: "将任务分解、行动选择和环境反馈组织为可检查的智能体执行循环。"
sources:
  - ../../sources/sites/method-agent-planning-feedback-primary-20261126.md
  - ../../sources/repos/agentic-design-patterns.md
original:
  - ../../sources/sites/method-agent-planning-feedback-primary-20261126.md
related:
  - ../entities/paper-videcide.md
  - ../entities/paper-talk2switch.md
  - ../entities/paper-pat-local-physical-agent.md
  - ./agent-tool-use-interface.md
  - ./coding-agent-verification-loops.md
  - ../concepts/agentic-software-factory-harness.md
---

# Agent Planning and Feedback Loops · 智能体规划与反馈执行

## 一句话定义

将任务目标、可执行动作、环境观察和停止条件分开，使智能体能依据可核查事实更新下一步。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 可提出计划或选择动作 |
| API | Application Programming Interface | 产生可验证的工具输出 |
| FSM | Finite-State Machine | 把转移、暂停和终止显式化 |

## 为什么重要

计划是拟议路径，不是已经完成的记录。维护流程如果顺序可预定，确定性流程通常更易审计；仅在观察结果会改变后续步骤时引入按反馈重规划。

## 主要技术路线（核心机制）

当规格足够明确时，可先用 [Lean 4](../entities/lean4.md) 把前置条件和不变量写成可检查的命题；其[系统论文](../entities/paper-lean4-system-description.md)解释生成证明项与检查证明的分工。形式化检查不替代执行后传感反馈。

校验区分已达到目标、可纠正失败、阻塞和超限。暂时性只读失败可在限额内重试；证据否定前提则更新计划；无法判定或有高影响副作用时暂停，不把循环当作授权。

```mermaid
flowchart LR
  N0["目标、权限和可观察验收条件"]
  N1["读取当前任务状态"]
  N2["候选动作与权限门控"]
  N3["执行后采集环境证据"]
  N4["更新计划"]
  N0 --> N1
  N1 --> N2
  N2 --> N3
  N3 --> K{"达到验收条件？"}
  K -->|是| Done["交付证据"]
  K -->|可纠正| N4
  N4 --> N1
  K -->|阻塞或超限| Stop["暂停并报告"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant N as Jupyter notebook
  participant L as ChatOpenAI
  participant H as message_history
  loop 最多三轮
    N->>H: 读取任务及可用的上一轮评论
    N->>L: invoke 生成或修订候选代码
    L->>N: 返回候选文本
    N->>H: 追加生成结果
    N->>L: 另发审阅角色提示、原任务与候选代码
    L->>N: 返回评论或 CODE_IS_PERFECT
    alt 审阅满足停止条件
      N->>N: 退出循环并打印最终候选
    else 仍需修订
      N->>H: 保存评论供下一轮使用
    end
  end
```

该 notebook 以阶乘函数为练习，生成与审阅都调用同一个 ChatOpenAI 实例。退出条件是审阅文本的约定标志或达到轮数上限，代码质量由示例中的文字审阅判断。

> 核对依据（2026-12-07，静态阅读）：[`evoiz/Agentic-Design-Patterns@e11e6fbd`](https://github.com/evoiz/Agentic-Design-Patterns/tree/e11e6fbd9d3d1d747edbf1f151d32f58480b55fc) 的 [`chapter_notebooks/Chapter_04_Reflection_(Iterative_Loop).ipynb`](https://github.com/evoiz/Agentic-Design-Patterns/blob/e11e6fbd9d3d1d747edbf1f151d32f58480b55fc/chapter_notebooks/Chapter_04_Reflection_%28Iterative_Loop%29.ipynb)。

## 工程实践

以机器人日志的离线完整性检查为例：先列采集 run，再校验相机时间戳和记录数；如果清单与日志冲突，定位对应 run 后重新校验，不自动填补缺失数据。保存任务版本、关键观察、状态转移理由与终止原因。

## 局限与风险

模型自评可能与执行器错误相关；优先用工件和程序断言。更长上下文或更多尝试不保证改善，要对照固定流程测成功率、平均耗时和停不下来的失败。

## 关联页面

- [ViDecide：视频中的转移验收和自停](../entities/paper-videcide.md) — 先对生成的视频做规则回放并纠正失败噪声，规划质量不等同于机器人已执行。

- [Talk2Switch / SHINE](../entities/paper-talk2switch.md)：非复位任务修订、版本化状态及过程约束评测。

- [Cognition on Graph（CoG）](../entities/paper-cognition-on-graph.md)：将图文检索结果按充分、有用不足、无用分类，分别重规划或回退。

- [PAT](../entities/paper-pat-local-physical-agent.md)：利用层级系统自己成功的执行数据改进底层 VLA，再用本地编排器调度。

- [ReHarness](../entities/paper-reharness.md)：把当前执行反馈回传给被检索的旧记忆，限制修订只能使用原轨迹证据。

- [智能体工具调用接口](agent-tool-use-interface.md)
- [智能体规划反馈循环 vs 确定性工作流 vs 机器人执行框架](../comparisons/agent-planning-feedback-vs-deterministic-workflow.md)
- [验证闭环](coding-agent-verification-loops.md)
- [智能体软件工厂 Harness](../concepts/agentic-software-factory-harness.md)

- [InSync](../entities/paper-insync-2612-04415.md)：用训练期世界状态核查定位规划错误轮，冻结低层执行器；区分推理和离线评分。

## 参考来源

- [Anthropic：Building effective agents 核读归档](../../sources/sites/method-agent-planning-feedback-primary-20261126.md)
- [原页面关联资料](../../sources/repos/agentic-design-patterns.md)

## 推荐继续阅读

- [VimRobo](../entities/paper-vimrobo.md)：以视觉和运动索引保留长时录制，在回答时按空间或时间锚重排证据并动态构造场景关系。

- [Anthropic：Building effective agents](https://www.anthropic.com/research/building-effective-agents)
