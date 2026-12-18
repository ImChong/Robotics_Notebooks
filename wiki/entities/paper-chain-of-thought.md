---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "将中间推理作为提示示例的一部分，以区别于只给输入输出的少样本提示。"
project_id: chain-of-thought
arxiv: "2201.11903"
original:
  - ../../sources/papers/shenlan-course-chain-of-thought.md
sources:
  - ../../sources/papers/shenlan-course-chain-of-thought.md
related:
  - ../methods/agent-planning-feedback.md
  - ../concepts/llm-robotics-control-interfaces.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# 链式思考提示：语言推理基线 / Chain-of-Thought Prompting Elicits Reasoning in Large Language Models

## 一句话定义

将中间推理作为提示示例的一部分，以区别于只给输入输出的少样本提示。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| CoT | Chain of Thought | 作为提示或输出的中间推理过程 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["少样本推理示范"]
  N1["模型生成中间推理文本"]
  N2["生成答案"]
  N0 --> N1 --> N2
```

## 工程实践

原论文测试算术、常识和符号任务；机器人规划另读 ECoT，不能由 GSM8K 成绩推断具身表现。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

PaLM 540B 在不调用外部计算器的 GSM8K 上从 17.9% 到 56.9%。SayCan 在文本到离散动作序列协议下从 80.8% 到 91.7%，不是另一次真机闭环成功率。解释放在答案后不产生同等收益。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

生成的解释不是可验证计划或忠实内部机制；机器人动作仍要检查状态、可达性和约束。

## 关联页面

- [VLA](../methods/vla.md)：用于和生成计划或高层代码的接口分工对照。
- [agent-planning-feedback](../methods/agent-planning-feedback.md)
- [llm-robotics-control-interfaces](../concepts/llm-robotics-control-interfaces.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-chain-of-thought.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
