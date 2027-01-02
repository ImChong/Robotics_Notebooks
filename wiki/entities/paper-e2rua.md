---
type: entity
project_id: paper-e2rua
arxiv: "2612.10501"
status: complete
updated: 2027-01-02
tags: [paper, robotics, benchmark]
summary: "在同一回合配对能力问答与在线执行，再以冻结执行模型对照接口修订前后的进展。"
original: ../../sources/papers/paper-e2rua.md
sources:
  - ../../sources/papers/paper-e2rua.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/ai-benchmark-evaluation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
authors:
  - "Bohua Zhang"
  - "Weimin Ouyang"
  - "Yi Zhang"
  - "Xiaobao Wei"
  - "Jiajun Cao"
  - "Kai Tang"
  - "Jixian Wu"
  - "Jing Xie"
  - "Ziyi Wang"
  - "Zhimo Song"
  - "Tinghao Wang"
  - "Zhiyuan Qin"
  - "Yong Dai"
  - "Jingming Zhang"
  - "Shiji Zhou"
  - "Fangyuan Zhao"
  - "Xiaozhu Ju"
  - "Jian Tang"
  - "Shanghang Zhang"
---

# e2RUA：评测和改进视觉语言机器人智能体 | Evaluating and Evolving Vision-Language Robot-Use Agents


> 署名核对（2027-01-02）：[arXiv:2612.10501v1 作者元数据](https://arxiv.org/abs/2612.10501v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

同一任务里既问智能体看到了什么、下一步做什么，也测它真的通过控制接口把任务做到哪一步。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 使用机器人接口的智能体 |
| VLM | Vision-Language Model | 负责观察和决定的执行模型 |
| ID | In-Distribution | 参考测试条件 |

## 为什么重要

知道该抓哪里，和真的用接口完成一次抓取并不等价。配对记录可以定位理解、计划和执行哪里断开。

## 核心机制

```mermaid
flowchart LR
    A["同一初始场景"] --> B["任务能力问答"]
    A --> C["冻结模型在线调用控制接口"]
    B --> D["对照诊断"]
    C --> D
    D --> E["离线修订接口，留出任务复核"]
```

## 实验与评测

五个 VLM 在 24 个双臂任务的 391 个仿真案例上评估，区分视觉、语义、行为变化和恢复。表 5 的五个留出任务中，冻结最终接口使三个执行模型成功率从 32/12/12% 变为 44/32/24%。这些不是硬件试验结果。

## 与其他工作对比

[RoboQuiz 1.0](./paper-roboquiz-1.md) 以本工作建立 T1，再加入预测、策略仿真和真机轨道。共享源码仓对应多个研究轨道，不为同一实现另创建重复代码实体。

## 结论

能回答正确不保证能做对；接口的改动应在执行模型固定时单独量化。

- 在同一初态对照探针与执行。
- 留出任务验证接口是否泛化。
- 每次只报告相应评分器、案例和执行条件。

## 工程实践

优先记录执行失败类别和剩余预算，再比较提示、工具反馈或持久状态的改动；公开入口见 RoboQuiz 的 T1 文档与源码归档。

## 局限

修订效果依赖模拟环境、接口和任务设计；不是通用的自我改进能力或真机安全结论。


## 关联页面

- [具身智能体评测](../methods/embodied-agent-benchmarking.md)：把能力、预测、执行和结果分开记。
- [AI 基准评测](../methods/ai-benchmark-evaluation.md)：保留分母、环境、评分器和试验条件。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照能力问答与在线执行配对评测在具身基准选型中的定位。

## 参考来源

- [论文与官方资料归档](../../sources/papers/paper-e2rua.md)

## 继续阅读

- 对照[原文评测协议与结果表](https://arxiv.org/html/2612.10501v1)，不要只看总体分。
