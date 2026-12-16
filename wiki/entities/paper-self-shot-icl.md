---
type: entity
project_id: self-shot-icl
arxiv: "2612.20074"
project: https://ai-nuts.github.io/self-shot/
code: https://github.com/ai-nuts/self-shot-code
tags: [paper, manipulation]
status: complete
updated: 2026-12-16
original:
  - ../../sources/papers/self-shot-icl-arxiv-2612-20074.md
sources:
  - ../../sources/papers/self-shot-icl-arxiv-2612-20074.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-learning-data-pipelines.md
summary: "从空上下文起步；回合后挑出完成的局部交互，即使整个回合失败也可保留可用片段。更新的是示范而非模型权重；运行环路和评估标签分开。"
---

# 把自己的执行片段变成上下文示范 | Self-Shot In-Context Learning for Robot-Use Agents

## 一句话定义

从空上下文起步；回合后挑出完成的局部交互，即使整个回合失败也可保留可用片段。

## 英文缩写速查

- **ICL**（In-Context Learning）：上下文学习。

## 为什么重要

长任务不必等到整个回合首次成功才有可学的数据，正确的子步骤已经能作为提示。

## 核心机制

从空上下文起步；回合后挑出完成的局部交互，即使整个回合失败也可保留可用片段。更新的是示范而非模型权重；运行环路和评估标签分开。

```mermaid
flowchart LR
    A["录制执行图像和动作"] --> B
    B["切分夹爪交互并评判"] --> C
    C["从历次记录拼接成功片段"] --> D
    D["下一回合用作上下文"]
```

## 实验与评测

42 项 RoboDojo 的平均进度分 40.9→53.8，不是成功率。表 7：三项 Franka Panda 任务各 20 布局，完全成功由 16/60 到 23/60；每项仅差 2–3 次。

## 与其他工作对比

对照 RoboICL 的零样本和专家示范设置要分开；几乎得不到成功子步骤的精细操作无法指望自动积累示范。真机仍由人复位。

## 源码运行时序

静态核对 src/selfshot/rollout.py、cli.py、method.py、policy.py；本次未运行。

```mermaid
sequenceDiagram
    participant E as 评测入口
    participant P as 策略与仿真
    E->>P: 启动策略服务并运行布局
    P-->>E: 结束后取回图像与动作记录
    E->>P: learn 切分交互、评判、重组示范
    P-->>E: 下回合策略读取新示范作为提示
```

## 工程实践

固定任务顺序与布局，隔离各实验流的上下文，避免经验泄漏。

## 局限

真实场景需要人工复位；首轮没有正确交互时可用示范不足。

## 结论

从空上下文起步；回合后挑出完成的局部交互，即使整个回合失败也可保留可用片段。

## 推荐继续阅读

复查§3、表 2 和 7、§4.6。区分数据、算法、评测协议和可复现材料，不将作者数字视为本地实测。

## 关联页面

- [机器人操作：按完整任务和阶段进度分别评分](../tasks/manipulation.md)

- [方法入口](../concepts/robot-use-agent.md)
- [应用与验证](../methods/robot-learning-data-pipelines.md)

## 参考来源

- [一手原文](https://arxiv.org/html/2612.20074v1) · [作者项目页](https://ai-nuts.github.io/self-shot/) · [源码快照](https://github.com/ai-nuts/self-shot-code/tree/9fb8d5c0774f4d2ed975f500fb3b044df3de8273)（MIT，查 src/selfshot/rollout.py、cli.py、method.py、policy.py）
- [核查归档](../../sources/papers/self-shot-icl-arxiv-2612-20074.md)
