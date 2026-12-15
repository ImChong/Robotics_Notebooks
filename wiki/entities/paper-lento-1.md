---
type: entity
project_id: lento-1
project: https://lento-1.github.io/
arxiv: "2612.18627"
venue: "arXiv, 2026"
tags: [paper, robot-use-agent, imitation-learning, inference]
status: complete
updated: 2026-12-15
original:
  - ../../sources/papers/lento_1_technical_report_2026_12_14.md
sources:
  - ../../sources/papers/lento_1_technical_report_2026_12_14.md
  - ../../sources/repos/rpent.md
  - ../../sources/repos/ruainfer.md
  - ../../sources/repos/rlark.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-software-integration.md
  - ../tasks/manipulation.md
  - ./paper-harness-vla.md
  - ./ruainfer.md
  - ./rlark.md
summary: "用最小完备机器人接口和纯仿真闭环示范后训练 27B 机器人智能体，以云端多模型服务与云边重叠减少回合等待。"
---

# Lento 1.0：用最小完备接口构建实时通用机器人智能体 | Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces

## 一句话定义

Lento 把 Qwen3.8-27B 后训练成调用有限动作原语的机器人智能体：每轮接收观测和执行反馈，输出简洁的结构化调用，而不是显式长推理链。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 根据观测和执行反馈调用机器人能力 |
| ARI | Agent–Robot Interface | 智能体可调用的动作及可接收的反馈 |
| SFT | Supervised Fine-Tuning | 监督微调，本工作使用纯仿真闭环轨迹 |

## 为什么重要

接口缺了定位、动作或反馈，模型即使判断正确也难执行；接口过宽，有限示范不易教会可靠的动作选择。报告的接口消融支持在所测任务上取中间范围，不意味着同一组动作适合灵巧手或力控任务。

## 核心机制

最小接口把语义和空间定位、绝对位姿、相对运动、夹爪以及结束分开，保留执行回执和后续观测。数据共 6,584 条闭环仿真轨迹、108,251 个监督代码单元；其中训练集为 6,253 条、102,865 个单元，不含真机训练或强化学习。推理时 RPent 编排动作，RUAInfer 提供云端多模型服务，RLark 是跨集群运行及通信基础；三者不是三个策略模型。

```mermaid
flowchart LR
    obs["观测与上一轮回执"] --> rpent["RPent：运行时编排"]
    rpent --> infer["RUAInfer：策略与辅助模型"]
    infer --> rpent
    rpent --> safety["边缘校验与机器人执行"]
    safety --> obs
    edge["RLark：跨集群与通信"] -.-> rpent
```

这是报告的逻辑部署图，不是任意同名仓库的完整一键复现。以下时序来自 [RPent 的固定 Lento 开发分支与 Franka 指南](../../sources/repos/rpent.md)，服务启动另见 [RUAInfer](./ruainfer.md)。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant E as Franka 原生机器人端
    participant W as RPent GPU Worker
    participant R as RUAInfer 角色服务
    participant A as 机械臂与相机
    E->>W: 启动远程任务与数据会话
    loop 闭环执行
        A-->>E: 相机画面和机器人状态
        E->>W: 传递观测
        W->>R: 请求规划、定位或监测角色
        R-->>W: 返回角色结果
        W-->>E: 返回动作或停止决定
        E->>A: 本地执行并记录
    end
```

## 实验与评测

- **仿真（表 1）：** 四个已见划分平均 56.90，六个零样本未见划分平均 49.47，对照 GPT-6 Astra 为 53.78 和 54.82。汇总混合了成功率、IoU 和任务分数，不能称作总成功率；两者接口和推理设置也不同。
- **真机（表 3）：** 单臂 Franka 四类各 10 次，Lento 33/40（82.5%），Base Qwen 12/40（30.0%），GPT-6 Astra 39/40（97.5%）。ARX X5 和 YAM 另有定性演示，不计入这 40 次。
- **延迟：** 8 张 H100 服务 Lento 的真机试验，稳态动作平均 0.89 秒，计时从云端收全观测至动作包就绪，不含网络上传抖动及首步热身；Astra 对照按附录 G 的方法扣除测得上传时间。全回合平均 70.8 秒，对照 165.9 秒。表 7 的 1,380→97 ms 是先传预览、在机械臂稳定阶段重叠感知后的观测到策略等待，并非整条控制链。

## 与其他方法对比

[Harness VLA](./paper-harness-vla.md) 是 RPent 的另一篇独立论文；Lento 复用运行时，但研究重点是接口压缩与小模型闭环后训练。三种延迟口径（稳态决策、整回合、观测等待）不可相互替代。

## 工程实践与局限

将上传、感知、策略、执行和重试分段记时。可先复核有固定初始条件和计时口径的仿真回归，再判断真机使用价值。当前接口面向平行夹爪和运动学原语，不能据此推断灵巧手、柔性体或力敏插装可稳定部署；[RLinf 模型卡](https://huggingface.co/RLinf/Lento-1.0)已公开，标注 Apache-2.0，并列明策略、观察器与辅助模型的分工；未下载或运行权重。

## 结论

最小接口和服务加速让策略更快返回；公开真机试验中，Lento 更快，但成功率仍低于所比较的 GPT-6 Astra。

## 关联页面

- [机器人使用智能体](../concepts/robot-use-agent.md) · [机器人软件系统集成](../methods/robot-software-integration.md)
- [机器人操作任务](../tasks/manipulation.md)：分开检查成败、异常恢复和动作耗时。
- [Harness VLA / RPent](./paper-harness-vla.md) · [RUAInfer](./ruainfer.md) · [RLark](./rlark.md)

## 参考来源

- [arXiv v1](https://arxiv.org/abs/2612.18627v1) · [作者权重](https://huggingface.co/RLinf/Lento-1.0)

- [官方报告与固定 PDF 归档](../../sources/papers/lento_1_technical_report_2026_12_14.md)

## 推荐继续阅读

- [项目主页与演示](https://lento-1.github.io/)
