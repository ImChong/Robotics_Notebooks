---
type: entity
project_id: rally
title: "RALLY：用对抗与协作改进机器人执行框架 | Structuring Robotic Harnesses Through Adversarial and Collaborative Play"
arxiv: "2611.37676"
project: https://rally-robot.github.io/
code: https://github.com/rally-robot/rally
venue: arXiv
tags: [paper, ucb, sfu, snu, agentic-robotics, manipulation]
status: complete
updated: 2026-12-09
summary: "让第二个智能体读控制程序和轨迹，主动生成容易让旧策略失败的场景或相关新任务，再由原执行框架修订代码。"
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agentic-manipulation-policies.md
original:
  - ../../sources/papers/rally.md
sources:
  - ../../sources/papers/rally.md
  - ../../sources/sites/rally.md
  - ../../sources/repos/rally.md
---

# RALLY：用对抗与协作改进机器人执行框架 | Structuring Robotic Harnesses Through Adversarial and Collaborative Play

## 一句话定义

让第二个智能体读控制程序和轨迹，主动生成容易让旧策略失败的场景或相关新任务，再由原执行框架修订代码。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| LLM | Large Language Model | 开发时生成场景与修订程序 |
| GaP | Graph as Policy | 可接入的图结构策略执行框架 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |

## 核心信息

| 项目 | 说明 |
| --- | --- |
| 机构 | 加州大学伯克利分校（UC Berkeley）、西蒙菲莎大学（Simon Fraser University）、首尔大学（Seoul National University） |
| 版本 | arXiv:2611.37676v1，2026-11-27 |

## 为什么重要

只在原始训练布局上修代码，容易得到依赖特定物体位置的策略；每次部署都调用大模型又有额外成本。RALLY 把搜索留在开发阶段，把回归检查作为接受改动的条件。

## 核心机制

- 对抗模式保留原任务判定，只改变布局、视角、背景或执行中事件；先筛掉无效场景和原始布局本身已失败的候选。
- 协作模式从套件的 task 0 起步，提议替换物体、目标或子任务，让同一程序覆盖更多任务。协作开发任务不等于最终测试任务。
- 两种模式都用既有的感知和控制工具运行候选程序，检查新增能力和旧能力的保留；部署采用冻结程序。

## 流程总览

```mermaid
flowchart LR
    A["初始程序及轨迹"] --> B["Alice 提议场景或任务"]
    B --> C["仿真筛选"]
    C --> D["Bob 修订控制程序"]
    D --> E["新旧场景回归"]
    E --> B
    E --> F["冻结程序并测试"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant S as run_alice_aspire.sh
    participant L as rally.loop
    participant B as rally.bank
    participant A as Alice 场景工具
    participant H as Bob 后端与模拟器
    S->>L: 起始程序与训练 JSONL
    L->>B: 读取配置并调用 bank.run
    loop 开发预算内
        B->>A: 提供当前程序和执行轨迹
        A-->>B: 场景候选
        B->>H: 策略失败与布局有效性筛查
        B->>H: repair 修改程序并评测新旧布局
        H-->>B: 轨迹和结果
        B->>B: 按门槛保留或回退
    end
    B-->>L: 汇总结果
    L->>L: 写出模型用量摘要
```

## 工程实践

对抗 CLI 的实际调用链见[固定提交](../../sources/repos/rally.md)，另有协作和 Franka 执行入口。先用冻结策略 quick start 建立无语言模型调用的基线；完整开发循环另需仿真、感知服务与模型额度。本次只静态追踪源码。

## 评测

- **对抗（表 1）：** Sonnet 5.5 作 Bob，在 LIBERO-Pro / Plus / MAX 的汇总中，ASPIRE 60.7%→80.6%，RHO 47.6%→62.6%，GaP 47.0%→60.7%；这是留出扰动结果，19.9 是百分点。
- **协作（表 1）：** 论文摘要所报 11.7%→62.8% 是四套件及所测框架的汇总，不是单一布局或单个模型的成绩。
- **真机（表 5）：** 两种对抗扰动合计 0/40→34/40，四项相关协作任务合计 0/80→74/80。每条件 20 次，均为一台 Franka 的相关任务。

## 局限与风险

变例受人工指导和资产限制；感知与控制接口不随策略修订。工具错误可能误导 Alice，真机结果不能外推到陌生硬件。 参见[方法背景](../methods/robot-agent-harness.md)和[工程对照](../methods/agentic-manipulation-policies.md)。

## 对比与选型

对抗式试验问的是原任务能否承受扰动，协作式试验问的是程序能否覆盖相关新任务；两种试验的留出条件不同，不能把结果混成一个跨任务成功率。

## 结论

- 将对抗和协作分开评测。
- 同时报新变体成功率、原能力保留与开发成本。
- 保留独立最终测试，避免用它筛修订。

## 关联页面

- [方法背景](../methods/robot-agent-harness.md)
- [工程对照](../methods/agentic-manipulation-policies.md)
- [纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [论文原文归档](../../sources/papers/rally.md)
- [项目页核对](../../sources/sites/rally.md)
- [官方源码归档](../../sources/repos/rally.md)

## 推荐继续阅读

- [作者项目页与演示](https://rally-robot.github.io/)
