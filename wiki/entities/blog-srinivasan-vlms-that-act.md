---
type: entity
project_id: srinivasan-vlms-that-act
project: https://srini-anirudh.github.io/blogs/vlms-that-act/
tags: [blog, vlm, gui, computer-use]
status: complete
updated: 2026-12-16
summary: "以 MiniDesk 教学实验解释视觉语言模型如何用截图和历史选择动作，以及为什么闭环评测要查实际状态。"
original:
  - ../../sources/blogs/srinivasan_vlms_that_act.md
sources:
  - ../../sources/blogs/srinivasan_vlms_that_act.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/imitation-learning.md
  - ./blog-srinivasan-from-vlms-to-vlas.md
---

# VLM 开始行动：视觉工具、GUI 智能体与电脑操作 | VLMs That Act

## 一句话定义

静态 VLM 看图答题；电脑操作策略看当前屏幕、任务和历史，选出一个会改变环境的动作，再根据反馈继续。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| VLM | Vision-Language Model | 处理图像和语言的模型 |
| GUI | Graphical User Interface | 图形用户界面 |
| DOM | Document Object Model | 网页的结构化元素表示 |
| DAgger | Dataset Aggregation | 在学习者实际到达的状态上补采专家动作 |

## 为什么重要

同一张成功提示截图，背后可能保存了一条记录，也可能重复保存了两条。机器人同样可能“看起来抓到了”，但没有稳定持物。离线动作命中率、动作执行回执和最终任务验收应分开记录。

## 核心原理

截图覆盖面广，但小目标与缩放会影响定位；可访问性树或 DOM 提供元素标识，但可能缺失绘制在画布上的内容。动作也分层：可以发像素坐标、选择元素或调用应用接口。比较策略时固定观测接口、动作集合与步数预算；除静态定位外，还要重置环境后检验真实状态与失败恢复。

```mermaid
flowchart LR
    A["任务、当前观测与历史"] --> B["决策并定位目标"]
    B --> C["执行框架验证与发出动作"]
    C --> D["环境状态变化"]
    D --> A
    D --> E["按保存记录等终态证据验收"]
```

## 工程实践

作者的 MiniDesk 实验中，200 条干净示范训练的行为克隆，静态动作匹配率 98.1%，但带弹窗的 200 回合闭环成功率为 48.0%；三轮 DAgger 后为 99.0%。同设定下，带 KL 的终态奖励强化学习为 47.5%，是该实验的负结果，不是对强化学习的一般结论。对照 [模仿学习](../methods/imitation-learning.md) 与 [具身智能体评测](../methods/embodied-agent-benchmarking.md)，先记录首次偏差，再检查后续恢复与最终状态。屏幕文字仅是环境数据，不应授予新的执行权限。

### 源码运行时序图

配套脚本 `01_loop_and_state.py` 使用脚本化专家代替真实模型。以下是第一段回合，不是训练流程。

```mermaid
sequenceDiagram
    participant S as 教学脚本
    participant E as DeskEnv
    participant R as 渲染器
    loop 回合未结束
        S->>R: render 当前状态
        S->>E: expert_action
        E-->>S: 点击或输入动作
        S->>E: step 应用动作
    end
    S->>E: success 检查实际保存记录
    E-->>S: 返回验收结果
```

## 局限

教学环境和定位样本为合成数据，训练的是小型网络而非预训练 VLM。引用的网页和桌面基准成绩不是该 lab 的复现结果，也不能直接推到真机动作控制或安全性。本次为静态核对。

## 关联页面

- [同作者：从 VLM 到 VLA](./blog-srinivasan-from-vlms-to-vlas.md)：将闭环的动作端从电脑界面换到机器人。
- [同作者：VLM 内部发生了什么](./blog-srinivasan-what-happens-inside-a-vlm.md)：从验证视觉证据是否被使用，到验证行动是否改变正确状态。

## 参考来源

- [作者文章](https://srini-anirudh.github.io/blogs/vlms-that-act/) · [官方教学代码及报告归档](../../sources/blogs/srinivasan_vlms_that_act.md)。

## 推荐继续阅读

先对照 MiniDesk 的脚本 01 和 06，再读同作者的 VLA 篇，比较两类系统的动作接口和状态验收信号。
