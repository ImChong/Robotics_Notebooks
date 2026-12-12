---
type: entity
project_id: robot-daily-exam
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-12
arxiv: "2612.15352"
project: https://robot-daily-exam.com/
code: https://github.com/tapeo-ai/robot-daily-exam
original:
  - ../../sources/papers/robot-daily-exam.md
sources:
  - ../../sources/papers/robot-daily-exam.md
  - ../../sources/repos/robot-daily-exam.md
  - ../../sources/sites/robot-daily-exam.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/robot-agent-harness.md
summary: "让同一机器人智能体在一个持续变化的仿真工作场所连续工作十天，检验记忆、反馈学习和技能复用。"
---

# 机器人连续工作与自我改进评测 / Robot Daily Exam: Benchmarking Self-Improving Robot-Use Agents in Daily Work

## 一句话定义

让同一机器人智能体在一个持续变化的仿真工作场所连续工作十天，检验记忆、反馈学习和技能复用。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| RDE | Robot Daily Exam | 机器人多日工作评测 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 阿里巴巴 Token Foundry、腾讯、中国科学院大学 |
| 作者或维护者 | Jiaji Deng、Hao Chen、Yue Wu、Zhaoyang Liu、Bolin Ding |

让同一机器人智能体在一个持续变化的仿真工作场所连续工作十天，检验记忆、反馈学习和技能复用。

## 核心原理

六个环境各有十个连续工作日；任务与人际反馈由用户模拟器组织。区分低层 motors 和带高层包装的 nav，只在同一工作日内延续物理状态；每天早上场景和会话重置，但备忘和程序可以跨日复用，模拟用户也保留记忆。

```mermaid
flowchart LR
  S0["选定场景与控制接口"] --> S1
  S1["按日接收用户任务和反馈"] --> S2
  S2["日内保留现场，跨日保留工作区"] --> S3
  S3["汇总逐日物理评分"]
```

## 源码运行时序图

固定提交 [`97a381a01`](https://github.com/tapeo-ai/robot-daily-exam/tree/97a381a01ce398979ee573a61b05dd87454312b7)，依据[源码入口](https://github.com/tapeo-ai/robot-daily-exam/blob/97a381a01ce398979ee573a61b05dd87454312b7/evals/leaderboard.py)静态追踪，未运行完整训练或评测。

```mermaid
sequenceDiagram
  participant U as 入口
  participant P as 任务管线
  participant E as 执行模块
  participant O as 产物
  U->>P: setup 获取固定版 Harbor 任务和镜像
  P->>E: Harbor 挂载场景并调用模型 harness
  E->>E: 任务写出逐日结果记录
  E-->>O: leaderboard 解析并导出逐日表
```

## 评测与证据

同一 Codex harness 下，motors 设定中 GPT-6.2 Astra、Sol 的十天物理得分为 31.7%、31.5%，不是日均完成任务数。隔夜清空工作区的消融需按论文的餐厅、超市两场景及 nav 接口阅读。

## 与其他工作的对比

- **对比单回合/单日具身评测**：在六个环境中连续运行十个工作日并保留跨日备忘与程序工作区，直接检验跨日记忆、用户反馈学习与技能复用能力。
- **对比不同控制接口与记忆消融**：区分低层 `motors` 与高层 `nav` 包装接口，并通过「隔夜清空工作区」消融分离跨日工作区积累与单日内推理能力；同 Codex harness 下 `motors` 设定 GPT-6.2 Astra 与 Sol 的十天物理得分分别为 **31.7%** 与 **31.5%**。

## 结论

长期部署型机器人智能体评测必须把「跨日记忆积累」与「单次执行接口层级」拆开度量，才能避免把高层封装或历史残留误判为模型自身泛化。

- 横向比较不同模型时，必须锁定相同的 harness、控制接口层级（`motors` vs `nav`）、用户模拟器版本与跨日状态保留规则。
- 读榜时注意十天物理得分（如 31.7%）反映 66 个评分单元的物理完成度，而非日均任务数或请求数。
- 商业使用前须单独核对第三方仿真场景资产许可（仓库 MIT 不覆盖衍生仿真图像与第三方资产）。

## 工程实践

仓库只包含示例及工具；正式任务包与镜像由 setup 下载，用户模拟器和受测模型各需要 API。仓库 MIT 不覆盖第三方场景资产，作者明确限制仿真图像等衍生内容的商业用途。

## 局限与风险

十天是仿真基准设定，不是实机试验；66 个评分单元不等同于请求总数。模型与 harness、接口层级、用户模拟器及跨日状态均应锁定后比较。

## 关联页面

- [方法入口：embodied-agent-benchmarking](../methods/embodied-agent-benchmarking.md)
- [交叉阅读：robot-agent-harness](../methods/robot-agent-harness.md)

## 参考来源

- [论文原文归档](../../sources/papers/robot-daily-exam.md)
- [官方发布材料](../../sources/repos/robot-daily-exam.md)
- [官方项目入口](../../sources/sites/robot-daily-exam.md)

## 推荐继续阅读

- [Robot Daily Exam: Benchmarking Self-Improving Robot-Use Agents in Daily Work（arXiv HTML）](https://arxiv.org/html/2612.15352v1)
- [Harbor 任务包](https://hub.harborframework.com/datasets/robot-daily-exam/robot-daily-exam)
