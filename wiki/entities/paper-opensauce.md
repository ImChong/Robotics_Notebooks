---
type: entity
project_id: opensauce
arxiv: "2612.17072"
venue: "arXiv preprint, 2026"
project: https://robot-opensauce.github.io/
tags: [paper, robot-learning, agent-skills, sim2real, cross-embodiment]
status: complete
updated: 2026-12-15
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
sources:
  - ../../sources/papers/opensauce-arxiv-2612-17072.md
original:
  - ../../sources/papers/opensauce-arxiv-2612-17072.md
summary: "OpenSauce 把源端机器人任务经验封装成不绑定平台的技能；目标端编码智能体用自己的环境 MCP 生成并验证程序。"
---

# From My Robot to Yours: Turning Local Experience into Transferable Robot Skills · OpenSauce：把本地机器人经验转成可迁移技能

## 一句话定义

把调试过的任务经验写成可复用的技能包，与机器人的具体接口分开；另一端用该技能指导本机代码适配，不必为这次适配重新训练模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| MCP | Model Context Protocol | 封装各平台的观察与控制入口 |
| SR | Success Rate | 冻结程序在独立测试中的任务成功率 |
| VLA | Vision-Language-Action | 论文所做学习式策略对照之一 |

## 为什么重要

可迁移的是任务策略、适用条件、失败修正和参考程序，不是旧机器人的关节命令。新平台可保留自己的观测、动作与控制机制。

## 核心原理

源端将开发记录整理成技能，目标端在新上下文下读取冻结技能，绑定平台接口，首次完成整项任务后冻结程序并进行独立测试。默认协议允许在测试前调用一次智能体设定回合参数，冻结程序执行测试回合时不依赖智能体介入。

```mermaid
flowchart LR
    A["源端开发与调试"] --> B["提炼并冻结任务技能"]
    B --> C["目标端适配"]
    M["目标平台环境 MCP"] --> C
    C --> D["首次完成后冻结程序"]
    D --> E["独立试次验证"]
```

## 工程实践

记录技能版本、目标平台 MCP 和验收标准。[公开技能库](https://robot-opensauce.com/)可以浏览技能和复现记录；论文 v2 声明平台与实验技能包采用 Apache-2.0，但本次未核实独立实现仓库，方法图不当作源码时序，也未调用机器人。

## 论文结果与局限

| 路线（任务组数量） | 无技能 → 有技能的平均成功率 | 边界 |
| --- | --- | --- |
| Sim2Sim（9） | 41.1% → 93.3% | 同批仿真测试使用相同种子和初态 |
| Sim2Real（4） | 30.0% → 89.4% | RoboDojo 技能适配至 NERO |
| Real2Real（4） | 30.0% → 94.4% | ARX LIFT3 技能适配至 NERO；与上一行共享无技能基线 |

表 2 按路线对任务组等权；NERO 通用抓放先合并 8 种物体各 5 次，再作为一个任务组。两条真机路线共用目标机体，不能外推到任意机器人，也不是零适配部署。

## 对比

- 表 2 主对照是同一编码智能体从头开发；作者报告适配时间减少 33.5%–46.5%、token 减少 29.8%–47.7%。适配开销不含源端蒸馏。
- 表 3 是另一组窄对照：RoboSuite 三个目标任务中，OpenSauce 平均 100%，最佳测试学习基线 π0.5 为 61.3%。约 $0.88 是目标端 API 成本，约 $192 是该基线目标端计算成本，不是完整生命周期报价。LIBERO→LIBERO-Plus 三项对照为 83.3% 对 70.7%（π0.5）。
- 表 4 在固定技能的 11 个仿真任务上换适配模型：DeepSeek V4.1 Flash 估算成本低 73.9%（$0.377→$0.099/任务），但耗时和 token 并未更少，独立测试成功率为 83.6%（GPT-6.1-sol 为 90.9%）。

## 结论

以独立于平台的技能复用开发经验；是否真的迁移，要看目标接口、场景可观测性及冻结程序的独立测试。

- 源端记录失败修正，不只给成功动作。
- 真机测试保留目标机体和试次口径。
- 区分适配成本与源端技能制作成本。

## 关联页面

- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 推荐继续阅读

- [原文 §3–4 与附录 D/F](https://arxiv.org/html/2612.17072v2)
- [官方技能库](https://robot-opensauce.com/)

## 参考来源

- [论文原文归档](../../sources/papers/opensauce-arxiv-2612-17072.md)
