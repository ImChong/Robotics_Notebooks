---
type: overview
tags: [robot-use-agent, comparison, survey]
status: complete
updated: 2026-12-29
summary: "按阶段和瓶颈映射 RUA 综述的 16 项工作，并把前史、演示、工具与评测入口接到独立节点。"
original: ../../sources/blogs/embodied-rua-three-months-2026-12-15.md
sources:
  - ../../sources/blogs/embodied-rua-three-months-2026-12-15.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
---

# RUA 三个月演进项目地图 | Robot-Use Agent Project Map

## 一句话定义

把具身释界 2026-12-15 文章里的 16 项主线工作及独立的前史、框架和评测项目映射到已有或新增详情；文章仅用于策展，指标回到各项目的一手材料。

## 英文缩写速查

| 缩写 | 英文全称 | 本页含义 |
|---|---|---|
| RUA | Robot-Use Agent | 以闭环反馈驱动机器人使用的智能体 |
| VLA | Vision-Language-Action | 从视觉和语言生成动作的模型或策略 |
| SFT | Supervised Fine-Tuning | 基于示范或教师轨迹的监督微调 |

## 为什么重要

看同一分数前先问：基准用哪些布局？模型是否在目标套件上训练？世界是否暂停？这个数字是阶段分、成功率还是单步时间？

## 核心原理

```mermaid
flowchart LR
  A["冻结模型 + 外壳"] --> B["开源模型后训练"]
  B --> C["动作与推理接口提速"]
  A --> D["灵巧技能和本体适配"]
  C --> E["分段计时、对齐评测"]
  D --> E
```

箭头表示阅读顺序，不是论文继承关系。

### 16 项主线（独立详情）

| 分组 | 详情 | 关注点 |
|---|---|---|
| 冻结外壳 | [OpenRUA](../entities/paper-openrua.md) | ROS 2 工作区 |
| 冻结外壳 | [Democratizing RUA / uni-robot-agent](../entities/paper-uni-robot-agent.md) | 开放权重模型与统一工具 |
| 冻结外壳 | [JustRUA](../entities/paper-justrua-robot-use-agents.md) | 逐项改变外壳以归因 |
| 冻结外壳 | [UniCraft](../entities/paper-unicraft.md) | 规范场景几何和本体适配 |
| 原生与训练 | [PEAR](../entities/paper-pear-robot-use-rl.md) | 仿真闭环强化学习 |
| 原生与训练 | [Neso](../entities/paper-neso.md) | 强化学习与蒸馏 |
| 原生与训练 | [Fast-RUA](../entities/paper-fast-rua.md) | 工具接口与后训练 |
| 原生与训练 | [PyRUA-Coder 1.0](../entities/paper-pyrua-coder.md) | 代码及行间语义提示 |
| 原生与训练 | [SPAR](../entities/spar-robot-use-agent.md) | 继续预训练、联合 SFT 与 RL |
| 调度与输出 | [FlashRUA](../entities/paper-flashrua.md) | 动作队列与抢占 |
| 调度与输出 | [SpecRUA](../entities/paper-specrua.md) | 只读工具预取 |
| 调度与输出 | [RoboLive](../entities/paper-robolive-latent2target.md) | 注意力探针与深度定位 |
| 调度与输出 | [Unified-RUA](../entities/paper-unified-rua.md) | 并行解码轨迹系数 |
| 灵巧和人形 | [Demo2Skill](../entities/paper-demo2skill.md) | 视频转可验证动作 |
| 灵巧和人形 | [ParseToBody / SParseToBody](../entities/paper-sparsetobody.md) | 稀疏指令与现成全身控制器 |
| 灵巧和人形 | [AgentDexSpan](../entities/paper-agentdexspan.md) | 接触技能与逐手后端 |

### 前史、演示、外围项目和资源

| 类型 | 独立详情 |
|---|---|
| 思想源头 | [SayCan](../entities/paper-saycan.md) |
| 思想源头 | [Code as Policies](../entities/paper-pai-2209-07753-codeaspolicies.md) |
| 思想源头 | [ProgPrompt](../entities/paper-agentic-2209-11302.md) |
| 前史 | [CaP-X / CaP-Bench](../entities/paper-agentic-2603-22435.md) |
| 前史 | [ASPIRE](../entities/paper-agentic-2607-00272.md) |
| 前史 | [RoboDojo](../entities/robodojo.md) |
| 前史 | [ETA / OpenETA](../entities/paper-agentic-2608-03924.md) |
| 评测 | [Claude plays robotics / Embody](../entities/anthropic-embody.md) |
| 演示 | [Waddle](../entities/article-waddle-robot-use.md) |
| 演示 | [Robocurve](../entities/robocurve.md) |
| 评测 | [RoboProbe](../entities/paper-roboprobe.md) |
| 命名 | [Isola 的原文](../entities/article-isola-robot-use-agents.md) |
| 前史 | [Show-Harness](../entities/paper-show-harness.md) |
| 前史 | [Agent as Policy](../entities/paper-agentic-2609-12541.md) |
| 评测 | [Galbot Astra 评估](../entities/paper-galbot-astra-embodied-policies.md) |
| 相关工具 | [ORA](../entities/ora-open-robot-use-agents.md) |
| 安全 | [SafeHarness](../entities/paper-agentic-2609-20822.md) |
| 评测 | [RUA Leaderboards：逐样本与实时分榜](../entities/rua-leaderboards.md) |
| 评测 | [RUABench：四档动态操作时钟](../entities/paper-ruabench.md) |
| 资源 | [Awesome Robot Use Agent](../entities/awesome-robot-use-agent.md) |
| 资源 | [Awesome RUA Papers](../entities/awesome-rua-paper.md) |
| 训练 | [verl](../entities/verl-vla.md) |
| 训练 | [slime](../entities/slime-rl-training.md) |
| 推理 | [LMCache](../entities/lmcache-kv-cache.md) |

## 工程实践

- 复现前固定任务版本、随机种子、观测通路、可调用工具、安全限制、暂停规则和预算。
- 分开报每轮推理、工具调用、排队、执行和整回合完成时间；训练成本拆开教师采集、预训练、SFT、RL。

## 局限与风险

图谱收录正文独立讨论、资源清单列出的 RUA 工作和专门指出的基础设施。模型 API、算法缩写和基准子集只是实验条件，不再复制项目节点；索引库中转链不递归收录。

## 关联页面

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)

## 参考来源

- [原文核对与全量映射](../../sources/blogs/embodied-rua-three-months-2026-12-15.md)

## 推荐继续阅读

先对照 RoboProbe 与 PEAR，再读 FlashRUA 和 SpecRUA，区分控制协议变化、模型训练和调度优化。
