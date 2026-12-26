---
type: entity
project_id: cmu-11768-ai-agents
project: https://www.cmu-agents.com/
tags: [course, cmu, ai-agent, agent-harness]
status: complete
updated: 2026-12-26
summary: "2026 秋季 21 份公开课件、1220 页，涵盖从 Agent Harness、工具与记忆到训练、评测、安全、搜索与规划的完整工程教学序列。"
original:
  - ../../sources/courses/cmu-11768-ai-agents.md
sources:
  - ../../sources/courses/cmu-11768-ai-agents.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ./cmu-11768-assignment-1-harness.md
  - ./cmu-11768-assignment-2-evaluation.md
  - ./cmu-11768-assignment-3-scottyrl.md
  - ../methods/robot-agent-harness.md
  - ./stanford-cs329z-engineering-ai-agents.md
---

# CMU 11-768: AI Agents · 卡内基梅隆大学 AI 智能体

## 一句话定义

2026 秋季 21 份公开课件、1220 页，涵盖从 Agent Harness、工具与记忆到训练、评测、安全、搜索与规划的完整工程教学序列。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 提出工具动作或生成文本 |
| SFT | Supervised Fine-Tuning | 监督微调 |
| RL | Reinforcement Learning | 以环境反馈优化策略 |
| MCP | Model Context Protocol | 工具与服务接入协议 |
| DAG | Directed Acyclic Graph | 任务依赖图 |

## 为什么重要

相比只会调用模型 API 的教程，11-768 把智能体优化拆成三个可测试层：执行 Harness、验证反馈、更新策略。对具身智能工程师而言，这正对应任务层技能契约、独立物理核验、依据环境反馈的后训练；课程不是机器人控制代码库，不能替代运动控制实时层。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 卡内基梅隆大学（Carnegie Mellon University） |
| 课程 | 11-768，2026 秋季，Daniel Fried、Graham Neubig |
| 一手入口 | [官方课程主页](https://www.cmu-agents.com/) · [课程 GitHub 组织](https://github.com/cmu-agents) · [视频播放列表](https://www.youtube.com/playlist?list=PLSN0qpDfUvTM) |
| 公开资料 | 21 个课件 PDF、1220 页；75 条 readings 和 423 条 references，498 条记录、453 个去重链接 |
| 阅读边界 | 逐页读取 PDF 可提取正文、公式、表格、图注、附录；未逐图复核图像内文字，未完整看视频或逐篇读 453 条引用 |
| 三份作业 | Assignment 1 Harness、Assignment 2 Evaluation、Assignment 3 ScottyRL；公开起步仓库，无明确 LICENSE，非完整可直接训练产物 |

## 流程总览

```mermaid
flowchart LR
  A["任务、环境、工具契约"] --> B["Harness 执行并记录轨迹"]
  B --> C["独立终态与过程评测"]
  C --> D["定位模型、工具或环境失效"]
  D --> E["改编排与技能"]
  D --> F["监督微调或强化学习"]
  E --> B
  F --> B
  C --> G["权限、审计与可靠性门禁"]
```

这是课程整体知识与作业的学习关系，不代表一个将三仓库直接串联运行的工程项目。

## 21 份讲义怎么学

| 课件 | 主题 | 学完应能回答的问题 |
|---|---|---|
| 1–5 | 基础、工具调用、上下文、技能、规划 | 工具接口怎样验证权限和状态？上下文缩短为何可能破坏精确前缀？何时需要动态规划？ |
| 6–7 | 代码和 Computer Use | 下一动作预测匹配不等于整个任务成功；如何验证环境终态及副作用？ |
| 8–12 | SFT、RL 基础、深度研究、进阶 RL、RL Systems | 哪些 token 是策略输出、哪些是观测？为何需要组基线、重要性比与陈旧度门限？ |
| 13–15 | 安全、OpenHands、编排监控 | 模型提议行为与实际权限怎样隔离？如何用 checkpoint、独立回放与错误聚类审计？ |
| 16–18 | 人类工作、多智能体、协作 | 多智能体并非必然更好；如何处理依赖、共享证据和人的理解/满意度？ |
| 19–21 | 轨迹搜索、搜索规划、可信智能体 | pass@k 与最终选择器的成功有何不同？想象未来如何校验？怎样建立可校准的自主权？ |

[完整逐讲 PDF 链接、页数和核读摘要](../../sources/courses/cmu-11768-ai-agents.md)。

## 工程实践：三份独立作业

1. [Assignment 1](./cmu-11768-assignment-1-harness.md)：搭建 ReAct 执行循环，工具契约和上下文压缩。
2. [Assignment 2](./cmu-11768-assignment-2-evaluation.md)：评估模型轨迹、MCC 与 Harbor 确定性评分器。
3. [Assignment 3](./cmu-11768-assignment-3-scottyrl.md)：训练 token 级策略，GRPO 和异步队列、分离采样版本与更新。

在机器人项目中，可把第二份作业的 oracle、NOP、错误解与验证器误接受对照迁移到仿真抓放：正确放置应通过，抓空应失败，移动到目标附近但未放稳是特意设定的反例。继承任务评分前需测量真实物理终态、时间戳、取消与安全边界。

## 源码运行时序图

**不适用：** 课程首页是导航与讲义，不提供联合执行程序。三个作业的实际入口和源码运行时序分别记录在各自节点。

## 局限与风险

- 课程数据包含 14 个带官方 playlist 参数的具体视频链接，并有两个独立视频地址；完整播放列表实际条目数未独立确认，不能把 21 份讲义说成 21 支已验证公开视频。
- 讲义中的实验数字属于被引用研究，不能视作本课程自行复现或机器人真机结果，例如通信团队在某些基准低于独立采样，不代表多智能体普遍无益。
- 三个作业均保留学生 TODO；仓库未见 LICENSE，不得声称明确开源授权。未运行外部模型、付费 GPU 或 Docker 全量实验。

## 关联页面

- [智能体基准评测](../methods/ai-benchmark-evaluation.md)

- [CMU 11-768 Assignment 1 · 构建 Agent Harness](./cmu-11768-assignment-1-harness.md)
- [CMU 11-768 Assignment 2 · 数据可视化智能体评测](./cmu-11768-assignment-2-evaluation.md)
- [CMU 11-768 Assignment 3 · ScottyRL 智能体强化学习](./cmu-11768-assignment-3-scottyrl.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [Stanford CS329Z](./stanford-cs329z-engineering-ai-agents.md)
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [官方原始资料核对](../../sources/courses/cmu-11768-ai-agents.md)

## 推荐继续阅读

- [CMU 官方课程](https://www.cmu-agents.com/)
