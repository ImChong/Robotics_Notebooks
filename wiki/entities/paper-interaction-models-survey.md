---
type: entity
project_id: interaction-models-survey
arxiv: "2612.51085"
project: https://interaction-models.github.io/
tags: [paper, survey, full-duplex, human-robot-interaction, speech, multimodal, agents, tsinghua, zju, eth]
institutions: [tsinghua, zju, eth]
authors: ["Chengbin Liang", "Borui Kang", "Jianan Shi", "Yukun Cui", "Yueran Zhong", "Chunxun Zhang", "Qizhen Wang", "Hangjie Yuan", "Zixiang Zhao", "Qi Zhu", "Zhijin Qin", "Tao Feng", "Minlie Huang"]
status: draft
updated: 2027-01-02
summary: "Interaction Models 综述以全双工实时交互统一语音、视听感知与生成及 Agentic 执行，归纳 84 模型、24 数据集、75 基准，区分轮次管理、任务完成与结果实际交付。作者资源仓库暂不可读。"
original:
  - ../../sources/papers/interaction_models_arxiv_2612_51085.md
  - ../../sources/sites/interaction-models-survey.md
sources:
  - ../../sources/papers/interaction_models_arxiv_2612_51085.md
  - ../../sources/sites/interaction-models-survey.md
related:
  - ../methods/humanoid-voice-interaction.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/robot-agent-harness.md
  - ./paper-amphionlive.md
  - ./article-shao-full-duplex-2027.md
  - ./paper-live-rua.md
---

# Interaction Models｜全双工语音、视听与 Agentic 交互综述

[原论文](https://arxiv.org/abs/2612.51085v1) · [官方项目时间线](https://interaction-models.github.io/) · [作者资源列表（访问未确认）](https://github.com/Chengbin-Liang/Awesome-Interaction-Models)

## 一句话定义

以持续接收新信息并据此调整正在发生的沟通和任务为目标，统一语音对话、实时视听、同步输出和智能体执行；核心不是只缩短首 token 延迟，而是及时更新正确的行为。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ASR | Automatic Speech Recognition | 语音转文字 |
| TTS | Text-to-Speech | 文字到语音 |
| SFT | Supervised Fine-Tuning | 监督微调 |
| GRPO | Group Relative Policy Optimization | 组相对策略优化 |
| FDB | Full-Duplex-Bench | 全双工交互评测 |
| FIR | False Interruption Rate | 不必要中断率 |

## 为什么重要

机器人语音前台可以听到用户新增约束或观察场景变化时，后端仍可能在执行旧任务。停播、等待、取消、执行变更及物理停止不是等价操作。交互时序、任务状态、传感器证据和交付状态必须分开记录。

## 核心机制

论文 §2–6 区分四个研究方向：语音轮次、视听感知、视听生成、智能体动作（动作可叠加）。语音架构中的级联、Thinker–Talker、统一骨干与是否双工是不同维度。训练需要时间对齐输入、用户 cue、产生与播放输出及工具调用轨迹；数据不得用未来纠正信息作为此前决策的可见输入。

```mermaid
flowchart TD
    A["连续音频与视频"] --> B["时间对齐、上下文与任务状态"]
    B --> C["前台交互决策：等待、继续、响应、让话"]
    C --> D["语音 / 视觉生成与播放控制"]
    C --> E["直接工具调用或委派"]
    E --> F["后端执行与环境状态"]
    F --> G["任务结果版本检查"]
    G --> B
    D --> H["实际播放与交付回执"]
    H --> B
```

## 源码运行时序图

不适用：本论文是综述，不是实现某一模型或运行框架；官网确认 GitHub 为论文列表，但目前不能访问其正文。上图为论文架构归纳，不是运行时代码。

## 工程实践

对人形机器人可借鉴论文 §6 的任务身份、版本及异步回执。每次修改独立记录发起时点、最新意图、工具调用与返回、外部结果和实际播放；读操作可预取、写操作须按授权边界；结果过期时不能错误报告。前台低延迟不等价地面实体控制频率；机器人控制层的独立安全状态、停稳与反馈需要另行验证。

## 评测与结果

官网的 84 个时间线模型、24 数据集、75 基准是综述范围，并非统一复测；Table 6–8 针对输入、响应内容、话权、主动性、记忆、恢复、调用和环境终态拆分。

| 引用研究 | 综述报告的结果与范围 |
|---|---|
| Lychee-FD，闭环 HumDial-FDBench 中文子集 | 让话率85.3→95.9%，backchannel误停50.5→12.8%（仅cue到来时仍说话的样本） |
| Sophon-Realtime v2，Big Bench Audio | accuracy98.1→97.6%，首声音5.58→1.22s，真正口头答案5.6→12.5s（中位） |
| Joi-Bench-Task | 5模型140例各自评测，提问后恢复平均49%、暂停后74%；新增项都报告不意味着所有结果完整 |
| SALMONN-duo | 委派比71.8→62.7%，成功63→64%，同时两项安全指标变差 |

全部为综述所引各来源报告，无统一实验配置，不作为跨模型排行榜或本项目独立实测。

## 对比

[AmphionLive](./paper-amphionlive.md) 提供实时语音前端及异步委派案例；[LiveRUA](./paper-live-rua.md) 是固定规划器的实时机器人异步事件框架。两者时间边界和任务验收需分别量测。综述和 [全双工2027文章](./article-shao-full-duplex-2027.md) 一同提供研究分类，不提供统一模型或安全证明。

## 结论

真正全双工智能体的关键是任务执行、沟通和实际交付都能对最新状态保持一致。评价时分别测量停止、有效回答、外部动作完成、漏报和恢复；短延迟不应掩盖错误触发和未完成任务。

## 局限与风险

综述引用研究的模型、硬件、测试窗口和协议不等；部分表按公开作者口径记录，不能当独立复现。未逐篇核读187条引文。原论文44页和官网可读，但配套 GitHub Awesome List 无法取得，保留草稿，不能确认其许可或内容。

## 关联页面

- [人形机器人语音交互](../methods/humanoid-voice-interaction.md)
- [工具调用接口](../methods/agent-tool-use-interface.md)
- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [AmphionLive](./paper-amphionlive.md)
- [全双工2027](./article-shao-full-duplex-2027.md)
- [LiveRUA](./paper-live-rua.md)

## 推荐继续阅读

- [官方可交互模型时间线](https://interaction-models.github.io/#timeline)
- [原文 Table 6–8](https://arxiv.org/pdf/2612.51085v1)

## 参考来源

- [论文归档](../../sources/papers/interaction_models_arxiv_2612_51085.md)
- [项目页与资源仓核查](../../sources/sites/interaction-models-survey.md)
