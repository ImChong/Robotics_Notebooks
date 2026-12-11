---
type: entity
project_id: salmonn-duo
arxiv: "2609.34247"
tags: [paper, speech, agent, full-duplex, tsinghua, bytedance]
status: complete
updated: 2026-11-30
summary: "把持续监听和讲话的全双工前端与异步文本后端分开，让前端按需委派并在交谈中接回结果。"
sources:
  - ../../sources/papers/salmonn-duo-arxiv-2609-34247.md
original:
  - ../../sources/papers/salmonn-duo-arxiv-2609-34247.md
related:
  - ../methods/humanoid-voice-interaction.md
  - ../methods/agent-tool-use-interface.md
  - ./paper-moshi-speech-text-realtime-dialogue.md
---

# SALMONN-duo：全双工语音智能体的自适应双系统协同 / Adaptive Dual-System Coordination for Full-Duplex Voice Agents

## 一句话定义

全双工语音模型继续听和说，只把需要查证、推理或调用工具的请求交给异步后端，结果返回后结合当前对话作答。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ASR | Automatic Speech Recognition | 从流式音频构造文本对话历史 |
| SFT | Supervised Fine-Tuning | 教前端识别哪些题需要委派 |
| GRPO | Group Relative Policy Optimization | 权衡任务正确性、规则遵守和委派成本 |
| QA | Question Answering | 单轮或多轮知识问答 |

## 为什么重要

用户插话、补充条件和后台任务完成可能同时发生。交互前端持续在线，慢任务不必阻塞收音；但能继续对话不等于后台更快，也不自动解决旧结果或误操作。

## 核心原理与方法

- S1 由 SALMONN-omni 初始化，去掉显式回声流，保留 80 ms 时间块。80 ms 是模型的处理粒度，不是首次有用回复的实测延迟。
- S1 开始应答时可先发委派标记。S2 根据委派当时的文本上下文快照理解意图，查询或调用工具；S1 同时继续互动，异步结果到来后插入后续时间块。
- 用前端多次答题的正确性生成知识边界监督；再用 GRPO 调整委派取舍。知识问答与任务对话的奖励不完全相同，任务对话中未实际使用工具的委派可受惩罚。

```mermaid
flowchart LR
  A["用户连续语音"] --> S["S1 全双工前端"]
  S --> D{"需要委派？"}
  D -->|否| R["直接应答"]
  D -->|是| T["上下文快照给 S2"]
  D -->|是| U["继续听与回应"]
  T --> B["异步查询或调用工具"]
  B --> S
  U --> S
```

## 实验与评测

| 设定 | 作者结果与限制 |
|---|---|
| 口语 TriviaQA（表 2） | 80.2% 正确、25.0% 委派；SALMONN-omni 67.1% 正确。语音智能体数字使用仿真的 1.5、2.0、2.5 秒参考返回延迟取平均。 |
| 多轮知识问答（表 3） | SALMONN-duo 平均 56.2% 正确、61.9% 委派；MoshiRAG 为 54.3%、95.6%。测试最后一轮时提供前几轮真实上下文，不等于完全自主的长对话表现。 |
| 定制 τ-Voice（表 5） | SFT 的整体 Pass@1 为 57.0%、委派 48.1%；含成本和安全奖励的 GRPO 为 64.0%、委派 62.7%；始终委派的 SFT 为 65.0%、委派 100%。成本奖励相对只加安全奖励降低委派，但幻觉率从 0.62 回升到 0.72。 |
| 合成插话问题（表 6） | 成本感知 GRPO 将排序遵从率从 81.9% 提到 87.8%，插话答题正确率则从 77.2% 降至 74.7%。 |

## 对比

[Moshi](./paper-moshi-speech-text-realtime-dialogue.md) 是全双工会话底座；论文表 2、3 的 MoshiRAG 则是单独的检索增强对照，不能当作同一个系统。SALMONN-duo 讨论的是在维持语音交互的同时，要不要把本轮交给后端。

## 工程实践

工程落地时应把语音确认、首段有效信息和任务真正完成的延迟分开测；对迟到结果识别新旧意图，执行有副作用的操作前重新核对授权。以上是部署建议，不是论文已证明的能力。

### 源码运行时序图

**不适用**：已核对 arXiv:2609.34247 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 局限与风险

主结果默认后端有真实对话文本；附录 D.4 在 HotpotQA 改用 ASR 后最终正确率由 46.0% 降至 40.3%。后端延迟按实验假设模拟，定制任务修改了原基准的插话等设置，不能推断实际噪声场景或生产政策合规。论文称开源，但未核验到 duo 专用源码或权重，因此不补写源码运行时序图。

## 结论

按需委派能减少无谓后台调用，但正确性、完成速度、插话顺序和规则遵守需要分开验收。

## 关联页面

- [人形机器人语音交互](../methods/humanoid-voice-interaction.md)：分清连续的语音交互与后端任务处理。
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：将工具结果、任务状态和用户确认作为不同消息。
- [Moshi](./paper-moshi-speech-text-realtime-dialogue.md)：了解全双工对话底座。

## 参考来源

- [论文与开放状态归档](../../sources/papers/salmonn-duo-arxiv-2609-34247.md)

## 推荐继续阅读

- [论文 HTML：§3、表 5 与附录 D](https://arxiv.org/html/2609.34247v1)
