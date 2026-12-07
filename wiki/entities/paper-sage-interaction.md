---
type: entity
project_id: sage-interaction
arxiv: "2612.02084"
code: https://github.com/InternLM/Sage-Interaction
tags: [paper, shanghai-ai-lab, audio, video, agent]
status: complete
updated: 2026-12-07
summary: "上海人工智能实验室的 9B 音视频交互模型把实时听说与慢任务后台委派拆开，结果用工具事件回流当前会话；公开模型、语音演示代码及 SFT 入口。"
sources:
  - ../../sources/papers/sage-interaction-arxiv-2612-02084.md
  - ../../sources/repos/internlm-sage-interaction.md
original:
  - ../../sources/papers/sage-interaction-arxiv-2612-02084.md
related:
  - ../methods/humanoid-voice-interaction.md
  - ../methods/agent-tool-use-interface.md
---

# Sage-Interaction：支持智能体任务委派的全模态交互模型 / Sage-Interaction, an Omni Interaction Model with Agentic Task Delegation

## 一句话定义

Sage-Interaction 把持续听说的前台和耗时任务的后台分开：前台可边交流边异步委派，后台完成后把结构化结果送回同一会话。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文中的用途 |
|---|---|---|
| SFT | Supervised Fine-Tuning | 用带动作标注的交互轨迹进行监督后训练 |
| TTS | Text-to-Speech | 将前台回复转成流式语音 |
| TOR | Turn-taking Response Score | FD-Bench v1 的轮次交接响应评分 |
| PAUC | PAUC（论文采用的指标名） | ProactiveVideoQA 的主动视觉应答得分 |

## 核心信息

- 上海人工智能实验室，Luxin Xu 等；论文 v1 于 2026-12-01 提交。官方仓库记载 9B 模型与演示在 11 月 23 日先行发布，论文及 SFT 代码于 12 月 2 日发布。
- 基于 MiniCPM-o 4.5。全双工的重点是播报时仍能处理输入、识别插话与简短附和，而不是只缩短传统轮流说话的等待。
- 官方 GitHub 提供语音演示和 SFT 入口，并链接 9B 权重；不是 SageVLA，未测机器人动作策略。

## 为什么重要

实时语音的响应时间与后台找资料、推理或计算的完成时间不是一回事。让短回应和长任务分别执行，可减少对话卡住，也允许用户在任务未完成时继续澄清。但系统仍需区分任务接收、执行成功和结果播报。

## 方法与核心原理

1. 前台接收分块音视频输入，选择继续听、说话或委派。委派时产生带查询内容的结构化请求，而不是把模型输出直接当作对用户的语音。
2. 后台独立执行慢任务。完成或出错时以工具事件返回，前台在会话中整合结果。
3. 训练用多角色生成的场景轨迹监督动作决策，并混合公开视频任务。保留音视频编码器，后训练语言模型、重采样层和相关 TTS 部分。语音用不同动作权重和辅助分类，稀疏主动视频用 focal 加权以缓解“持续听”占多数的问题。

```mermaid
flowchart LR
    A["分块音视频输入"] --> F["前台选择交互动作"]
    F --> L["继续监听"]
    F --> S["生成语音回复"]
    F --> D["提交结构化委派"]
    D --> B["后台异步执行"]
    B --> T["结果或错误作为工具事件返回"]
    T --> F
```

## 工程实践

- 复用官方语音演示时，本地模型推理和外部后台是两套依赖；远程后台会收到委派查询。接入生产时应明确允许发送的内容、任务超时和重复请求处理，并把外部操作的授权放在模型之外。
- 验收分别记录轮次接管延迟、提醒到播音的延迟、委派成功率、后台完成时间，以及用户插话后的恢复。不要用一个 1.02 秒数字代替这些指标。
- 发布资产核验为静态检查，未运行模型。仓库的 SFT 要求自备 JSONL，不能仅凭源码和模型权重复现完整训练数据。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant Client as 浏览器麦克风与播放器
    participant Gateway as WebSocket 网关
    participant Worker as Sage 推理进程
    participant Queue as 当前会话投递队列
    participant Backend as 兼容 API 后台
    Client->>Gateway: 推送音频块
    Gateway->>Worker: 转发实时会话
    Worker->>Backend: 异步提交合法委派查询
    Worker-->>Gateway: 继续处理输入或流式回复
    Gateway-->>Client: 转发会话事件及音频
    Backend-->>Worker: 返回结果或错误
    Worker->>Queue: 投递带任务标识的工具事件
    Queue-->>Worker: 下一轮注入工具结果
    Worker-->>Client: 经网关播报或继续监听
```

## 实验与评测

| 评测 | 作者结果 | 如何解读 |
|---|---|---|
| FD-Bench v1.5／v1 | v1.5 连续交互平均 80.73；v1 轮次接管 1.29 s | 质量与延迟来自不同版本，不是同一指标 |
| Daily Delegation | 委派 F1 80.47，质量 4.13/5 | F1 衡量委派决策，不是所有外部任务完成率；质量并非表中最高 |
| Time Speak | F1 85.96，提醒到开口 1.02 s | 不是后台任务耗时；同表最佳 F1 90.61 |
| 视频 | Charades mIoU 21.6、ProactiveVideoQA PAUC 42.3；7 项中 4 项领先该表对照 | 主动应答时机与视频问答精度不等同 |

## 对比

与同表的 MiniCPM-o 4.5 相比，Sage-Interaction 在多项视频理解评测中改善，LVOmniBench 从 34.3 到 40.5，但 Realtime-Venus 在另三项视频基准仍领先。选型时看重的是边听边说、何时委派、何时回报，不能用单一问答准确率代替这些决策质量。

## 局限

论文主要评估会话与问答，没有证明可安全驱动机器人、保证后台任务执行或达到毫秒级控制。秒级响应、外部 API 可用性和部分合成训练轨迹都影响落地表现；评测不能代替验证隐私、授权和长时间会话稳定性。

## 结论

这项工作的可借鉴点是把实时交互节奏与后台任务耗时分开训练、实现和验收，再用明确的事件回填会话。实际部署时，应单测委派后用户还能否打断，以及结果能否在恰当的轮次回来。

## 关联页面

- [人形机器人语音交互](../methods/humanoid-voice-interaction.md)：区分低延迟播报、插话处理与动作控制。
- [智能体工具使用接口](../methods/agent-tool-use-interface.md)：对照结构化委派、权限边界与结果回填。

## 参考来源

- [论文全文与证据索引](../../sources/papers/sage-interaction-arxiv-2612-02084.md)
- [官方实现、部署与权重](../../sources/repos/internlm-sage-interaction.md)

## 推荐继续阅读

- [论文 §4–6](https://arxiv.org/html/2612.02084v1)：分开看训练损失、系统事件回路与评测。
- [官方演示文档](https://github.com/InternLM/Sage-Interaction/tree/faa38320305479696155fbbc883012567d638c68/demo)：核对网关、推理进程和后台配置。
