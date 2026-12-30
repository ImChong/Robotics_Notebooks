---
type: entity
project_id: article-shao-full-duplex-2027
project: https://yiwenshaostephen.github.io/yiwenshao.github.io/blog/full-duplex-2027/
tags: [blog, full-duplex, speech, hri, robot-use-agent, agentic-robotics]
status: complete
updated: 2026-12-31
summary: "Yiwen Shao 将全双工交互视为独立于异步任务推理的前台能力，讨论六条研究路线与机器人三时钟编排。"
original: ../../sources/blogs/shao-full-duplex-2027.md
sources:
  - ../../sources/blogs/shao-full-duplex-2027.md
related:
  - ../methods/humanoid-voice-interaction.md
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ./minicpm-o-5-5.md
  - ./paper-moshi-speech-text-realtime-dialogue.md
  - ./openai-skydive.md
  - ./tutor-intelligence-skydive.md
---

# 全双工是下一个 ReAct？2027 年六条研究路线（Yiwen Shao）

[作者英文原文](https://yiwenshaostephen.github.io/yiwenshao.github.io/blog/full-duplex-2027/) · [作者中文版](https://yiwenshaostephen.github.io/yiwenshao.github.io/blog/full-duplex-2027-zh/)

## 一句话定义

作者认为持续听说的交互模型与可异步推理、执行工具的后台模型应解耦，并以双向编排连接到视觉、电脑与机器人；这是 2026-12-24 的技术展望，不是已验证的统一行业标准。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| ASR | Automatic Speech Recognition | 语音识别 |
| TTS | Text-to-Speech | 语音生成 |
| VAD | Voice Activity Detection | 人声活动检测 |
| AV2A | Audio-Visual to Audio | 音视频输入、语音输出 |
| AV2AV | Audio-Visual to Audio-Visual | 音视频双向输出输入 |
| GUI | Graphical User Interface | 图形界面 |
| ReAct | Reasoning and Acting | 推理与行动交替的智能体方法 |

## 为什么重要

普通轮流对话即使能停止播报，也不意味着后台任务或机器人运动会被撤销。人机协作系统需要感知、对话、任务意图与执行反馈并行，才能让变更在正确层级生效。前台对话的响应速度不能代表物理技能的控制频率。

## 核心原理

| 方向（原文六章） | 作者讨论的挑战 |
|---|---|
| 交互基准 | 区分轮次、停顿、插话、短反馈，多轮工具/多说话人/视觉/闭环任务的交互能力 |
| 垂直场景 | 同传、多人协作、音乐等实时并行输出；细分能力是否能迁移至基础模型 |
| 双向可控编排 | 前台委派，后台返回进度/结果之外也能改变前台行为；区分控制消息和结果 |
| 多模态 | AV2A 需要对无声视觉事件及时且不过度响应；AV2AV 增加音视频生成同步 |
| 电脑操作 | 纠正到达时如何处理中途执行的操作，如何评测交互而非只看最终完成 |
| 机器人 | 语音、任务推理与电机控制三个时钟，动作有不可逆后果，现场反馈不可省略 |

原文将语音路线分为级联、端到端但外部轮次检测与原生全双工，并举 [Moshi](paper-moshi-speech-text-realtime-dialogue.md) 为例。上述分类是作者的分析框架，不应据此断言所有同名 realtime/live 产品架构相同。

## 流程总览

以下重绘是根据文章图1与图4的抽象，结合机器人执行边界做的工程解读，非公开模型源码结构。

```mermaid
flowchart LR
  U["人类语音与视频"] <--> S1["System 1 持续交互"]
  S1 <-->|"委派、更新、进度、结果"| H["异步 Harness"]
  H <--> S2["System 2 任务推理"]
  H --> E["受限技能执行接口"]
  E --> C["机器人本地控制层"]
  C --> F["传感器与实际执行状态"]
  F --> E
  E --> H
```

## 工程实践

- 对话打断不等于任务取消；任务取消也不等于机械系统已经停止。按层记录是否接收变更、旧指令实际是否执行、状态反馈是否确认。
- 文章图1独立 HTML 用 delegate/update/cancel/progress/result 示例事件和 80 ms 帧时钟表达异步通信；时长是作者明确标注的示意值，不是实测语音或控制指标。
- 机器人上将语音对话模型、任务规划与已有运动控制器分离，保留本地安全约束及独立停止机制。评测可以分别报告交互响应、任务进展、用户纠正后执行状态，以及最终任务结果；不把文字反馈当成真机状态确认。
- 原文引用 Figure Helix 7–9 Hz / 200 Hz 的分层例子。原文的 System 1/2 是交互模型与后台推理的分工，不等同 Helix 的策略层/高层模型命名。不能由语音时钟推导真机执行频率。

## 局限与证据

作者引用 Artificial Analysis 2026-12-24 榜单截图，声称 33 款中 22 款在 91% 或以上，所用仅 Full-Duplex-Bench v1/v1.5 子集；v2/v3 分别扩充多轮与工具使用。数字属于该文章快照与解读，不是本次独立重算或当前榜单。作者还引用 [VITA-E](https://arxiv.org/abs/2510.21817)、[Skydive-Neo](https://arxiv.org/abs/2612.36607)，这些论文不是本文新实验。文章图5/6为 X 视频嵌入图注，本次没有播放视频。作者的 2027 年走向预测、垂直市场判断不能视为已经发生。

## 结论

对于机器人，最有参考价值的是交互层与物理执行层的明确契约，而不是将语音模型直接当作运控策略。应用层应独立验证纠正、取消、任务完成和真实停止结果；现有博客不提供可运行的机器人全双工实现。

## 关联页面

- [MiniCPM-o 5.5](./minicpm-o-5-5.md)：2026-12-29 发布权重与推理入口，实际 spoken/non-spoken 槽和跨单元工具交互是该展望的后续实物对照；注意调用验收与真机物理效果的不同。

- [人形语音交互](../methods/humanoid-voice-interaction.md)
- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [Moshi](paper-moshi-speech-text-realtime-dialogue.md)
- [OpenAI Skydive](openai-skydive.md)
- [Tutor Intelligence Skydive](tutor-intelligence-skydive.md)

## 参考来源

- [原文归档](../../sources/blogs/shao-full-duplex-2027.md)

## 推荐继续阅读

- [作者原文](https://yiwenshaostephen.github.io/yiwenshao.github.io/blog/full-duplex-2027/)
- [人形语音交互与机器人执行接口](../methods/humanoid-voice-interaction.md)
