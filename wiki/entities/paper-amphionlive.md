---
type: entity
project_id: amphionlive
arxiv: "2612.13684"
project: https://amphionlive.github.io/
code: https://github.com/AmphionTeam/AmphionLive
weights: https://huggingface.co/AmphionLive/AmphionLive-1.0-9B
tags: [paper, full-duplex, speech, agent, hri, cuhk-shenzhen]
status: complete
updated: 2026-12-28
summary: "AmphionLive 在 80 ms 决策时钟上以 Thinker、独立 TTS 和让话检测实现全双工语音前端，支持异步委派；开源语料、模型及多种编码智能体插件。"
related:
  - ../methods/humanoid-voice-interaction.md
  - ../methods/agent-tool-use-interface.md
  - ./paper-moshi-speech-text-realtime-dialogue.md
  - ./paper-fast-rua.md
original:
  - ../../sources/papers/amphionlive-arxiv-2612-13684.md
sources:
  - ../../sources/papers/amphionlive-arxiv-2612-13684.md
---

# AmphionLive：开放的全双工语音交互智能体

[论文 v1](https://arxiv.org/abs/2612.13684v1) · [项目](https://amphionlive.github.io/) · [代码](https://github.com/AmphionTeam/AmphionLive) · [模型](https://huggingface.co/AmphionLive) · [EmiliaDuplex 数据](https://huggingface.co/datasets/AmphionLive/EmiliaDuplex)

## 一句话定义

用连续听说的低延迟语音前端接管对话和工具路由，把复杂工作异步交给保留原有权限与上下文的后台智能体。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| ASR | Automatic Speech Recognition | 流式语音编码与识别 |
| TTS | Text-to-Speech | 独立流式语音合成 |
| LoRA | Low-Rank Adaptation | 保留文本底座的低秩适配 |
| AEC | Acoustic Echo Cancellation | 麦克风回声消除 |
| FDB | Full-Duplex-Bench | 全双工对话评测 |

## 为什么重要

语音前端与耗时任务分离能够缩短感知响应并保持任务执行完整，适用于机器人交互，但后台规划、执行和硬件停机仍需独立设计。

## 核心信息

| 项目 | 一手依据 |
|---|---|
| 团队 | Amphion Technology、香港中文大学（深圳） |
| 作者 | Jiaqi Li、Yutong Bian、Yanglin Zhang、Zihao Wang、Wancheng Niu、Luoyuan Zhang、Junjie Ma、Yingda Shen、Yuxiang Wang、Zhizheng Wu |
| 前端 | Qwen3 0.6B/1.7B/4B 或 MiMo-V2.6-Distill-Qwen-9B；Nemotron 3.5 0.6B ASR |
| 时钟 | 80 ms 每帧、12.5 Hz 决策；160 ms Talker 语音 patch |
| 语料 | 55.8k 小时合成双声道，2.42M 会话、10 种语言；过滤后 46.5k 小时；发布卡另有 2,869,488 行（含过滤、验证及增广），不是原文基础会话数 |
| 开放 | Apache-2.0 代码、1.0 四种 Thinker 与独立 Talker、EmiliaDuplex；1.1-9B 仍为演示 |
| 部署 | README 建议单通话 1.7B+NF4 Talker 至少 16 GiB、4B BF16 24 GiB、9B BF16 32 GiB；不保证 8 GB RTX 3070 可直接部署 |

## 核心原理

### 从文本模型到可持续监听的对话前端

1. 冻结 FastConformer 流式编码器与文本 LLM，通过两层 MLP 对齐音频特征（3,000 次更新）。
2. 训练 rank-64 ASR LoRA，再训练双工 LoRA、输入融合和 yield head；论文第三阶段用 8 张 A100-80GB、全局 batch 64 会话；Dots TTS 独立微调后冻结。
3. 当前用户音频与上一文本 token 按 Listening/Writing/Speaking 状态融合，37 帧（2.96 s）上下文；57.8M 参数让话头直接读取音频并结合 Thinker 状态。Writing 时替换为已学习 null 向量，解决自回归文本压制打断信号的问题。
4. 客户端可以提交文本、粘贴代码或工具结果；语音前端不承担长任务调度，而是通过 delegate 将请求交给现有 Agent，接收进度与结果。独立 Talker 流式朗读，不必等待全部文本。

```mermaid
flowchart TD
  MIC["连续用户音频"] --> ENC["流式 ASR 特征与投影"]
  ENC --> TH["Thinker / 80 ms 决策"]
  TEXT["文本与工具反馈"] --> TH
  TH --> Y["让话头 / 直接音频上下文"]
  Y --> FLUSH["打断时清空播放缓存"]
  TH --> TALK["独立 TTS / 160 ms patch"]
  TALK --> PLAY["用户听到声音"]
  TH --> ROUTE["直接工具或异步委派"]
  ROUTE --> HOST["既有后台 Agent / 任务执行"]
  HOST --> TEXT
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as User
  participant F as Speech frontend
  participant C as Orchestrator
  participant H as Host agent
  U->>F: Streaming PCM and typed text
  F->>C: delegate request
  C->>H: task or steer
  H-->>C: progress and terminal result
  C-->>F: tool notice
  F-->>U: streamed speech
  U->>F: interruption
  F-->>U: flush playback
  F->>C: cancel or steer according to intent
```

代码位置：model_serving/amphionlive1 的 engine、yield_head、talker、server；harness/core/src/orchestrator.ts 与 playback.ts；host adapter 实现 Pi、Claude Code、Codex CLI、DeepSeek Harness。各 host 的中断、权限和 UI 能力不同；Codex CLI 是 MCP/生命周期 hooks 的协作式集成。开源的是推理、部署、harness 与数据，不等于完整训练工厂均已公开。

## 工程实践：实验与运行边界

| 指标 | 论文作者报告 |
|---|---|
| FDB v1.0，9B / 119 cases | 平均回复 1.00 s（116 个及时 take）；97.5% 及时，4.2% 抢话 |
| 延迟分解 | 0.67 s 决策 + 0.11 s 模型首词 + 0.22 s 播放 |
| FDB v1.5 | 打断响应 88.0%，停止均值 0.99 s，backchannel 继续 92.9% |
| FDB v3 | 独立工具 52% strict Pass@1（100 请求） |
| τ-Voice | 278 任务独立 23.4%；加 delegate 24.1% |
| τ-Voice 2.0 | 99 任务同后端单次测试，按域均值 51.6% |
| 附录 H | 应委派 57 条中 51 条成功分派；已解决结果的口头汇报 33/63 合格，52.4% |

## 局限

真实人类停顿误抢话 39.8%（合成 13.1%），侧谈/背景语音错误响应 88%/80%，中文识别与转述存在损失；所谓 80 ms 时钟不等于系统首响或物理制动延迟。仓库 Fast-RUA 示例在 LIBERO-PRO 20 Hz 闭环报告 10 次热切换及 5 次停止；25 ms 量级是控制器检测后到模型所定义的制动，不是人开口到停止（热切换均值 1795.8 ms，紧急停机均值 1063.7 ms）。跨任务绕行后成功仅 4/10；这是仿真与实现级逻辑，不能当真机安全认证。语音链路不能替代独立硬件急停。

## 与其他设置对比

τ-Voice 的同组 278 项任务用于比较独立执行和增加委派后的端到端成绩。在 τ-Voice 2.0 中，99 项任务按业务域取均值，适合观察采用该后端时的表现。附录 H 还单独检查应委派时能否发出请求，以及已解决结果能否准确汇报。

## 结论

- 前端持续听说与后台异步工作分层适合具身人机交互。
- 训练时显式监督停顿、短反馈、中断和委派事件；不是录制真人 55.8k 小时。
- 80 ms 决策、首词、打断停止、任务成功必须分别统计。
- 可下载模型、数据、推理和插件；1.1 尚未开放，第三方模型条款需另查。
- 本次仅做 CPU 示例测试与静态验证，未运行 GPU、实时语音或实体机器人。

## 关联页面

- [人形语音交互](../methods/humanoid-voice-interaction.md)
- [Agent 工具接口](../methods/agent-tool-use-interface.md)
- [Moshi](./paper-moshi-speech-text-realtime-dialogue.md)
- [Fast-RUA](./paper-fast-rua.md)

## 参考来源

- [论文原文与固定版本来源归档](../../sources/papers/amphionlive-arxiv-2612-13684.md)
- [官方 Fast-RUA 示例](https://github.com/AmphionTeam/AmphionLive/tree/d285bb1bf9b6ed7f1899dd7eaba28c4b0c589a0c/examples/embodied_fast_rua)

## 推荐继续阅读

- [Agent 工具接口](../methods/agent-tool-use-interface.md)：任务路由、权限与执行回执。
- [Fast-RUA](./paper-fast-rua.md)：语音高层意图与物理闭环分层。
