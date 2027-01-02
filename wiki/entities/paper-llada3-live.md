---
type: entity
project_id: llada3-live
arxiv: "2612.44721"
project: https://www.inclusion-ai.org/LLaDA-Research/blog/llada3-live/
code: https://github.com/inclusionAI/LLaDA3.0-Live
weights: https://huggingface.co/inclusionAI/LLaDA3.0-Live
tags: [paper, full-duplex, speech, human-robot-interaction, streaming, agent, inference, moe]
status: complete
updated: 2027-01-01
summary: "采用 400ms 听觉决策、共享 AR/块扩散 Thinker 与 80ms 流式 Talker，分离全双工对话及异步任务委派。"
original:
  - ../../sources/papers/llada3-live-arxiv-2612-44721.md
sources:
  - ../../sources/papers/llada3-live-arxiv-2612-44721.md
  - ../../sources/repos/llada3-live.md
related:
  - ../methods/humanoid-voice-interaction.md
  - ../methods/agent-tool-use-interface.md
  - ./paper-amphionlive.md
  - ./paper-moshi-speech-text-realtime-dialogue.md
  - ./paper-realtime-venus.md
  - ./paper-duopra.md
  - ./moss-live.md
---

# LLaDA3.0-Live｜持续听说与异步任务委派

[论文 v4](https://arxiv.org/abs/2612.44721v4) · [官方代码](https://github.com/inclusionAI/LLaDA3.0-Live) · [Hugging Face](https://huggingface.co/inclusionAI/LLaDA3.0-Live) · [ModelScope](https://modelscope.cn/models/inclusionAI/LLaDA3.0-Live)

## 一句话定义

蚂蚁集团 Inclusion AI、AntAfu 和 Venus Team 的全双工中英文语音前端，在讲话同时监听用户，并通过独立后台执行器处理跨轮次任务，接入实体机器人仍需本地技能和安全闭环。

## 英文缩写速查

| 缩写 | 全称 | 说明 |
|---|---|---|
| MoE | Mixture of Experts | 混合专家 |
| AR | Autoregressive | 自回归 |
| BD | Block Diffusion | 块扩散 |
| TTFT / TTFF | Time To First Token / Frame | 首文本 token / 首音帧时间 |
| TPF | Tokens Per Forward Pass | 每次前向平均生成 token 数 |
| FDB | Full-Duplex-Bench | 全双工基准 |

## 为什么重要

用户可能只说“嗯”表示继续，也可能改变目标、说“停止”。传统 VAD+ASR→LLM→TTS 顺序链往往要等待轮次结束，且容易将插话与停止混淆。LLaDA 将对话的语义/时间动态交给可流式运行的模型，但实际机器人急停不能依赖语音生成或远程后端。

## 核心原理

- **听说时间轴：** 16kHz 400ms 单声道输入（6400采样点）；AuT 0.6B 与 projector 输出5 embeddings，最多用前8块音频 CNN特征。24层 7.9B Thinker 每 token 激活1.3B，KDA/MLA 3:1。listen、silence、response、backchannel 四态，response/backchannel 每块最多5个可播 token；Talker 12.5Hz/80ms 帧输出24kHz 音频，语音生成同时继续听。
- **自投机：** 同一 backbone 与 head，AR clean stream 做因果下一 token，BD noisy stream 块内双向/块间因果、8 token 块掩码后缀复原，损失 AR+0.3BD；推理一次草拟、多 token AR 验证、接受最长连续匹配前缀与 bonus token。仅 AR 更新跨块 cache；随机拒绝采样是可选说话路径，默认 greedy。
- **任务委派：** speech 与调用内容隔离，完成委派标签后校验并在后台执行；摘要随后与音频输入同时间轴，对话不中断。HF/本地 GGUF 演示只预览请求，SGLang 配置可调用 Agent-Venus；新语音使 GUI 暂停并待修订。不是原生视觉 GUI，也不是物理装置安全停止。
- **播放反馈：** 默认只允许比实际 ACK 多发400ms 音频；取消 epoch 拒绝过期音频帧，避免已撤回语句仍播放。
- **训练：** Thinker 四阶段10B/450B/100B/100B token（合计660B），再通用 SFT/全双工 SFT/RL；Talker 预训练约500万小时、中训11000、后训100，16码本、共享4层＋15码本专用 MTP 层。训练语料未完整发布。

## 流程总览

```mermaid
flowchart TD
  U["麦克风：400 ms 音频块"] --> E["Streaming AuT 与 projector"]
  E --> T["Thinker：状态与文本、委派"]
  T --> S["可播文本"]
  S --> A["Talker：80 ms 音频帧"]
  A --> P["播放窗口与 ACK"]
  P --> T
  T --> D["完整委派标签，校验"]
  D --> B["后台服务或外部 Agent"]
  B --> R["保存结果并生成摘要"]
  R --> T
  T --> C["取消旧语音 epoch"]
  C --> P
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant W as Client
  participant H as DuplexSession
  participant T as Thinker
  participant P as DelegationStream
  participant A as Talker
  participant Q as PlaybackWindow
  participant B as SGLang task manager
  W->>H: 6400 finite samples
  H->>T: encode and decode
  T-->>H: state and output tokens
  H->>P: parse and validate
  P-->>H: speech or complete delegation
  par Spoken segment
    H->>A: speech-only tokens
    A->>Q: audio packets
    Q-->>W: within available ACK budget
    W-->>Q: playback acknowledgement
  and optional backend dispatch
    H->>B: validated task in execute mode
    B-->>H: result summary on later step
  end
  W->>H: interruption audio
  H->>Q: cancel and reject old epoch
```

## 实验与评测

| 项目 | 作者结果 | 条件 |
|---|---|---|
| AA Conversational Dynamics | 94.3/100 | 四态行为指标；GPT-Live 97.3 |
| FDB v1.0 / v1.5 | 730ms 开始答话、600ms 停话、990ms 插话后的重答 | 均值，托管 API 排除网络 RTT；开始点不同 |
| FDB v3 | 53% Pass@1（DeepSeek4.1-Flash/Ling3.3-Flash），49%（Qwen3.5-9B） | 工具与参数均正确；GPT-Realtime 60%；Ling 参数60.5 vs GPT68.0 |
| τ-Voice 半双工 | 19.1% | AmphionLive 9B 23.4%，零售仅5.3% |
| Thinker 消融 | 2.63 vs 1.00 TPF | 同输出长度减少约62%串行前向，S3 训练和解码一起变化 |
| H20-3e spoken QA | CUDA Graph 129.34→426.33文本 token/s；首文本 p95 54.97→57.52ms | 360请求/配置，batch1，并发1，无 SGLang |
| Talker | 合成启动后约10ms首帧；Seed CER/WER 1.10/1.56% | 不是整个交互延迟；方言遵从58.4% |

## 结论

在机器人语音规划交互中，把听说与复杂任务执行解耦有利于保持可打断性；应把语音应答时延、撤回命令确认、实际运动开始/停止的时延和工具执行成功率分开测。不要将首帧延迟作为危险动作急停上界。

## 工程实践

- 模型卡与 ModelScope SHA256 元信息吻合：Thinker+Talker 数据22.06GB（20.54 GiB），H20 短答峰值26.8 GiB；1.3B 是活跃参数不是全部需存放的权重。
- GGUF 官方小组合 Q4_K_M/audio Q8/talker Q4_MTP 共8.066GB（7.51 GiB）仅文件，不包含 KV、缓存和系统显存。8GB RTX3070 不能承诺全 GPU 运行，建议 CPU/GPU混合并测实际时延；GGUF/MLX 默认 AR。HF/SGLang 原始文件才可选自投机。
- 运行两个本地 CPU 测试、5/5 JavaScript；从不依赖模型的协议模块隔离执行官方断言通过，正常 HF 导入缺 transformers，未运行模型。
- 接入机器人使用带权限范围的技能接口、执行 ID / epoch、停机反馈、本地急停和安全控制器；语音确认不应代替人机协作安全验证。麦克风/屏幕共享和外部模型隐私、许可另行核对。

## 与其他工作对比

与 GPT-Realtime 比较工具执行时，采用 FDB v3 的单次成功率，并注明各自的后台模型。与 AmphionLive 比较语音任务完成率时，采用半双工 τ-Voice 协议。停话和重答的时延按 FDB v1.5 的计时起点单独报告。

## 局限与风险

未公开全部训练语料；作者自测，未独立复现硬件时延。当前为音频语音前端和外接 Agent-Venus GUI 演示，原生统一音视频及 LLaDA-Dive 尚未发布。打断语音不代表物理动作停止，后台任务也可能仍在执行；必须有独立的动作撤回/确认协议。

## 关联页面

- [人形语音交互](../methods/humanoid-voice-interaction.md)、[工具接口](../methods/agent-tool-use-interface.md)
- [AmphionLive](./paper-amphionlive.md)、[Moshi](./paper-moshi-speech-text-realtime-dialogue.md)、[Realtime-Venus](./paper-realtime-venus.md)、[Duopra](./paper-duopra.md)、[MOSS-Live](./moss-live.md)

## 参考来源

- [论文全文](../../sources/papers/llada3-live-arxiv-2612-44721.md)
- [源码、CPU协议测试和权重信息](../../sources/repos/llada3-live.md)

## 推荐继续阅读

- [GGUF cookbook](https://github.com/inclusionAI/LLaDA3.0-Live/blob/main/docs/cookbook/llada_live_gguf.md) · [SGLang cookbook](https://github.com/inclusionAI/LLaDA3.0-Live/blob/main/sglang/docs/cookbook/llada_live.md)
