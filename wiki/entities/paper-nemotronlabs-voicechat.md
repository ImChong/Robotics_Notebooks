---
type: entity
project_id: nvidia-nemotronlabs-voicechat-11b
tags: [paper, nvidia, speech-agent, full-duplex, tool-use, human-robot-interaction]
status: complete
updated: 2026-12-10
arxiv: "2609.21967"
project: "https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B"
code: "https://github.com/NVIDIA-NeMo/Speech/tree/nemotron-labs-voicechat"
summary: "NVIDIA NemotronLabs VoiceChat 11B 把流式语音听说、辅助转写和结构化工具调用放入共享时间轴；FDB 3.0 工具选择 F1 82.5%，参数正确率 42.2%，Pass@1 33.0%。工具执行期间不能用语音打断。"
original: ../../sources/papers/nemotronlabs_voicechat_arxiv_2609_21967.md
sources:
  - ../../sources/papers/nemotronlabs_voicechat_arxiv_2609_21967.md
  - ../../sources/repos/nvidia_nemo_speech_voicechat.md
  - ../../sources/models/nvidia_nemotronlabs_voicechat_11b.md
related:
  - ../methods/humanoid-voice-interaction.md
  - ../methods/agent-tool-use-interface.md
  - ./paper-duopra.md
---

# NemotronLabs VoiceChat：支持工具调用的全双工语音模型 / NemotronLabs VoiceChat: An Open Full-duplex Speech-to-Speech Model with Tool Calling Capabilities

NVIDIA 技术报告，[arXiv:2609.21967v2](https://arxiv.org/abs/2609.21967v2)。

## 一句话定义

一个流式语音模型在听与说的同时，独立发出答复文字、用户转写与工具参数；工具由外部执行器调用，结果回注模型后才继续答复。

## 英文缩写速查

| 缩写 | 英文全称 | 本文用途 |
|---|---|---|
| FD | Full Duplex | 输入与输出语音可同时进行，不必严格轮流 |
| RNN-T | Recurrent Neural Network Transducer | 共享声学编码器上的增量用户转写 |
| FDB | Full-Duplex-Bench | 衡量接话、打断、附和及工具调用 |
| TOR | Takeover Rate | 各情境下模型接过话轮的比例，方向随情境而变 |

## 为什么重要

模型是否听懂插话、是否选对工具、参数是否正确，是三个问题。原生全双工把第一类时序与工具输出显式分开，但并不保证行动正确或能够撤销。和机器人低层控制相比，它更适合做对话入口，而不是负责动作执行。

## 核心原理与方法

16 kHz PCM 经流式 FastConformer，在论文主架构中每 80 ms 产生一个编码状态。共享状态一路送辅助 RNN-T，另一路进 Nemotron-Nano-9B-v2-Base 骨干；骨干分别预测答复文本和函数 token，流式 TTS 将答复变成音频。工具边界标记决定何时交付结构化 JSON，结果按同一时间轴回注。普通接话由训练时的 BOS/EOS/静默目标监督，推理可用 RNN-T 端点作为回退。运行时统一不代表联合训练：骨干、TTS 和转写头分阶段优化。

```mermaid
flowchart LR
    A["用户流式音频"] --> B["共享 FastConformer"]
    B --> C["RNN-T 用户转写与端点回退"]
    B --> D["Nemotron 流式骨干"]
    D --> E["答复文字"]
    E --> F["流式 TTS 与语音播放"]
    D --> G["独立函数通道"]
    G --> H["外部工具执行器"]
    H --> I["工具结果回注"]
    I --> D
```

## 工程实践

### 公开源码运行时序：离线双遍工具示例

与实时部署分开看。固定提交的离线脚本从文件读取示例工具结果，不执行网络工具；因此不能用它测在线延迟或打断。

```mermaid
sequenceDiagram
    participant CLI as 离线 CLI
    participant U as offline_voicechat 工具函数
    participant M as VoiceChat 模型
    CLI->>U: 加载 16 kHz WAV、工具模板与结果 JSON
    U->>M: 第一遍前向，不解码语音
    M-->>U: 文本与函数 token
    alt 解析到有效工具调用
        U->>M: 第二遍注入调用和预置结果，开启音频解码
    else 没有可注入的调用
        U->>M: 不注入函数，执行普通音频解码
    end
    M-->>CLI: 音频与文本供写盘
```

在线端按[官方 API](https://github.com/NVIDIA-NeMo/Speech/blob/097dfe9e2f55baf653b83035868bdc89849f1b47/voicechat_realtime_instructions/api-reference.md)区分持续音频事件、完整函数参数事件和带 `call_id` 的返回事件。接机器人前，分别验收开始说话、停止播报、工具参数、执行状态与撤销；工具名白名单、参数校验和设备侧安全约束不能由语音模型代替。

### 源码运行时序图

官方仓库 `NVIDIA-NeMo/Speech`（`nemotron-labs-voicechat` 分支） 提供基准运行与评测脚本 `examples/speechlm2/nemo_inference_pipelines/triton/client_streaming.py`、`nemo/collections/speechlm2/inference/pipelines/tool_clients.py` 与 `scripts/deploy/nlp/deploy_in_fw_oai_server_eval.py`（检出入口符号 `WeatherAPIClient, StockAPIClient, get_parser`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as examples/speechlm2/nemo_inference_pipelines/trit
    participant HARN as nemo/collections/speechlm2/inference/pipelines/t
    participant AGT as scripts/deploy/nlp/deploy_in_fw_oai_server_eval.
    participant MET as librosa
    RUN->>HARN: Load benchmark manifest and task suite via get_parser
    HARN->>AGT: Dispatch task observation and query WeatherAPIClient
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 评测

| 指标（作者报告） | 数值 | 注意口径 |
|---|---:|---|
| FDB 1.0 停顿时接管（合成 / CANDOR） | 15.3% / 25.5% | 未说完时应少抢话 |
| FDB 1.0 正常接话 | 81.5%，0.448 s | 是评测话轮延迟，不是工具用时 |
| FDB 1.0 用户打断 | 接管 100%，打断后答复 4.33/5 | 答复为 GPT-4o 评分，且不是工具运行中的打断 |
| FDB 1.5 附和后继续答复 | 93% | 监听方“嗯”通常不应被当成抢话 |
| VoiceBench | 55.1 | 归一平均；部分外部基线评分器不同 |
| FDB 3.0 工具 | 选择 F1 82.5%，参数 42.2%，Pass@1 33.0% | Pass@1 要求所有预期调用及参数同时正确；两项低于表中 Gemini Live 基线 |

附录 C.4：单张 H100 PCIe 80 GB、四条并发流，每流 160 ms 音频块的推理时延 p95 为 118 ms。该值不包含跨网络、播放缓冲与工具完成的端到端预算。

## 结论

工具名选对不等于动作做对。若用于机器人语音入口，先把参数校验、外部执行反馈和中断语义做到可测，再谈端到端闭环。

## 与其他工作对比

- 与 [humanoid-voice-interaction](../methods/humanoid-voice-interaction.md)、[agent-tool-use-interface](../methods/agent-tool-use-interface.md)、[paper-duopra](./paper-duopra.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限与风险

- 约两分钟的训练音频上下文；强背景人声、混响或长结果会影响表现，作者建议一个会话不超过五种工具。
- 工具执行阶段可能继续收到/转写音频，但不会让当前生成按新输入转向，因此不支持该阶段语音打断；多工具同时调用也不可靠。
- 模型卡以英语为主；未找到机器人执行验证。权重与源码许可不同，本次仅核读原文及源码，没有进行 GPU 推理或真机试验。

## 关联页面

- [人形机器人智能语音交互](../methods/humanoid-voice-interaction.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [Duopra：全双工任务执行](./paper-duopra.md)

## 参考来源

- [论文 v2、评估口径与附录核对](../../sources/papers/nemotronlabs_voicechat_arxiv_2609_21967.md)
- [推理代码固定提交与开放边界](../../sources/repos/nvidia_nemo_speech_voicechat.md)
- [NVIDIA 模型卡与权重](../../sources/models/nvidia_nemotronlabs_voicechat_11b.md)

## 推荐继续阅读

- [Moshi](./paper-moshi-speech-text-realtime-dialogue.md)：对照流式语音双向交互，而非工具调用指标。
- [Duopra](./paper-duopra.md)：对照把工具发起、参数和任务完成分开评估的设计。
