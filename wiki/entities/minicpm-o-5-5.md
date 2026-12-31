---
type: entity
project_id: minicpm-o-5-5
project: https://openbmb.cn/docs/en/models/minicpm-o/minicpm-o-5.5
code: https://github.com/OpenBMB/MiniCPM-o
weights: https://huggingface.co/openbmb/MiniCPM-o-5_5
tags: [repo, model, modelbest, tsinghua, full-duplex, multimodal, speech, hri, agentic-robotics, moe]
status: complete
updated: 2026-12-31
summary: "MiniCPM-o 5.5 将连续音视频输入、口语回复与非口语推理/工具调用交错在统一时轴上；35B-A3B MoE，公开权重与实现，适合交互前台而非直接运控。"
original:
  - ../../sources/sites/minicpm-o-5-5.md
  - ../../sources/repos/openbmb-minicpm-o-5-5.md
sources:
  - ../../sources/sites/minicpm-o-5-5.md
  - ../../sources/repos/openbmb-minicpm-o-5-5.md
  - ../../sources/models/minicpm-o-5-5.md
related:
  - ../methods/humanoid-voice-interaction.md
  - ../methods/robot-agent-harness.md
  - ./article-shao-full-duplex-2027.md
  - ./paper-moshi-speech-text-realtime-dialogue.md
  - ./paper-omnirua.md
  - ./cn-os-minicpm-robot.md
---

# MiniCPM-o 5.5：原生全双工全模态交互与工具调用

[官方文档](https://openbmb.cn/docs/en/models/minicpm-o/minicpm-o-5.5) · [官方仓库](https://github.com/OpenBMB/MiniCPM-o) · [BF16 权重](https://huggingface.co/openbmb/MiniCPM-o-5_5) · [OmniLiveAct 数据](https://huggingface.co/datasets/openbmb/OmniLiveAct)

## 一句话定义

在统一因果模型的流式单元中，连续读取音视频，先决定说话或聆听，再生成不需要播报的推理与工具调用，让应用在工具执行期间继续感知和交互。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoE | Mixture of Experts | 稀疏路由专家网络 |
| TDM | Time-Division Multiplexing | 按统一时间轴交错分配输入输出 |
| FC | Function Calling | 结构化函数调用 |
| TTS | Text-to-Speech | 文本到语音 |
| GDN | Gated DeltaNet | 有固定递推状态的线性注意力 |
| GQA | Grouped-Query Attention | 多查询头共享键值头 |
| LES | Lookahead Expert Scheduling | 提前调度专家权重 |
| KV | Key-Value | 注意力历史缓存 |
| FDB | Full-Duplex Benchmark | 全双工交互测评 |

## 为什么重要

在人机协作中，传统的“等说完，再生成，再执行”会让第二次纠正迟到。全双工不仅要边听边说，还应能从视觉事件、语音和工具结果中判断何时安静、何时行动。MiniCPM-o 5.5 展示了如何把交互前台与慢速后台任务分工；对于机器人，真正的状态变化、停止确认、控制周期和安全监督仍由独立 Harness、执行器与传感器负责。

## 核心信息

| 项目 | 核对结果 |
|---|---|
| 机构 | 清华大学自然语言处理实验室（THUNLP）、面壁智能（ModelBest / OpenBMB） |
| 版本 | 2026-12-23 API 开放；12-29 发布权重与部署说明，固定仓库 d2fd6003，模型 360ce87c |
| 规模 | 官方称 35B-A3B MoE；Qwen3.5 稀疏骨干 40 层、隐藏维 2048、256 专家每 token 选 8；不能将激活参数当作常驻模型大小 |
| 输入 | 文本、图像、单声道 16kHz 音频、视频；FC omni 模式的 Python 实例要求每个 1 秒单元恰好 1 帧 |
| 输出 | 文本、语音 24kHz、结构化工具调用；模型调用由客户端实现，不是低层连续关节命令 |
| 公共资源 | BF16、GGUF、AWQ、GPTQ、INT4；官方模型卡另列仅视觉/文本 DSpark 草拟模型（不支持 duplex）；Apache-2.0 代码/权重 |
| 论文边界 | GitHub 引用的 arXiv:2604.27393 是上一代 MiniCPM-o 4.5；本页按 5.5 官方发布文档与实现归档，未确认独立 5.5 论文 |

## 核心原理

1. **输入表征。** 16× 下采样、未切片 1280×720 的 vLLM 实现示例：24×44 个 14×14 patch 先过七层视觉编码器，2×2 merge 成 264，剩余20层后再次 merge 成66；一秒音频100个 log-mel 帧经 stride 2 与 Whisper 后为50，再按5 pooling成10个嵌入。Canvas M-RoPE 保留时空坐标，不包括槽位标记、结果和输出 token 时每单元 76 个位置；文中该例带标记到 spoken slot 打开共84。
2. **OmniAgent-Flow。** 过去 Omni-Flow 在媒体窗口及生成内容间交错。5.5 添加 spoken slot 与 non-spoken slot：先由 Listen/Speak 决策与口语文本决定送往 Talker 的内容；随后非口语槽可以思考、调用工具或不动作。非口语段跨多个单元可延续，结束或 abort 后处理结果；应用仍可持续送入媒体。不是无条件并行计算两个 slot。
3. **工具契约。** 函数定义含 JSON schema，协议约束 token 语法；完整 tool call 交应用校验实际状态和权限，并以原 call ID 返回结果。过期或已取消的结果不能影响下一任务；错过当前单元的结果进入后续单元，不能改变已经播放的语音或已发生的物理动作。
4. **语音与上下文。** Talker 20 层、隐藏维768，读取 spoken token 和对应隐藏状态，Token2wav 因果流模型/声码器输出语音。骨干每4层为三层 GDN 与一层 GQA；BF16 的十层全注意力在 2 KV 头、256 维下每位置约20 KiB（10×2×256×2×2），76位置/秒的媒体在1分钟约89 MiB KV，不含其他 token、递推状态和分配开销。
5. **DuFlex 与 AgentBus。** 开发者组织上下文流、角色与交互规则、工具动作三方面；CPM-o Desktop 将实时交互和长时程后台 Codex/Claude Code 任务解耦，共享状态传递委派、更新、取消等事件。DuFlex 是交互设计范式，不代表所有背景任务和现场动作天然可撤回。

## 流程总览

此图重绘官方 OmniAgent-Flow 与发布实现；下方机器人执行边界为工程映射。

```mermaid
flowchart LR
  AV["连续音频与视觉"] --> P["每秒单元媒体编码 / prefill"]
  S["系统规则与工具定义"] --> P
  R["历史状态 / 工具结果"] --> P
  P --> B["混合 GDN / GQA MoE Thinker"]
  B --> L["Spoken slot：Listen / Speak"]
  L -->|Speak| T["Talker + Token2wav"]
  T --> A["24 kHz 语音 / 文本"]
  L --> N["Non-spoken slot：推理 / 工具调用"]
  N --> C["完成且通过协议检查的调用"]
  C --> H["应用 Harness：权限 / 状态 / 参数校验"]
  H --> E["后台任务或受限机器人技能"]
  E --> O["结果与实际状态反馈"]
  O --> R
  N --> U["结束该单元，继续新媒体"]
  U --> P
```

## 源码运行时序图

固定模型仓库 360ce87c 中的 `modeling_minicpmo.py`、`cap_fc_duplex.py`、`fc_protocol.py` 与官方 Transformers 示例相互对应。以下是单个本地 FC 单元的实际调用路线，非对 vLLM-Omni 内部调度的猜测。

```mermaid
sequenceDiagram
    autonumber
    participant C as Python caller
    participant M as MiniCPMO
    participant F as FcDuplex
    participant D as StreamDecoder
    participant W as LocalToolWorld or app handler
    C->>M: AutoModel.from_pretrained and init_tts
    C->>M: as_fc_duplex
    M->>F: from_existing_model
    C->>F: prepare system content, tools, input_mode
    F->>D: build and feed system embeddings
    loop Each 1s unit
        C->>F: streaming_prefill audio, frame, tool_responses
        F->>D: unit markers, media embeddings, events
        C->>F: streaming_spoken_generate
        F->>D: decode listen or spoken tokens
        F-->>C: text and optional audio waveform
        C->>F: streaming_non_spoken_generate
        F->>D: decode reasoning and tool spans
        F-->>C: closed_spans, terminated
        C->>F: finalize_unit
        opt Valid complete tool call
            C->>W: execute validated name and arguments
            W-->>C: result for next unit
        end
    end
    C->>F: cleanup then as_simplex
```

`FcDuplex.streaming_prefill` 检查音频频率及视觉帧数，预填标记、输入与上次结果；`streaming_non_spoken_generate` 维护跨单元缓冲，到工具结束标记才反序列化；`finalize_unit` 收闭尚未结束的槽位、附 unit end。官方本地样例按序调用工具；网络 serving 的实际异步性取决于客户端/后端，不能套用示意图保证并发。

## 实验评测

固定发布版本的官方指标（作者报告）：

| 评测 | 5.5 | 选定基线 |
|---|---:|---|
| Omni-StreamingEval | 76.6 | Doubao-Seed-Realtime-1.0 61.5 |
| OmniInteract | 54.4 | Doubao-Seed-Realtime-1.0 65.2（5.5 更低） |
| FDB v1.5 | 86.4 | GPT-Live-1 80.1 |
| FDB v3 | 60.0 | Gemini 4 Live 59.0 |
| OmniLiveAct Task Pass@1 | 35.0% | Gemini 4 Live 6.3% |
| OmniLiveAct Action Pass@1 | 40.2% | Gemini 4 Live 13.2% |

OmniLiveAct 包含100个流式任务、135个候选工具，52视觉/26音频/22联合触发；其中33单次、40重复、17多条件、10意图修订。1 FPS、16 kHz，三次独立评估的均值。单次调用须满足 ±2秒触发时窗、工具名严格匹配、参数语义评分达到4/5；整任务所有预期调用通过才算通过。**调用验收不等于真机接触与最终状态安全验收。** 较早 vLLM-Omni 联合技术文章中的 37.0/42.8 与当前 35.0/40.2、75.1/88.3 与当前 76.6/86.4 的口径不可直接混用。

M4 iPad 端侧优化同时使用 LES 2.0、内存管理及量化：官方报内存 42.4→7.58 GiB、P95 单帧决策 2.28→0.88 s。不是同等质量的单项 LES 消融，也不是机器人闭环时延。

## 工程实践与局限

- HF 固定 BF16 有16个主 safetensors 分片，合计71.890 GB（66.951 GiB），整个仓库73.247 GB（含额外声码器等）；AWQ/GPTQ 各5片24.107 GB。GGUF mix 主文件约15.504 GB，另需音频/视觉/TTS 等组件。不能因 A3B 或 iPad 7.58GiB 驻留数字推断 RTX3070 8GB 直接装载完整模型。
- 官方 vLLM 普通多模态服务示例 1×H100 80GB，实时 vLLM-Omni 2×H100 80GB；`/v1/realtime?duplex=1`，音频 PCM16 16kHz，一秒 32,000 bytes，function_call 输出完整后再执行并以原 call ID 返回。客户端要独立处理播放确认、任务权限与取消。
- 5.5 官方权重与推理实现已公开，完整训练数据/训练管线未由本次材料确认。OmniLiveAct 数据仓库可访问，许可 CC BY-NC 4.0 且原素材遵守上游许可；固定 GitHub 文档声明的 `eval_mm/OmniLiveAct` 目录在完整树中不存在、直接访问404，不能宣称已获得整套评测器。模型仓库提供单例 oracle demo，并非100任务评测复现。
- 本次核对配置、文件大小与源码调用关系。官方单例 oracle 分别以 native_fc_v1 与 slot_protocol_v1 运行，各36个单元，2次标注驱动调用、2次反馈口语；这个测试没有模型参与；未运行 BF16/GPU 实际推理、端侧性能测量和物理机器人。原文的 SOTA 仅属作者所列模型/指标比较；无全身实时运动控制、碰撞约束或安全认证数据。
- 对照 [机器人模型](./cn-os-minicpm-robot.md) 的 action 接口与本模型的 FC 接口：前者直接为机器人任务提供策略，后者可作为 HRI/任务语义前端。通信延迟、停止请求、实际停稳与恢复成功必须分开测。

## 结论

这是一套把听说、持续观看、推理与工具任务交错的公开全模态交互模型，值得用于机器人异步任务前台；不应把模型评测当作物理控制性能。

- 首先复验 Listen/Speak、工具被触发的时刻、参数与执行状态。
- 前台交互、后台推理和执行器按不同速率独立调度。
- 用工具 call ID 和现场观测确认取消、超时与实际物理结果。
- 选型看总存储、显存与可用算力，不只看活跃参数或端侧内存数字。
- 交互基准全任务通过率与任务真实完成率分别报告。

## 关联页面

- [人形语音交互](../methods/humanoid-voice-interaction.md)
- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [全双工研究路线展望](./article-shao-full-duplex-2027.md)
- [Moshi](./paper-moshi-speech-text-realtime-dialogue.md)
- [OmniRUA](./paper-omnirua.md)
- [MiniCPM-Robot](./cn-os-minicpm-robot.md)
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [5.5 官方技术文档与基准说明](../../sources/sites/minicpm-o-5-5.md)
- [固定 GitHub 与 HF 源码审计](../../sources/repos/openbmb-minicpm-o-5-5.md)
- [模型与数据发布状态](../../sources/models/minicpm-o-5-5.md)

## 推荐继续阅读

- [官方 Transformers 部署指南](https://github.com/OpenBMB/MiniCPM-o/blob/d2fd600330ccad3a72356a5506fd7ee11b8035d8/docs/minicpm_o5dot5/transformers.md)
- [Full-Duplex Tool Calling with MiniCPM-o 5.5 on vLLM-Omni](https://vllm-project.github.io/2026/12/29/minicpm-o-5-5.html)
