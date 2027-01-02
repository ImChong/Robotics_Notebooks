---
type: method
tags: [speech, hri, humanoid, asr, tts, llm, vln, interaction]
status: complete
updated: 2027-01-01
related:
  - ../entities/paper-interaction-models-survey.md
  - ../entities/paper-llada3-live.md
  - ../entities/paper-amphionlive.md
  - ../entities/article-shao-full-duplex-2027.md
  - ../entities/moss-live.md
  - ../entities/mossdive.md
  - ../overview/large-model-empowered-humanoids.md
  - ../tasks/vision-language-navigation.md
  - ../entities/paper-qwen-audio-agent.md
  - ../entities/paper-pace-persona-adaptation.md
  - ../entities/paper-through-human-eyes-humanoid-acceptance.md
  - ../entities/paper-moshi-speech-text-realtime-dialogue.md
  - ../entities/paper-moss-transcribe-diarize.md
  - ../entities/paper-xiaomi-cocktailasr-1.md
  - ../entities/microsoft-vibevoice.md
  - ../entities/paper-vln-10-navid.md
  - ../concepts/ros2-basics.md
  - ../entities/unitree-g1.md
  - ../entities/unitree-g1-software-stack.md
  - ../entities/humanoid-system-curriculum.md
  - ../queries/humanoid-voice-interaction-pipeline.md
  - ../entities/voicestudio.md
  - ../entities/velvetvoice.md
original:
  - ../../sources/papers/moshi-arxiv-2410-00037.md
  - ../../sources/papers/pace_persona_arxiv_2607_15579.md
sources:
  - ../../sources/papers/moshi-arxiv-2410-00037.md
  - ../../sources/papers/pace_persona_arxiv_2607_15579.md
  - ../../sources/courses/shenlan_humanoid_system_theory_practice.md
  - ../../sources/papers/vibevoice_asr_arxiv_2601_18184.md
summary: "人形智能语音交互：ASR→NLU/LLM→技能或导航→TTS 可打断闭环；课程 8.2，与 VLN/NaVid 组合完成语音导航实践。"
---

# 人形机器人智能语音交互

## 一句话定义

**人形智能语音交互**把 **语音识别、语言理解/大模型规划、技能或导航执行、语音合成** 串成可唤醒、可打断的闭环，使人形能用自然语言接受任务——课程第 8.2 节；Ch8 实践常与 [VLN](../tasks/vision-language-navigation.md) 组成「语音交互导航」。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ASR | Automatic Speech Recognition | 语音 → 文本 |
| TTS | Text-to-Speech | 文本 → 语音 |
| NLU | Natural Language Understanding | 意图/槽位 |
| LLM | Large Language Model | 对话与任务规划 |
| VAD | Voice Activity Detection | 端点检测与打断 |
| VLN | Vision-Language Navigation | 视觉–语言导航下游 |
| Barge-in | Barge-in | 播放 TTS 时用户插话 |

## 为什么重要

- 「上大模型」若只有云端聊天窗口，没有 **ASR/TTS + 机器人动作 API**，不算系统课交付。
- 语音是非专业用户最自然的接口；必须与运控安全层共存（误唤醒不能导致冲刺）。
- 方法地图见 [大模型赋能人形](../overview/large-model-empowered-humanoids.md)。

## 主要技术路线

| 路线 | 理解层 | 执行层 | 适合 |
|------|--------|--------|------|
| 技能表 + 规则 NLU | 意图/槽位模板 | 预注册 API | 课程入门、可控 |
| LLM Tool-Calling | 多轮规划 | 白名单工具 | 复杂指令 |
| 语音 → VLN | 语言指令 | Nav2 / [NaVid](../entities/paper-vln-10-navid.md) | Ch8 实践 |
| 全双工语音原生对话（开源模型） | 音频双流 + 同步文本 token | [Moshi](../entities/paper-moshi-speech-text-realtime-dialogue.md) | 实时听说与打断；不包含机器人动作执行 |
| 全双工 + 后台 Agent（开源 runtime） | Realtime 前台 + 委派任务 | [Qwen-Audio-Agent](../entities/paper-qwen-audio-agent.md) Gateway | 座舱 / 桌面；真机需接技能白名单 |
| 端到端语音策略（研究） | 音频条件策略 | 需强安全层 | 非课程默认 |

## 核心原理

```mermaid
flowchart LR
  MIC["麦克风"] --> VAD["VAD / 唤醒"]
  VAD --> ASR["ASR"]
  ASR --> NLU["NLU / LLM"]
  NLU --> ROUTER["技能路由"]
  ROUTER --> SKILL["运控 / 导航 / 对话"]
  SKILL --> TTS["TTS"]
  TTS --> SPK["扬声器"]
  SKILL -->|状态| NLU
```

### 原生全双工语音与机器人技能层的边界

[Moshi（arXiv:2410.00037v2）](../entities/paper-moshi-speech-text-realtime-dialogue.md) 的论文 §3.3–3.4 与 §5 显示：Mimi 将音频压缩成流式离散 token，Temporal/Depth Transformer 同时建模用户音频与模型自身语音输出，并生成与自身语音对齐的文本 token。论文报告 **160 ms 理论延迟**、约 **200 ms 实际延迟**；这只描述语音模型的交互链路，**不包含**机器人意图验证、导航规划、执行器和传感反馈。

在机器人系统里，可用该语音前台提供「持续听说、插话、口头确认」，而机器人动作仍通过**受限技能调用、实时控制器与物理急停**单独闭环。该接法属于工程集成建议，不是 Moshi 论文中的真机评测结论；详见 [Moshi 原文归档](../../sources/papers/moshi-arxiv-2410-00037.md)。

### 社交人格适配：PACE 的增量

[PACE（arXiv:2607.15579v5）](../entities/paper-pace-persona-adaptation.md) 把**5 个锚点问题 + 动态追问 → PersonaSpec → persona prompt 编译 → Ameca 语音/面部表情同步**接在社交交互链路上。它增强了机器人“怎样与用户交流”的个性化表达，不等于改进技能规划、导航、运动控制或急停。25 人真机实验报告信任评分从 3.52 升至 4.18，但官方 GitHub 目前只有展示与占位启动命令，尚不能按公开代码复现；核读细节见 [PACE 论文归档](../../sources/papers/pace_persona_arxiv_2607_15579.md)。

### 关键设计点

1. **唤醒词 vs 持续听**：降低误触发；嘈杂场馆提高阈值。
2. **技能白名单**：LLM 只能调用已注册、已做限幅的动作（走、转、导航到点、挥手）。
3. **确认策略**：移动类指令二次确认或默认低速。
4. **Barge-in**：TTS 播放中检测人声，停止说话并重新识别。
5. **失败恢复**：ASR 低置信 → 「请再说一次」；技能失败 → 语音报错而非静默。

### 与导航的契约

| 用户话术 | 落地 |
|----------|------|
| 「去门口」 | 地标 → 位姿 → Nav2 / 行走速度接口 |
| 「向前走两米」 | 相对位移技能（需里程计） |
| 「看着黄球走过去」 | VLN / 检测 + 伺服，而非纯语音 |

底层接口见 [G1 软件栈](../entities/unitree-g1-software-stack.md)、[ROS 2 基础](../concepts/ros2-basics.md)。

## 工程实践

### 最小可运行系统（课程）

| 模块 | 可选实现 |
|------|----------|
| ASR | Whisper / 云 API；多说话人 **全场** 可用 [MOSS Transcribe Diarize](../entities/paper-moss-transcribe-diarize.md)（SATS）；**只听示教者/操作者**（有 ref 声纹）可用 [Xiaomi-CocktailASR-1](../entities/paper-xiaomi-cocktailasr-1.md)（TS-ASR + 拒识）；**长时会议/示教录音**（≤60 min 单次、联合转写 + 说话人 + 时间戳，MIT）可用 [Microsoft VibeVoice-ASR](../entities/microsoft-vibevoice.md)，偏离线整理而非 <1 s 短指令 |
| NLU | 正则槽位 或 小 LLM |
| TTS | 本地 eng/中文 TTS（如 Piper）；英语流式输出可对照 [VelvetVoice](../entities/velvetvoice.md) 的单路首包与批量吞吐；多引擎试验与 MCP 可对照 [VoiceStudio](../entities/voicestudio.md) |
| 总线 | ROS 2 action / 宇树 SDK 服务 |
| 状态机 | idle → listening → acting → speaking |

### 延迟预算（经验）

| 段 | 目标量级 |
|----|----------|
| VAD+ASR | < 1 s（短指令） |
| NLU/LLM | < 1–2 s（本地小模型更稳） |
| 首包 TTS | < 0.5 s |
| 总和 | 对话体感 < 3 s 为佳 |

### 安全清单

- 急停硬件优先于语音。
- 移动中忽略「加速」类未确认指令。
- 记录审计日志（文本+技能）便于追责与调试。

## 局限与风险

- 工厂/赛场噪声使 ASR 掉字；回声消除与麦阵很关键。
- **多说话人示教/群聊：** 纯 ASR 不区分说话人；需 diarization、[SATS](../entities/paper-moss-transcribe-diarize.md) 或 **带 ref 的 TS-ASR**（[CocktailASR-1](../entities/paper-xiaomi-cocktailasr-1.md)）再送 NLU。
- LLM 幻觉会生成不存在技能——必须接地白名单。
- **误区**：用开放互联网搜索当工具而不做过滤——人形上风险更高。
- 隐私：云 ASR 上传音频需合规。

## 关联页面

- [Interaction Models 全双工交互综述](../entities/paper-interaction-models-survey.md) — 前后台任务状态、轮次及结果交付时间边界。

- [Clank Bot](../entities/clank-bot.md)：桌面本地 ASR、文本工具路由及 RP2040 双舵机控制，硬件原型尚在建。

- [LLaDA3.0-Live](../entities/paper-llada3-live.md)：400ms 决策块，80ms 语音输出与异步委派；600ms 停话不等同机器人急停，10ms 是 Talker 合成首帧。
- [AmphionLive：80 ms 全双工前端与后台异步委派；语音时钟并非物理制动时延](../entities/paper-amphionlive.md)

- [Skydive Duo：冻结基座的可微潜空间桥接](../entities/paper-skydive-duo.md) — Skydive Duo 以低秩跨层残差桥接冻结语言与语音专家，四条独立历史共享权重实现全双工；同一方法探索冻结视频扩散与动作策略的离线潜变量耦合。

- [全双工交互 2027 六方向](../entities/article-shao-full-duplex-2027.md)：交互前台、后台推理与机器人运动控制的三时钟边界，属于技术展望。

- [Movens-Live](../entities/paper-movens-live.md) — 语音和全身动作共享实时音视频输入，由各自的分支判断何时发声或切换动作。

- [NemotronLabs VoiceChat](../entities/paper-nemotronlabs-voicechat.md)：原生流式听说另设函数输出；工具执行中的打断与任务成功需单独验收。

- [MOSS-Live](../entities/moss-live.md)：对照全双工话轮、流式播放确认与后台工具调度。
- [Mossdive（纸飞机）](../entities/mossdive.md)：桌面端全双工交互实例；语音打断、任务取消和物理停稳须独立验收。
- [Sage-Interaction](../entities/paper-sage-interaction.md)：用全双工前台接住用户插话，让慢任务在后台异步完成。

- [Duopra](../entities/paper-duopra.md)：把语音听说控制与私有工具动作统一训练，用调用覆盖率和完整任务成功率分别判断问题出在何处。

- [Realtime-Venus：全双工语音与异步委派](../entities/paper-realtime-venus.md)：将前台听说、后台执行与实际播报确认分开。

- [大模型赋能人形](../overview/large-model-empowered-humanoids.md)
- [Vision-Language Navigation](../tasks/vision-language-navigation.md)
- [NaVid](../entities/paper-vln-10-navid.md)
- [G1 软件服务栈](../entities/unitree-g1-software-stack.md)
- [人形系统课程策展](../entities/humanoid-system-curriculum.md)
- [人形语音交互流水线](../queries/humanoid-voice-interaction-pipeline.md) — 本方法的逐环工程落地（选型/坑/首查项）
- [MOSS Transcribe Diarize](../entities/paper-moss-transcribe-diarize.md) — 长时多说话人 SATS 开源栈（ASR+diarization 上游）
- [Xiaomi-CocktailASR-1](../entities/paper-xiaomi-cocktailasr-1.md) — 参考声纹 TS-ASR（混合场只听目标说话人 + 拒识）
- [OpenLess](../entities/openless.md) — 桌面端 ASR→润色→光标注入（研究写作/Prompt 口述；**非**机载语音助手）
- [Moshi：全双工语音对话模型](../entities/paper-moshi-speech-text-realtime-dialogue.md) — 连续双流语音与对齐文本生成；不直接控制机器人动作。
- [Qwen-Audio-Agent](../entities/paper-qwen-audio-agent.md) — 开源全双工语音 harness：前台对话与后台 Agent 异步任务编排
- [PACE：对话引导人格适配](../entities/paper-pace-persona-adaptation.md)
- [Through human eyes：人形机器人接受度](../entities/paper-through-human-eyes-humanoid-acceptance.md) — 多模态感知、拟人化预期和重复交互对用户接受度的影响（原文待核读） — 在社交机器人语音链路上增加 PersonaSpec 编译与表情同步

## 参考来源

- [深蓝学院人形系统课程大纲](../../sources/courses/shenlan_humanoid_system_theory_practice.md)
- [Moshi 论文 v2 原文归档（已通读）](../../sources/papers/moshi-arxiv-2410-00037.md) — 本页新增的实时双流语音方案的第一手依据
- [PACE arXiv v5 原文核读归档](../../sources/papers/pace_persona_arxiv_2607_15579.md) — 社交人格适配、语音与表情联动的依据
- [VibeVoice-ASR 技术报告归档](../../sources/papers/vibevoice_asr_arxiv_2601_18184.md) — 长音频联合转写 / 说话人 / 时间戳的 ASR 选项

> **原文通读范围说明：** `original` 对应已核对的 Moshi 论文 v2（全双工技术路线）与 PACE arXiv v5（社交人格适配）。深蓝学院材料目前是课程章节大纲，不能替代完整付费课程；VibeVoice-ASR 在本页作为可选组件引用，不据此声称对其完整训练与评测已重新通读。

## 推荐继续阅读

- Whisper / piper 等开源 ASR·TTS 组合示例
- 各家机器人「语音技能」中间件设计（技能清单 + 确认策略）
