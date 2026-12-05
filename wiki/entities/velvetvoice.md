---
type: entity
project_id: velvetvoice
title: "VelvetVoice | 轻量流式语音合成与音色控制"
project: https://huggingface.co/YatharthS/VelvetVoice
code: https://github.com/ysharma3501/VelvetVoice
tags: [entity, speech, tts, hri, flow-matching]
status: complete
updated: 2026-12-05
summary: "英语本地 TTS 项目，分离语音合成、音色检索与可选文本归一化；社区开源测速的约 662 倍实时是 GPU 批处理吞吐，不是对话首包。"
original:
  - ../../sources/repos/velvetvoice.md
  - ../../sources/models/velvetvoice.md
sources:
  - ../../sources/repos/velvetvoice.md
  - ../../sources/models/velvetvoice.md
related:
  - ../methods/humanoid-voice-interaction.md
  - ../concepts/flow-matching-embodied-policy.md
  - ../methods/ai-model-serving-inference.md
---

# VelvetVoice | 轻量流式语音合成与音色控制

## 一句话定义

VelvetVoice 是 Yatharth Sharma 发布的英语语音合成项目：支持预设音色、参考录音条件化、文字描述选配音色，以及可选的复杂文本归一化。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| TTS | Text-to-Speech | 将文本合成为可播放语音 |
| RTF | Real-Time Factor | 合成耗时除以生成音频时长，数值越低越快 |
| P95 | 95th Percentile | 95% 的样本不超过这一延迟值 |

## 为什么重要

机器人播报可以先在目标 CPU 或 GPU 上测试流式首包和打断，而不用先引入云 TTS。这个项目是语音输出模块，不负责识别、对话策略或机器人动作。

## 核心机制

- **一步流匹配不是整句一步。** Pocket-TTS 兼容骨干对文本和音色前缀预填充，再逐个生成音频潜变量；每个潜变量使用一步流采样。解码器将潜变量变成波形。
- **按描述设计音色**先在参考库中做语义检索，可编辑音色嵌入、音高或语速，再生成一个参考音频；并未证明任何文字描述都能得到任意指定声音。**克隆**则以提供的参考音频作为条件，不经历描述检索。
- **归一化是独立分支。** `SpeechTextNormalizer` 加载单独的 GGUF，把公式、符号等变成适合朗读的文本；常规合成默认不做这一步。

```mermaid
flowchart LR
  txt["待朗读文本"] --> prep["可选文字归一化"]
  desc["音色描述"] --> bank["参考库检索和可选音色变换"]
  bank --> ref["设计或授权参考音频"]
  ref --> state["音色条件"]
  preset["预设音色"] --> state
  prep --> latent["预填充和逐潜变量生成"]
  state --> latent
  latent --> wav["解码为波形或音频块"]
```

## 源码运行时序图

示意 `pipeline.py`、`engine.py`、`_runtime.py` 与 `_stream.py` 的实际调用边界。批处理与流式是不同路径。

```mermaid
sequenceDiagram
    participant App as Python 调用方
    participant API as VelvetVoice
    participant Engine as VelvetTTS
    participant Run as Runtime
    participant Dec as 语音解码器
    App->>API: 初始化并按模式加载 HF 文件
    API->>Engine: 初始化 TTS 权重包
    alt 文件或批量合成
        App->>API: gen
        API->>Engine: use_voice 后调用 generate
        Engine->>Run: run 分段预填充并批量生成 latent
        Run->>Dec: decode
        Dec-->>Run: 波形
        Engine-->>API: GenerationResult
        API-->>App: 保存 WAV 并返回结果
    else 单路流式
        App->>API: stream
        API->>Engine: stream
        Engine->>Run: _stream.generate 逐潜变量推进
        Run->>Dec: AudioDecoder 按帧拼接
        Dec-->>App: 24 kHz 单声道分块
    end
```

## 工程实践：性能与验收

| 官方记录 | 条件 | 合成结果 |
|---|---|---|
| GPU 吞吐 | RTX 4070 Ti SUPER，24 kHz，批量 32 | 约 661.9× 实时 |
| GPU 单条 | 同卡，24 kHz，批量 1 | 约 93.0× 实时 |
| CPU 单条 | 4 线程，24 kHz，批量 1；CPU 型号未列 | 约 21.4× 实时 |
| 流式首块 | 24 kHz、每块 4 帧，已热身 | GPU 25.0 ms、CPU 31.9 ms |

倍数是输出音频总时长除以合成墙钟时间。记录用 18M 低层配置、相同短文本和预设音色，热身后取三次中位数；不包含文本归一化、首次加载、切换音色和播放链路。不能把 GPU 峰值当作端到端响应倍数，也不能把 18M 测试标签与独立归一化 GGUF 的参数规模混为一谈。此页核对了上游测量记录，未在设备上复跑。

机器人接入时应在目标机器独立测量冷启动、首块、完整音频、播放打断和负载下 P95；公式和数字的归一化正确率也要单独测。已知流式实现要求实际批量为 1，勿用吞吐配置替代对话测试。

## 局限与风险

- 模型卡标注英语；不把中文或跨语种音色迁移当作已验证能力。
- 推理代码与权重公开，未核实完整训练集或从头训练配方。仅本地推理也不代表全组件首次启动不联网，应预先缓存所需权重和音色检索依赖并验证断网行为。
- 代码 Apache-2.0，官方模型卡 CC BY 4.0；使用和分发仍需按条款署名、核对各第三方组件条款，并取得所用声音与录音的授权。

## 关联页面

- [人形智能语音交互](../methods/humanoid-voice-interaction.md)：TTS 位于播放侧，首包并不是整条对话链路的延迟。
- [具身策略中的流匹配](../concepts/flow-matching-embodied-policy.md)：相似的生成方法，但预测目标是动作而非语音潜变量。
- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：按负载分别测吞吐与交互延迟，不以批量峰值替代单路延迟。

## 参考来源

- [官方代码与测速归档](../../sources/repos/velvetvoice.md)
- [官方模型卡与权重归档](../../sources/models/velvetvoice.md)

## 推荐继续阅读

- [官方高级用法](https://github.com/ysharma3501/VelvetVoice/blob/5207936520146cd2501cfb238fc994652a57f8fc/information/advanced_usage.md)：对照流式、批处理和按需加载。
