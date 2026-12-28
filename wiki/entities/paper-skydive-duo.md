---
type: entity
project_id: skydive-duo
arxiv: "2612.27098"
project: https://skywalker-yqz.github.io/SkydiveDuo/
code: https://github.com/Skywalker-yqz/SkydiveDuo
weights: https://huggingface.co/Skywalker0410/SkydiveDuo
tags: [paper, xpeng, pku, hku, nus, hkust-gz, zju, speech, full-duplex, world-model, vla]
status: complete
updated: 2026-12-28
summary: "Skydive Duo 以低秩跨层残差桥接冻结语言与语音专家，四条独立历史共享权重实现全双工；同一方法探索冻结视频扩散与动作策略的离线潜变量耦合。"
original:
  - ../../sources/papers/skydive-duo-arxiv-2612-27098.md
sources:
  - ../../sources/papers/skydive-duo-arxiv-2612-27098.md
related:
  - ./paper-moshi-speech-text-realtime-dialogue.md
  - ./paper-pi05-open-world-vla.md
  - ../methods/humanoid-voice-interaction.md
  - ../methods/vla.md
---

# Skydive Duo：冻结基座的可微潜空间桥接

## 一句话定义

Skydive Duo 以低秩跨层残差桥接冻结语言与语音专家，四条独立历史共享权重实现全双工；同一方法探索冻结视频扩散与动作策略的离线潜变量耦合。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoT | Mixture of Transformers | 不同模态塔并行 |
| KV | Key Value | 独立因果历史缓存 |
| ASR | Automatic Speech Recognition | 语音识别 |
| RTF | Real-Time Factor | 处理时长/音频时长 |
| VLA | Vision Language Action | 视觉语言动作策略 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 小鹏（XPeng）、北京大学（PKU）、香港大学（HKU）、中国科学院（CAS）、新加坡国立大学（NUS）、香港科技大学（广州）（HKUST(GZ)）、浙江大学（ZJU） |
| 作者 | Qize Yu、Ziteng Cui、Yue Chen、Hongming Chen 等 |
| 论文版本 | [2612.27098v2](https://arxiv.org/abs/2612.27098v2) |

## 为什么重要

将慢速语言推理与持续感知/动作解耦，同时通过可微激活保留跨模态信息。纯文本路由关闭时保留基座输出，但多模态能力和闭环鲁棒性仍需独立验证。

## 核心机制与流程

Stage I：冻结27B或313B MoE（16B active）语言 trunk；因果 AuT 提取声学特征，低秩 CrossLink 将预归一化源状态投影到目标 Q/K/V、recurrent gates 与 FFN，冻结线性层仍传递输入梯度，纯文本关路由残差为0。27B 64层宽5120，speech tower 1536，r64；DuoCodec 5120词表含1024语义/4096声学。Stage II：S1听觉、L1听与思考、L2规划门控、S2发声分别保留因果状态，L1/L2 共用冻结语言权重，S1/S2 共用 speech tower，跨历史 r128。120ms tick内5个24ms音码槽（2语义+3声学）；门控按 tick 首槽判定，0.55开、0.35保持，静音仍推进缓存。代码支持显式 listen/think/tool/barge_in 等模式，不等同完整端到端音频宿主。Stage III：冻结 Wan2.1 1.3B 与 π0.5，4步 detached world rollout 得9 latent frames（33视频帧）、64+144+128=336×512 token；18层约128.8M Buffer S/P 逐层读写动作专家，horizon10、state8、动作7维，10步 Euler、CFG 1.5，对 latent world 注入。

```mermaid
flowchart LR
  N0["原音频 / 世界图像"] --> N1["AuT 或冻结 Wan2.1"]
  N1["AuT 或冻结 Wan2.1"] --> N2["可微 CrossLink 或 Buffer S/P"]
  N2["可微 CrossLink 或 Buffer S/P"] --> N3["冻结语言 / π0.5 专家"]
  N3["冻结语言 / π0.5 专家"] --> N4["门控音码或离线动作"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as Audio Host
  participant S as StreamingEncoder
  participant D as Duo Session
  participant L as L1 L2 frozen LM
  participant V as S1 S2 speech tower
  A->>S: 120ms audio
  S->>D: 2048D feature
  loop 5 slots
    D->>L: isolated histories and CrossLink
    D->>V: speech state and feedback
    L-->>D: gate and latent outputs
    V-->>D: codec logits
  end
  D-->>A: codes or silence and next state
```

## 实验与评测

作者报告27B-Fast 12.5Hz 在2-bit 4.30×RT（8-bit 3.01×RT），ASR Mandarin CER 5.97%、英语 WER5.72%，相比 41.7Hz 5.15/3.85%；速度非全会话响应。纯文本在关闭路由的 neutral probe max logit deviation 0。Duo trainable 6.58B→3.63B（−44.8%按四舍五入，文中44.7%），每GPU70.2→53.4GB，平均首响160ms/p50 135ms（用户结束至首PCM RMS>0.003），不是整轮完成或机器人周期。

## 与其他设置对比

FDB-v3 27B-Fast Online ASR 55%、Audio Hist49%、Direct35%；零文本 bridge on/cut 因果例；带 reference plan 4.04 PPL vs 特定无多轮微调130B对照5.58，Free E2E 5.78，不互换。LIBERO 同一训练 buffer world-muted 0.1068→0.0908 normalized ODE MSE（−14.98%），PSNR 25.68dB；不是闭环成功率，未作真机。已复核计算与5个源码门控断言（开闭阈值、barge_in），44 Python AST 通过。

## 结论

重点是共享冻结权重、分离因果历史和低秩连续桥接。

- 纯文本路由隔离是避免回归的条件，而非所有多模态输出完全一致。
- 静音不清空历史，门控/音码/推理/设备是独立时钟。
- LIBERO 15% 是相同桥接策略的开环轨迹误差对照，不能报为成功率提升。
- 先复现公开 speech 接口与权重兼容性；world-action 扩展未发布完整训练权重，仍需单独闭环验证。

## 局限与风险

开源 CC0 原创代码和 speech bridge 权重（HF 非 gated），三分支约14.26+6.23+5.80GB，仍需独立的 Qwen3.8-27B、部分任务识别器（导出可能受限）、Step-Audio-EditX、DuoCodec vocoder；各上游许可分开。公开 world_policy/vision 仅选定接口和层；冻结视频生成器、动作专家、任务预处理及训练扩展权重不随发行版提供。160ms 作者结果、标准音码槽和机器人控制频率不同；零漂移只限定纯文本关路由与指定精度/基座。无闭环动作验证，不能宣称已完成机器人递归自改进。

## 工程实践

复现前先固定原文、代码或展示版本、输入与评测口径；公开接口/离线指标不替代真实机器人任务验收。

## 关联页面

- [paper-moshi-speech-text-realtime-dialogue](./paper-moshi-speech-text-realtime-dialogue.md)
- [paper-pi05-open-world-vla](./paper-pi05-open-world-vla.md)
- [humanoid-voice-interaction](../methods/humanoid-voice-interaction.md)
- [vla](../methods/vla.md)

- [相关纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [论文与官方资料核验](../../sources/papers/skydive-duo-arxiv-2612-27098.md)
- [原文](https://arxiv.org/abs/2612.27098v2)
- [项目页](https://skywalker-yqz.github.io/SkydiveDuo/)

## 推荐继续阅读

- [原文与附录](https://arxiv.org/abs/2612.27098v2)
