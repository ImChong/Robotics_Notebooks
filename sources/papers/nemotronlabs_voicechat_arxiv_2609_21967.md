# NemotronLabs VoiceChat：支持工具调用的全双工语音对话模型

- **类型：** paper（arXiv 预印本）
- **标题：** NemotronLabs VoiceChat: An Open Full-duplex Speech-to-Speech Model with Tool Calling Capabilities
- **机构与署名：** NVIDIA
- **原文：** [arXiv v2](https://arxiv.org/abs/2609.21967v2) · [PDF](https://arxiv.org/pdf/2609.21967v2)
- **代码：** <https://github.com/NVIDIA-NeMo/Speech/tree/nemotron-labs-voicechat>
- **模型权重与官方说明：** <https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B>
- **入库日期：** 2026-12-10
- **核对范围：** 19 页 PDF v2，正文 §1–7 的架构、训练、推理、表 1–4 和局限；附录 A–D 的数据配比、部署路径、ASR/TTS 与延迟、工具格式；另对照官方模型卡和固定提交中的离线示例与实时 API 文档。
- **通读：** 已完成

## 原文核对与 wiki 映射

1. **模型结构（§2、图 1–2）**：流式 FastConformer 共享编码给自回归骨干和辅助 RNN-T；骨干分支输出答复文字和工具调用，VoiceChat-TTS 产生音频。转写不是骨干的唯一输入。对 wiki 的映射：专用通道与流式机制。
2. **训练与推理（§3–4、附录 A–B）**：持续预训练和 SFT 优化文字/工具骨干，TTS 独立训练，后续在冻结共享编码器后训练 RNN-T 预测与联合网络；实时服务可先播工具等待话术再注入结果，等待时用户音频不用于后续答复生成，不能打断。对 wiki 的映射：避免把统一运行误作端到端联合训练。
3. **评测（表 1–4、附录 C）**：两类停顿误接 15.3% / 25.5%；用户打断测试中适当接管 100%、打断后回答质量 4.33/5；用户附和后继续 93%。工具选择 F1 82.5%，参数正确率 42.2%、Pass@1 33.0%；VoiceBench 归一平均 55.1。接话 0.448 s ≠ 每块推理时延，也 ≠ 工具完成时延。对 wiki 的映射：三类指标分开验收。

- [独立详情](../../wiki/entities/paper-nemotronlabs-voicechat.md)
- [固定提交与许可归档](../repos/nvidia_nemo_speech_voicechat.md)
- [模型卡与权重归档](../models/nvidia_nemotronlabs_voicechat_11b.md)
