# NVIDIA-NeMo Speech：NemotronLabs VoiceChat 推理代码

- **类型：** repo
- **链接：** <https://github.com/NVIDIA-NeMo/Speech/tree/nemotron-labs-voicechat>
- **固定提交：** [097dfe9e2f55baf653b83035868bdc89849f1b47](https://github.com/NVIDIA-NeMo/Speech/tree/097dfe9e2f55baf653b83035868bdc89849f1b47)
- **论文：** <https://arxiv.org/abs/2609.21967v2>
- **模型权重：** <https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B>
- **许可：** 该提交的代码根许可和抽查的推理文件为 Apache-2.0；不替代权重或容器条款。
- **核对日期：** 2026-12-10

- [离线工具调用入口](https://github.com/NVIDIA-NeMo/Speech/blob/097dfe9e2f55baf653b83035868bdc89849f1b47/examples/speechlm2/offline_voicechat_fc_infer.py) 加载 16 kHz 单声道 WAV、工具模板和调用者给定的结果 JSON；[实现](https://github.com/NVIDIA-NeMo/Speech/blob/097dfe9e2f55baf653b83035868bdc89849f1b47/nemo/collections/speechlm2/inference/utils/offline_voicechat.py) 第一遍只推文本/函数 token、解析调用；成功检出后第二遍注入调用和结果并解码音频。没有检测到调用则走普通音频解码。它不调用外部服务。
- [实时 API](https://github.com/NVIDIA-NeMo/Speech/blob/097dfe9e2f55baf653b83035868bdc89849f1b47/voicechat_realtime_instructions/api-reference.md) 记录 WebSocket 双向事件；客户端拿到完整函数调用并执行，经带同一 `call_id` 的 `conversation.item.create` 回注结果。示例协议与 checkpoint 的内部采样率不是同一层。
- 分开记录离线示例、Triton 资产和官方优化容器入口。未下载权重或运行 GPU 服务；未核实完整训练数据、同版私有部署细节公开。

参见[预印本归档](../papers/nemotronlabs_voicechat_arxiv_2609_21967.md)、[权重归档](../models/nvidia_nemotronlabs_voicechat_11b.md)与[详情](../../wiki/entities/paper-nemotronlabs-voicechat.md)。
