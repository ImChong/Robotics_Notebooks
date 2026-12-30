# MiniCPM-o 5.5 模型与数据版本

- **类型：** model
- **机构：** 清华大学 THUNLP、面壁智能（OpenBMB / ModelBest）
- **模型：** <https://huggingface.co/openbmb/MiniCPM-o-5_5>
- **版本：** [360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be](https://huggingface.co/openbmb/MiniCPM-o-5_5/tree/360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be)
- **许可：** Apache-2.0（模型卡）
- **核对范围：** HF API 文件列表（含大小）、版本、license、gated、config 和 model index、README 与推理入口；未下载大权重。
- **通读：** 已完成

| 格式 | 官方入口及固定 revision | 文件体积 |
|---|---|---|
| BF16 | [360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be](https://huggingface.co/openbmb/MiniCPM-o-5_5/tree/360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be) | 16 safetensors：71,889,859,420 bytes；仓库全部文件 73,247,188,525 bytes |
| AWQ | [7a5ed3778ba2fea9ae169a021baf9f729699948f](https://huggingface.co/openbmb/MiniCPM-o-5_5-AWQ/tree/7a5ed3778ba2fea9ae169a021baf9f729699948f) | 5 safetensors：24,106,920,068 bytes |
| GPTQ | [464196aaa4baf49d33b5dd538f2595522d0123b6](https://huggingface.co/openbmb/MiniCPM-o-5_5-GPTQ/tree/464196aaa4baf49d33b5dd538f2595522d0123b6) | 5 safetensors：24,106,920,068 bytes |
| GGUF | [002d2dcc2976b2a8619b6ee9d8fd6e9898a9557b](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf/tree/002d2dcc2976b2a8619b6ee9d8fd6e9898a9557b) | mix_q3gud_im 主文件15,504,013,792 bytes；Q4_K_M 21,166,323,776；另有 LCO 版本及独立 vision/audio/TTS/Token2wav |
| INT4 | [2835b068438b729bb594345f44416a01d0ab1f2f](https://huggingface.co/openbmb/MiniCPM-o-5_5-int4/tree/2835b068438b729bb594345f44416a01d0ab1f2f) | repo 26,740,296,566 bytes |
| DSpark（VL only） | [86df39a1e03bc0263f7b971e33467251d4f23298](https://huggingface.co/openbmb/MiniCPM-o-5_5-VL-only-DSpark/tree/86df39a1e03bc0263f7b971e33467251d4f23298) | repo 778,484,227 bytes；仅视觉与文本，模型卡明确不支持 duplex |

所有上述仓库 API 标明非 gated、Apache-2.0；文件体积不是推理实际峰值显存。GGUF 仓库整库包含互斥量化版本，不能把整库大小理解为单推理方案。

[config.json](https://huggingface.co/openbmb/MiniCPM-o-5_5/blob/360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be/config.json)：text_model_type=qwen3_5_moe_text，hidden_size 2048，40层，30 linear_attention + 10 full_attention，16 query heads / 2 KV heads，head_dim 256，256 experts、每 token 8 experts，默认16×视觉下采样，音频 chunk 1.0秒、pool step5，duplex_slot_protocol=true。视觉27层、1152维；Whisper encoder24层、1024维；TTS20层、768维。

[OmniLiveAct](https://huggingface.co/datasets/openbmb/OmniLiveAct/tree/ea542f866a89689dadbe2f1551270fab00495600)：API 共7,086 文件条目、2,868,934,932 bytes，非 gated，CC BY-NC 4.0。文件数不代表独立任务数；官方文档为100个任务，源音视频另遵从上游许可证。

## 对 wiki 的映射

- [MiniCPM-o 5.5](../../wiki/entities/minicpm-o-5-5.md)
- [源码归档](../repos/openbmb-minicpm-o-5-5.md)
- [技术资料归档](../sites/minicpm-o-5-5.md)
