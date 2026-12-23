# ZDTaichu5.1-4B 官方模型卡

- **类型：** model
- **发布方：** TaichuAI
- **链接：** <https://huggingface.co/TaichuAI/ZDTaichu5.1-4B>
- **镜像：** <https://modelscope.cn/models/TaichuAI/ZDTaichu5.1-4B>
- **固定 HF 版本：** b281b375be3dd42af174d8e6e89a3e9220c6683d
- **核对范围：** HF README 全文、模型 API（公开且 ungated）、配置和文件列表、ModelScope 发布页身份；未下载权重、未执行 trust_remote_code 或独立核定镜像文件哈希。
- **通读：** 已完成
- **入库日期：** 2026-12-22

Qwen3.5-4B 语言解码器及视觉/视频组件，位置上限 262144。HF API 标示 BF16 safetensors 5,652,353,536 参数值及 11,304,890,108 字节；实际常驻显存另有开销。作者明确通用 checkpoint 与 RoboDojo 专项不可用同一指标；上游语言和视觉权重分别涉及 Apache-2.0 与 NVIDIA Open Model License Agreement。

2026-12-23 复核固定版本，HF API 返回 `private: false` 和 `gated: false`。文件列表没有独立 LICENSE，模型卡未声明单独的仓库许可字段，许可说明指向 [Qwen3.5-4B（Apache-2.0）](https://huggingface.co/Qwen/Qwen3.5-4B/tree/main)与 [C-RADIOv4-H（NVIDIA Open Model License Agreement）](https://huggingface.co/nvidia/C-RADIOv4-H)。
