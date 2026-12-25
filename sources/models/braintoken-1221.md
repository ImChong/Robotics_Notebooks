# BrainToken 1221 四个官方检查点

- **模型集合：** <https://huggingface.co/collections/baai-brain/braintoken-1221>
- **机构：** 北京智源人工智能研究院（BAAI）
- **代码：** <https://github.com/BAAI-Brain-Inspired-Group/braintoken>
- **通读：** 已完成
- **核对范围：** HF collection API 四条记录、四个完整官方 README/model card、模型 API 的公开性/许可/文件大小/LFS SHA-256 与固定源码 configs/{human,monkey,mouse,behavior}.json（四个摘要一致）；未下载 11.74 GB 全量权重、未进行推理或核验实际张量头。
- **核验日期：** 2026-12-25

| 模型 | 固定 HF revision | 模型卡参数 | 权重字节 |
|---|---|---:|---:|
| [human](https://huggingface.co/baai-brain/braintoken-1221-human) | bf352541ea64cc6bea1a323cc9f589578d492178 | 784,727,118 | 3,139,112,392 |
| [monkey](https://huggingface.co/baai-brain/braintoken-1221-monkey) | 8c6aadd1e9ddb86b61659231974564d1b473b95a | 783,440,315 | 3,133,965,244 |
| [mouse](https://huggingface.co/baai-brain/braintoken-1221-mouse) | 774aae5f51c1f7d4f79c1bac004387fbacd7085e | 717,169,940 | 2,868,834,640 |
| [behavior](https://huggingface.co/baai-brain/braintoken-1221-behavior) | 1b89d5dc38c3448850609c668ed866142ffe9302 | 650,268,161 | 2,601,198,148 |

四仓均 public、gated=false、声明 Apache-2.0，文件为 config.json、model.safetensors、SHA256SUMS、模型卡与许可。模型卡标注 FP32 EMA；与代码配置及 LFS 摘要一致，实际权重二进制未取。HF collection 的自动参数统计比模型卡各多 2048（例如 human 784,729,166 对 784,727,118），此处按模型卡口径列参数，文件字节按 API，不混用。权重之和 11,743,110,424 字节约 11.74 GB（10.94 GiB），并非运行峰值。

源码设计 24 层 1024 宽、16 头 encoder 和相同规格 decoder；8 × 4096 × 8 参数的码本组（每模型各一组），每个 token 8 个 ID。HF model card 的 EEG、spike、calcium、behavior quickstart 分别给出 prepare/encode/decode 的具体输入单位与切块。官方文档 notebook 曾在 H100 将 PyTorch allocator 限制为 12 GiB，不能由单一 2.60–3.14 GB 权重文件大小推断任意输入均可在 RTX 3070 8GB 跑通。
