# apple-aiml-research/ml-fastvlm：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/apple-aiml-research/ml-fastvlm
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`LICENSE`、`LICENSE_MODEL`、`pyproject.toml`、`predict.py`、`llava/model/multimodal_encoder/mobileclip_encoder.py`、`llava/model/multimodal_encoder/builder.py`、`llava/serve/cli.py`、`llava/train/train_qwen.py`、`model_export/README.md`（提交 `6f7b13179bbc81e6aa7d921bc7c6335c43904778`）。
- **通读：** 已完成
- **收录时入口：** https://github.com/apple/ml-fastvlm（当前 GitHub 指向上述仓库）
- **核对的提交：** `6f7b13179bbc81e6aa7d921bc7c6335c43904778`
- **README：** https://github.com/apple-aiml-research/ml-fastvlm/blob/6f7b13179bbc81e6aa7d921bc7c6335c43904778/README.md
- **维护方短描述：** This repository contains the official implementation of "FastVLM: Efficient Vision Encoding for Vision Language Models" - CVPR 2025
- **文档段落：** 性能亮点、PyTorch 检查点模型库、推理脚本用法、Apple Silicon 导出与移动端 Demo 说明
- **核对结论：** 该仓库是 CVPR 2025 论文《FastVLM: Efficient Vision Encoding for Vision Language Models》的官方实现，基于 LLaVA 框架并引入面向高分辨率图像低时延编码的混合视觉编码器 `FastViTHD`（代码中以 `MobileCLIPVisionTower` / `mobileclip.MCi` 集成）。仓库提供 `0.5B`、`1.5B`、`7B` 三档（Stage 2/3）PyTorch 权重及 Apple Silicon 量化权重下载，支持通过 `predict.py` 进行本地 PyTorch 推理、经 `model_export/`（`coremltools` + `mlx-vlm` 补丁）导出端侧推理模型，并附带 iOS/macOS Swift 示例应用 `app/`。代码许可与模型权重许可分离：`LICENSE` 为 Apple 源码许可，而 `LICENSE_MODEL` 明确限定模型权重及其衍生品仅限非商业科学研究与学术用途。
- [README.md](https://github.com/apple-aiml-research/ml-fastvlm/blob/6f7b13179bbc81e6aa7d921bc7c6335c43904778/README.md)
- [predict.py](https://github.com/apple-aiml-research/ml-fastvlm/blob/6f7b13179bbc81e6aa7d921bc7c6335c43904778/predict.py)
- [llava/model/multimodal_encoder/mobileclip_encoder.py](https://github.com/apple-aiml-research/ml-fastvlm/blob/6f7b13179bbc81e6aa7d921bc7c6335c43904778/llava/model/multimodal_encoder/mobileclip_encoder.py)
- [LICENSE_MODEL](https://github.com/apple-aiml-research/ml-fastvlm/blob/6f7b13179bbc81e6aa7d921bc7c6335c43904778/LICENSE_MODEL)
