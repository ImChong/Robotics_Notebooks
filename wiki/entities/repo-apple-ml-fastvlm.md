---
type: entity
status: complete
project_id: repo-apple-ml-fastvlm
updated: '2026-12-10'
tags:
- repo
- github
summary: apple-aiml-research/ml-fastvlm 的独立仓库级详情；CVPR 2025 FastVLM 官方代码与权重入口，聚焦高分辨率图像低 TTFT 视觉编码。
code: https://github.com/apple-aiml-research/ml-fastvlm
repository_owner: apple-aiml-research
original:
- ../../sources/repos/repo-apple-ml-fastvlm.md
sources:
- ../../sources/repos/repo-apple-ml-fastvlm.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# ml-fastvlm 仓库详情 | apple-aiml-research/ml-fastvlm

## 一句话定义

`apple-aiml-research/ml-fastvlm` 是 CVPR 2025 论文《FastVLM: Efficient Vision Encoding for Vision Language Models》的官方仓库，基于 LLaVA 代码框架集成混合视觉编码器 FastViTHD，显著降低高分辨率图像输入下视觉语言模型的首字延迟（TTFT）。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| VLM | Vision Language Model | 视觉语言模型，结合图像编码器与大语言模型完成多模态理解 |
| TTFT | Time-to-First-Token | 首字延迟，衡量图像编码与首轮预填充耗时 |
| MPS | Metal Performance Shaders | Apple 芯片 GPU 推理后端，`predict.py` 默认使用该设备 |
| MLX | Apple MLX Array Framework | Apple Silicon 端侧推理框架，配合 `mlx-vlm` 转换和量化 LLM |

## 为什么重要

具身智能与移动端机器人感知中，高分辨率视觉输入往往带来巨大的视觉 token 数量与编码开销，导致 VLM 交互延迟过高。FastVLM 通过混合架构 `FastViTHD` 在输出更少视觉 token 的同时缩减高分辨率图像编码时间（官方 README 报告其最小 0.5B 变体较 LLaVA-OneVision-0.5B 实现 85x TTFT 加速与 3.4x 更小视觉编码器），并提供了从 PyTorch 推理、CoreML/MLX 端侧导出到 iOS/macOS Swift App 的完整落地参考。

## 核心机制与资料入口

仓库主体复用并改写了 LLaVA 架构（`pyproject.toml` 注册包名为 `llava`），同时提供端侧导出与移动端示例：

- **混合视觉编码器集成**：在 `llava/model/multimodal_encoder/mobileclip_encoder.py` 中定义了 `MobileCLIPVisionTower`，按配置名称解析分辨率并实例化 `mobileclip.MCi`（结合 `llava/model/multimodal_encoder/mobileclip/mci.py` 与 `configs/mobileclip_l.json`），取倒数第二层特征 `image_embeddings` 并重排为 $(B, H\times W, C)$ 的三维视觉 token 序列传入多模态投影器与语言模型（支持 Llama/Mistral/MPT/Qwen 等，如 `llava/train/train_qwen.py`）。
- **推理与服务入口**：`predict.py` 为单图 CLI 推理脚本；`llava/serve/` 下保留了 LLaVA 风格的 `cli.py`、`controller.py`、`model_worker.py`、`gradio_web_server.py` 与 `sglang_worker.py`。
- **端侧导出与移动应用**：`model_export/export_vision_encoder.py` 用 `coremltools==8.2` 导出视觉编码器并补全检查点元数据，配合 `model_export/fastvlm_mlx-vlm.patch` 对 `mlx-vlm` 做适配转换与 4/8-bit 量化；`app/` 目录包含 Swift 编写的 FastVLM iOS/macOS 相机实时推理 Demo（`app/FastVLM App/FastVLMModel.swift`、`app/get_pretrained_mlx_model.sh`）。

### 项目流程

```mermaid
flowchart LR
    Ckpt["官方检查点下载<br/>get_models.sh (0.5B / 1.5B / 7B)"] --> PyTorchInf["PyTorch 推理<br/>predict.py / llava.serve.cli"]
    Ckpt --> ExportVis["视觉编码器导出<br/>model_export/export_vision_encoder.py (CoreML)"]
    Ckpt --> ExportLLM["语言模型转换与量化<br/>mlx-vlm.convert + fastvlm_mlx-vlm.patch"]
    ExportVis --> MLXInf["Apple Silicon 端侧推理<br/>python -m mlx_vlm.generate"]
    ExportLLM --> MLXInf
    MLXInf --> SwiftApp["移动端实时 Demo<br/>app/FastVLM App (iOS / macOS)"]
```

## 源码运行时序图

以下基于 `predict.py` 与 `llava/model/multimodal_encoder/mobileclip_encoder.py` 梳理单图推理调用链：

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "python predict.py"
    participant Builder as "llava.model.builder.load_pretrained_model"
    participant Tower as "MobileCLIPVisionTower (mobileclip.MCi)"
    participant Arch as "LLaVA Model (generate)"

    CLI->>CLI: "临时重命名 generation_config.json 并解析 --conv-mode"
    CLI->>Builder: "load_pretrained_model(..., device='mps')"
    Builder->>Tower: "初始化 MobileCLIPVisionTower 并构建 CLIPImageProcessor"
    Builder-->>CLI: "返回 tokenizer, model, image_processor, context_len"
    CLI->>CLI: "tokenizer_image_token 编码含 IMAGE_TOKEN_INDEX 的 prompt"
    CLI->>CLI: "process_images 预处理输入图像"
    CLI->>Arch: "model.generate(input_ids, images=image_tensor.half())"
    Arch->>Tower: "forward_images() 调用 vision_tower(..., return_image_embeddings=True)"
    Tower-->>Arch: "feature_select() 展平 (B, C, H, W) 为 (B, H*W, C)"
    Arch-->>CLI: "返回 output_ids 并 batch_decode 输出文本"
```

图依据：`predict.py`（`predict`）与 `llava/model/multimodal_encoder/mobileclip_encoder.py`（`MobileCLIPVisionTower`）。

## 工程实践

- **推理设备硬编码注意**：`predict.py` 中 `load_pretrained_model(..., device="mps")` 与 `input_ids.to(torch.device("mps"))` 默认写死了 Apple MPS 设备；在 Linux/CUDA 环境直接复用该脚本需改为 `cuda` 或使用 `llava/serve/cli.py --device cuda`（其默认 `--device` 为 `"cuda"`）。
- **`generation_config.json` 与 `tie_word_embeddings` 坑点**：`predict.py` 在推理前后会临时将检查点目录的 `generation_config.json` 重命名为 `.generation_config.json` 以避免覆盖命令行生成参数；此外 `model_export/README.md` 提示转换 MLX 时若报错 `Received parameters not in model: language_model.lm_head.weight`，需检查并调整检查点 `config.json` 中的 `tie_word_embeddings`。
- **训练路径依赖**：README 明确说明本仓库主要提供推理与导出脚本，如需自行训练/微调变体需按原 LLaVA 仓库指引配置并结合 `llava/train/` 脚本。

## 局限

- 本页基于提交 `6f7b131` 的静态代码与文档核对，未下载权重或运行 PyTorch/MLX/CoreML 推理及延迟测试。
- **双许可证与非商业限制**：代码受 `LICENSE`（Apple Software 许可）约束，而预训练模型权重及衍生模型受 `LICENSE_MODEL` 严格限定为**仅限非商业科学研究与学术用途（Research Purposes）**，不得用于任何商业产品或服务。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/apple-aiml-research/ml-fastvlm)
- [核对的 README](https://github.com/apple-aiml-research/ml-fastvlm/blob/6f7b13179bbc81e6aa7d921bc7c6335c43904778/README.md)
- [predict.py](https://github.com/apple-aiml-research/ml-fastvlm/blob/6f7b13179bbc81e6aa7d921bc7c6335c43904778/predict.py)
- [llava/model/multimodal_encoder/mobileclip_encoder.py](https://github.com/apple-aiml-research/ml-fastvlm/blob/6f7b13179bbc81e6aa7d921bc7c6335c43904778/llava/model/multimodal_encoder/mobileclip_encoder.py)
- [model_export/README.md](https://github.com/apple-aiml-research/ml-fastvlm/blob/6f7b13179bbc81e6aa7d921bc7c6335c43904778/model_export/README.md)
- [档案与版本信息](../../sources/repos/repo-apple-ml-fastvlm.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
