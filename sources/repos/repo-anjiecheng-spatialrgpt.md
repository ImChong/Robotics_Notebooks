# AnjieCheng/SpatialRGPT：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/AnjieCheng/SpatialRGPT
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`LICENSE`、`pyproject.toml`、`llava/model/region_extractor/base_extractor.py`、`llava/train/train.py`、`llava/train/train_mem.py`、`llava/eval/eval_spatial.py`、`llava/eval/eval_region_cls.py`、`scripts/srgpt/eval/srgpt_bench.sh`、`demo/gradio_web_server_multi.py` 以及 `dataset_pipeline/run_template_facts.py`、`run_template_qa.py`、`run_llm.py`。
- **通读：** 已完成
- **核对的提交：** `16715d4f1419997da18926c6ce574802d1eb3a37`
- **README：** https://github.com/AnjieCheng/SpatialRGPT/blob/16715d4f1419997da18926c6ce574802d1eb3a37/README.md
- **维护方短描述：** \[NeurIPS'24\] This repository is the implementation of "SpatialRGPT: Grounded Spatial Reasoning in Vision Language Models"
- **文档段落：** 入门指引、训练说明、数据入口说明
- **核对结论：** 该仓库是 NeurIPS 2024 论文 SpatialRGPT 的官方实现，基于 VILA/LLaVA 多模态架构扩展出面向 2D/3D 空间推理的区域级视觉语言模型、OpenSpatialDataset 数据合成管线与 SpatialRGPT-Bench 评测脚本。核心模块在 `llava/model/region_extractor/base_extractor.py` 中通过 `RegionExtractor`（含反卷积特征细化 `feature_refinement_module`、`MaskPooling` 区域池化以及独立的 `rgb_projector`/`depth_projector`）同时编码区域 RGB 与单目深度特征，并与 Gradio 交互演示（集成 SAM-HQ 与 Depth-Anything）及 SGLang 数据改写脚本衔接。训练通过 `llava/train/train_mem.py` 包装 `llava/train/train.py` 执行三阶段 VILA 式微调（依赖 `torch==2.3.0`、`transformers==4.37.2`、DeepSpeed 与 FlashAttention-2），评测入口位于 `scripts/srgpt/eval/`，且仓库明确提示 Gradio 演示环境因 `pydantic` 版本冲突需与训练环境隔离。代码采用 Apache-2.0 许可，但预训练权重、Depth-Anything/SAM-HQ 检查点以及 OpenImages/Omni3D 原始图像均需按上游指引单独下载并设置环境变量。
- [pyproject.toml](https://github.com/AnjieCheng/SpatialRGPT/blob/16715d4f1419997da18926c6ce574802d1eb3a37/pyproject.toml)
- [llava/model/region_extractor/base_extractor.py](https://github.com/AnjieCheng/SpatialRGPT/blob/16715d4f1419997da18926c6ce574802d1eb3a37/llava/model/region_extractor/base_extractor.py)
- [llava/train/train.py](https://github.com/AnjieCheng/SpatialRGPT/blob/16715d4f1419997da18926c6ce574802d1eb3a37/llava/train/train.py)
- [demo/gradio_web_server_multi.py](https://github.com/AnjieCheng/SpatialRGPT/blob/16715d4f1419997da18926c6ce574802d1eb3a37/demo/gradio_web_server_multi.py)
