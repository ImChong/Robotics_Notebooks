# yformer/EfficientSAM：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/yformer/EfficientSAM
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `d525f622e6f640acf5a0fc37c7ca1f243da5bde0` 下的 `README.md`、`LICENSE`、`setup.py`、`EfficientSAM_example.py`、`EfficientSAM_onnx_example.py`、`efficient_sam/__init__.py`、`efficient_sam/build_efficient_sam.py`、`efficient_sam/efficient_sam.py` 与 `efficient_sam/mlp.py`。
- **通读：** 已完成
- **核对的提交：** `d525f622e6f640acf5a0fc37c7ca1f243da5bde0`
- **README：** https://github.com/yformer/EfficientSAM/blob/d525f622e6f640acf5a0fc37c7ca1f243da5bde0/README.md
- **维护方短描述：** EfficientSAM: Leveraged Masked Image Pretraining for Efficient Segment Anything
- **文档段落：** 部署或推理说明
- **核对结论：** `yformer/EfficientSAM` 是基于 Apache-2.0 协议开源的轻量化可提示图像分割模型 EfficientSAM 的官方实现，通过 SAMI 掩码图像预训练将 SAM 的 ViT-H 图像编码器蒸馏至轻量 ViT-Tiny（`build_efficient_sam_vitt`，192 维、3 头）与 ViT-Small（`build_efficient_sam_vits`，384 维、6 头）骨干。核心模型 `EfficientSam` 组合了 `ImageEncoderViT`、`PromptEncoder` 与 `MaskDecoder`，仓库随仓附带 PyTorch（`weights/efficient_sam_vitt.pt`、`efficient_sam_vits.pt.zip`）、TorchScript 与拆分式 ONNX（`efficient_sam_vitt_encoder.onnx` / `decoder.onnx`）权重及对应推理示例 `EfficientSAM_example.py`、`EfficientSAM_onnx_example.py` 与导出脚本。此外 README 顶部已公告后续视频与图像统一模型 Efficient Track Anything（`EfficientTAM`，arXiv:2411.18933）。

## 已核对的关键文件

- [README.md](https://github.com/yformer/EfficientSAM/blob/d525f622e6f640acf5a0fc37c7ca1f243da5bde0/README.md)
- [EfficientSAM_example.py](https://github.com/yformer/EfficientSAM/blob/d525f622e6f640acf5a0fc37c7ca1f243da5bde0/EfficientSAM_example.py)
- [EfficientSAM_onnx_example.py](https://github.com/yformer/EfficientSAM/blob/d525f622e6f640acf5a0fc37c7ca1f243da5bde0/EfficientSAM_onnx_example.py)
- [efficient_sam/build_efficient_sam.py](https://github.com/yformer/EfficientSAM/blob/d525f622e6f640acf5a0fc37c7ca1f243da5bde0/efficient_sam/build_efficient_sam.py)
- [efficient_sam/efficient_sam.py](https://github.com/yformer/EfficientSAM/blob/d525f622e6f640acf5a0fc37c7ca1f243da5bde0/efficient_sam/efficient_sam.py)
