# RawmanticAI/MARS1.0

- **代码：** [GitHub](https://github.com/RawmanticAI/MARS1.0) · [核对快照 bc1c223](https://github.com/RawmanticAI/MARS1.0/tree/bc1c223b9833ce1c77a2721c293ebca9850bc7aa)，根目录 Apache-2.0 代码许可证。
- **模型：** [作者给出的 Hugging Face 权重入口](https://huggingface.co/RawmanticAI/MARS1.0)；权重的适用条款不能仅由源码许可证推定。
- **论文与数据：** [arXiv:2612.02457v1](https://arxiv.org/abs/2612.02457v1) · [MARSET 数据入口](https://github.com/Rawmantic/Dataset3D)。
- **公开范围：** Python predictor、CLI、交互 Notebook、可选 ONNX 导出与数据加载脚本。代码快照未见完整训练入口；未下载模型或运行 GPU、ONNX 和机器人视觉。
- **核对入口：** [predictor.py](https://github.com/RawmanticAI/MARS1.0/blob/bc1c223b9833ce1c77a2721c293ebca9850bc7aa/mars/predictor.py) 缓存图像特征、转换坐标及还原原图；[model.py](https://github.com/RawmanticAI/MARS1.0/blob/bc1c223b9833ce1c77a2721c293ebca9850bc7aa/mars/model.py) 实现图像编码和提示解码。

## 对 wiki 的映射

- [MARS 方法与推理时序](../../wiki/entities/paper-mars-correspondence-segmentation.md)
