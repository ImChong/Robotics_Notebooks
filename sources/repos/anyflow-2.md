# AnyFlow 2.0 官方实现

- **代码：** [固定提交 4574824 的 AnyFlow2.0 目录](https://github.com/NVlabs/AnyFlow/tree/4574824f514fbd34db6e67e4e80ba52dd31e254c/AnyFlow2.0)，Apache-2.0。
- **发布资源：** [LoRA 集合](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) · [训练条件与评测资产](https://huggingface.co/datasets/dc-ai/AnyFlow2-Dataset) · [官方项目链接指向的在线演示](https://huggingface.co/spaces/Enderfga/AnyFlow2)。LoRA 许可 Apache-2.0，基模分别适用原条款。
- **静态核对范围：** README、`demo.py` 中的 `inference_wan_t2v`、`pipeline_wan_anyflow2.py` 的去噪迭代及 VAE 解码、测试和训练配置入口。该演示路径是 Wan 双向文生视频，不代表 SolarWM-H3 或 SolarRenderer 的完整自回归重现实验。
- **通读：** 已完成
- **验证边界：** 未下载权重、运行推理或训练。
