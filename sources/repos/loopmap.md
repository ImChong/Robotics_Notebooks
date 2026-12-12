# LoopMap 作者源码与官方权重

- **类型：** repo
- **代码：** <https://github.com/facebookresearch/loopmap/tree/c9000a8307def5920f118fdb3dc70438f164d3f6>
- **项目页：** [官方项目页](../sites/loopmap.md)
- **论文：** [arXiv:2612.10865v1](../papers/loopmap-arxiv-2612-10865.md)
- **权重：** [facebook/loopmap 固定快照](https://huggingface.co/facebook/loopmap/tree/62fda9617533dc0da792a8ac0062b5fb86dfd051)，模型仓 API 标注 `gated: manual`，列出 `model.safetensors`。只核对公开元数据，没有请求授权或下载权重。
- **许可证：** [FAIR Noncommercial Research License](https://github.com/facebookresearch/loopmap/blob/c9000a8307def5920f118fdb3dc70438f164d3f6/LICENSE)。代码可见，但不是可自由商用的开源许可。
- **核对范围：** 固定提交的目录、README、发布/模型/基准文档、包入口、推理外壳、循环模型和停止逻辑，及 Hugging Face 发布元数据。静态查阅，未运行推理。
- **通读：** 已完成

- `loopmap-infer` 对应 `loopmap/cli/infer.py`，单 GPU 入口加载本地权重和图像/视频抽帧。未指定步数时默认自适应，指定 `--steps` 时传 `adaptive_stopping=False`。
- `LoopMapper.loop` 整理输入与配置，再通过模型 `forward` 初始化输入编码，每轮更新隐状态；达到终点或显式指定输出轮次时，才调用相机和稠密头。CLI 写压缩 NPZ，可另导有色 PLY。
- 包文档记录常规、分块节省显存、主机卸载、多卡序列并行；训练和本地重现论文数字的完整后训练脚本未在这个公开树中找到。
