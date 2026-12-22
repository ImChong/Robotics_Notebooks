# SceneFields 官方实现

- **类型：** repo
- **代码：** https://github.com/NVlabs/scenefields
- **权重：** https://huggingface.co/nvidia/scenefields
- **核对日期：** 2026-12-22
- **核对范围：** 固定提交 0dc7d914a2e5428ceb765d63763c170c53605d0a，README、API、HF 模型卡、examples/pipelines/README.md 和 infer_and_map.py；检查标定、无效深度、可选掩码及落盘边界，未运行 CUDA 或真机。
- **通读：** 已完成

推理示例依次读取图片或 HDF5、可选预测分割与视差、保存可查预测记录；地图开启时校验相机校准，将光轴深度交给 Mapper，再生成 ESDF 和渲染结果。独立 StereoPredictor/SegmentationPredictor 示例与 SharedPredictor 联合前向必须分开测。

- [论文归档](../../sources/papers/scenefields-arxiv-2612-23382.md)
- [详情节点](../../wiki/entities/paper-scenefields.md)
