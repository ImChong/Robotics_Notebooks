# haoz19/world-tracing 官方推理实现

- **代码：** [固定提交 aa38768](https://github.com/haoz19/world-tracing/tree/aa387688f759a3527cd93405b7fb24ef6c910d6c)
- **项目页：** [作者演示及核验](../sites/world-tracing.md)
- **论文：** [arXiv v1 原文归档](../papers/world_tracing_arxiv_2606_13652.md)
- **许可证：** [仓库 CC BY-NC-ND 4.0](https://github.com/haoz19/world-tracing/blob/aa387688f759a3527cd93405b7fb24ef6c910d6c/LICENSE)，不同于宽松开源软件许可。
- **核对日期：** 2026-12-04

| 官方配置 | 权重快照 | 用途 |
| --- | --- | --- |
| r107 | [object-model-v2](https://huggingface.co/haoz19/object-model-v2/tree/a25d26bda99ef32bf29b16f4aae0a0897da6bcb8) | 504×504 物体，物体与场景混训，预测相对尺度 |
| r91b | [dynamic-model-v2](https://huggingface.co/haoz19/dynamic-model-v2/tree/655f1865943911a37a7ce3f3417d7f70f2de0bdf) | 504×504、24 帧动态物体 |
| r69l | [scene-model-6layer-840](https://huggingface.co/haoz19/scene-model-6layer-840/tree/7bef5a1af10416326c6bdbcdd322f9b8615fc538) | 840×840 官方默认场景 |
| r69e | [scene-model-6layer](https://huggingface.co/haoz19/scene-model-6layer/tree/a913f9439314f5ff7437a72490680e3963a82f53) | 504×504，论文表 2 的指定复现配置 |

四项 Hugging Face 元数据均标为 gated，卡片许可为 CC BY-NC-ND 4.0；没有申请访问或下载权重。物体 CLI 为 `examples/infer_rgba.py`；纯场景为 `examples/infer_scene.py`；短视频为 `examples/infer_video.py`；长视频入口为 `examples/infer_long_video.py`。README 提供固定参考输出的复现脚本和 3D-FRONT 评测目录，不能当成完整训练集。

**实际小测：** CPU 上直接加载上游 `wt/intrinsics.py`，20×20 变深度合成点图、已知内参 `fx=60, fy=55, cx=10, cy=9`，回归结果在 1e-5 内；有效像素少于 10 返回空结果。只验证内参拟合与保护分支，不是模型、官方基准或真机复现。
