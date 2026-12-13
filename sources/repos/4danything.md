# 4DAnything 官方推理实现

> 来源归档（repo）

- **代码：** <https://github.com/nathalie000/4DAnything>
- **核查提交：** [991f843e801118d13b226ad2b7a6b761d79027e9](https://github.com/nathalie000/4DAnything/tree/991f843e801118d13b226ad2b7a6b761d79027e9)
- **项目页：** <https://4danything.github.io/>
- **论文：** <https://arxiv.org/abs/2612.02443v2>
- **权重：** <https://huggingface.co/ncc2/4DAnything>
- **许可证：** 仓库为 MIT；SAM 3D Objects 与 VGGT-Omega 的权重有各自访问条款，后者为 FAIR 非商业研究许可。
- **核查日期：** 2026-12-13。
- **对应节点：** [4DAnything](../../wiki/entities/paper-4danything.md)

## 静态核查

- `inference/precompute.py` 调用 `anything4d.pipeline.precompute`，写入 `precompute/` 的帧、掩码、点图和相机参数。默认 VGGT-Omega，支持外部掩码和点图。
- `inference/infer.py` 调用 `anything4d.pipeline.reconstruct`；读取预计算目录和权重，保存规范高斯、逐帧物体形状、放置参数与轨迹。
- `inference/visualize.py` 读取预计算与重建产物，写入 `videos/`；缺少 `scene.npz` 时跳过场景视频。
- 已见官方推理源码与权重入口，未核实完整训练流程或混合训练集已发布。未下载权重或运行 GPU 推理。
