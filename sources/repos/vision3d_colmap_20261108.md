# COLMAP — 官方仓库与使用文档 / Official Repository and Documentation

> 来源层：原归档于 2026-11-08；2026-11-29 固定版本复核并实跑稀疏流程。

- **标题：** COLMAP: Structure-from-Motion and Multi-View Stereo
- **类型：** repo
- **链接：** https://github.com/colmap/colmap
- **官网：** https://colmap.github.io/
- **核对版本：** [4.2.1](https://github.com/colmap/colmap/releases/tag/4.2.1)，提交 `bd1fcf654d2dd8fefa1466999c190a246f83f4b9`（2026-09-29）；核对与实测均固定这个版本，而非浮动的 main。
- **核对范围：** 官方 README、教程、CLI 的分步重建与 CPU 配置、输出格式、FAQ 的内参/尺度与 CPU/GPU 说明；复核同版 C++ CLI 命令分发及关键入口和官方 Python 的增量 SfM 示例。实跑范围为 CPU 稀疏重建和二进制回读，不含稠密阶段。
- **通读：** 已完成
- **开放状态：** 官方仓库公开，COLMAP 自身代码为 BSD-3-Clause，第三方依赖另有许可。提供 [PyCOLMAP](https://pypi.org/project/pycolmap/4.2.1/) 和[公开示例数据](https://colmap.github.io/datasets.html)；经典 CPU SIFT 稀疏流程不需要模型权重。

## 一手来源与代码路径

- 固定版：[教程](https://github.com/colmap/colmap/blob/4.2.1/doc/tutorial.rst) · [CLI](https://github.com/colmap/colmap/blob/4.2.1/doc/cli.rst) · [输出格式](https://github.com/colmap/colmap/blob/4.2.1/doc/format.rst) · [FAQ](https://github.com/colmap/colmap/blob/4.2.1/doc/faq.rst)。
- CLI 由 [colmap.cc](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/exe/colmap.cc) 分发：提取和全对匹配进 [feature.cc](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/exe/feature.cc)，增量映射进 [sfm.cc](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/exe/sfm.cc)，去畸变进 [image.cc](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/exe/image.cc)，PatchMatch 和立体融合进 [mvs.cc](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/exe/mvs.cc)。
- [官方 Python 示例](https://github.com/colmap/colmap/blob/4.2.1/python/examples/example.py) 从 ETH Zurich 取得 [Strecha Fountain](https://cvg-data.inf.ethz.ch/local-feature-evaluation-schoenberger2017/Strecha-Fountain.zip)，依次调用 `extract_features`、`match_exhaustive` 与 `incremental_mapping`。

## CPU 复现记录

用 PyCOLMAP 4.2.1、官方示例 ZIP 内 `Fountain/images/0000.png` 至 `0010.png`；随机种子 0，共享相机内参，提取最长边上限 1,200，三个阶段各设 4 线程。下面假设 `Fountain/` 已解包、工作目录全新且安装 `pycolmap==4.2.1`：

```python
from pathlib import Path
import pycolmap as c

images = Path("Fountain/images")
names = [p.name for p in sorted(images.glob("*.png"))]
db = Path("database.db")
sparse = Path("sparse")
sparse.mkdir()
c.set_random_seed(0)
c.extract_features(
    db, images, names, camera_mode=c.CameraMode.SINGLE,
    extraction_options=c.FeatureExtractionOptions(max_image_size=1200, num_threads=4),
    device=c.Device.cpu,
)
c.match_exhaustive(
    db, matching_options=c.FeatureMatchingOptions(num_threads=4), device=c.Device.cpu,
)
models = c.incremental_mapping(
    db, images, sparse, options=c.IncrementalPipelineOptions(num_threads=4),
)
model_id = max(models, key=lambda key: models[key].num_reg_images())
model = c.Reconstruction(sparse / str(model_id))
print(model.num_reg_images(), model.num_points3D(), model.compute_mean_reprojection_error())
```

本次生成 1 个分量，11/11 张图注册、55 对通过几何验证、14,122 个三维点、平均重投影误差 0.427 px。二进制读回的注册图像与点数一致；对全部 11 张图检查 `cam_from_world() * projection_center()` 的范数小于 `1e-9`，用于验证位姿方向，并未与真值做精度比较。不同平台、构建或线程调度可能改变细节。无 CUDA 的 PyCOLMAP 环境未执行 MVS、融合或网格化。

## 对 wiki 的映射

- [COLMAP 独立详情](../../wiki/entities/colmap.md)
- [视觉三维专题原始来源索引](../sites/vision3d_research_primary_sources_2026_11_08.md)
