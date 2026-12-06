# Inception3D/HABI-12K

- **仓库：** https://github.com/Inception3D/HABI-12K
- **核对提交：** https://github.com/Inception3D/HABI-12K/tree/3ebc099b53176e68d45f7143b8d939bffcfb6642
- **代码许可：** Apache-2.0（数据另授权）
- **论文：** https://arxiv.org/abs/2611.37118v1
- **项目页：** https://sibo2rr.github.io/HABI-12K/

核对 README、项目配置和 `habi12k/__main__.py`、`habi12k/scene.py`。下载入口为 `scripts/download.py`，支持按组、按模态选文件。读取入口为 `Scene.iter_frames`；校验入口为 `python -m habi12k validate <scene>`，遍历双视频及深度，校验尺寸和帧顺序。此仓并非论文的 Blender 资产生产管线，不能用它全量重建数据集。

- [项目页归档](../sites/habi-12k.md)
- [论文归档](../papers/habi_12k_arxiv_2611_37118.md)
