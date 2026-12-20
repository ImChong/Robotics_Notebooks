# Metamorphysics 0.1.27 软件预览 / Metamorphysics 0.1.27 Software Preview

> 来源归档（software release）

- **发布：** [PyPI Metamorphysics 0.1.27](https://pypi.org/project/metamorphysics/0.1.27/)，2026-12-17，维护者 Erwin Coumans；包元数据标注 Zlib。
- **一手资料：** [版本文件清单 JSON](https://pypi.org/pypi/metamorphysics/0.1.27/json)、[论文 arXiv v1](https://arxiv.org/abs/2612.29337v1)。
- **核对范围：** 通读 PyPI 版本说明，包括重打包、平台、CPU/CUDA 构建、测试、原生示例、Python API 与仪表盘；核对文件清单、实包元数据及 CPU 原生扩展、示例入口和 `render_boxes.py` 的无窗口执行路径。论文正文与附录的通读记录见[论文来源](../papers/paper-metamorphysics.md)。
- **通读：** 已完成（版本发布说明和论文；未声称通读全部实现。此版本清单未列 sdist，主页未能公开访问）。
- **实包：** Linux x86-64 CPython 3.12 wheel，下载文件 SHA-256 与 PyPI 一致：`5ec1eb30de8c175213e16937d7b4c24ef795bd1bdca2d42c3dc0882ac35da341`。
- **可重复检查：** 在隔离 Python 3.12 环境复用 NumPy，仅安装已核对的 wheel，不拉取可选依赖。运行 `python -I -m metamorphysics_examples render_boxes 3 3 3 --cpu --headless --steps 60`，27 个方块完成默认 20 帧预热和 60 帧测量，无方块中心低于地面。不是 GPU、训练或真机测试。

## Wiki 映射

- [Metamorphysics](../../wiki/entities/paper-metamorphysics.md)
