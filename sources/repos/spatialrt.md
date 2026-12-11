# xkqin/SpatialRT

- **类型：** repo
- **维护者：** SpatialRT 团队
- **官方仓：** https://github.com/xkqin/SpatialRT
- **版本：** [`db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a`](https://github.com/xkqin/SpatialRT/tree/db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a)
- **源码入口：** https://github.com/xkqin/SpatialRT/blob/db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a/spatialrt/cli.py#L35-L82
- **论文：** https://arxiv.org/abs/2612.14607v1
- **项目页：** https://spatialrt.com/
- **映射：** [论文详情](../../wiki/entities/paper-spatialrt.md) · [论文归档](../papers/spatialrt.md)

官方发布提供 CUDA 核心、烘焙组件及适配器。先用 smoke-test 确认缓存和图像接口，再用相同物理步长、分辨率和相机数比较端到端训练。

[README](https://github.com/xkqin/SpatialRT/blob/db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a/README.md) 将公开源码称为首版 v0.1.0，[版本文件](https://github.com/xkqin/SpatialRT/blob/db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a/spatialrt/version.py) 也标记为 0.1.0；截至 2026-12-11，[GitHub Releases](https://github.com/xkqin/SpatialRT/releases) 未列正式发布，未核实同名 Git 标签。仓库代码为 [Apache-2.0](https://github.com/xkqin/SpatialRT/blob/db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a/LICENSE)，不从代码许可推定外部资产许可。

- **CUDA 调度证据：** [`splitspace_kernels.cu` 固定行](https://github.com/xkqin/SpatialRT/blob/db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a/csrc/splitspace_kernels.cu#L1036-L1058)。

核对的是公开源码及文档，未在本次运行完整训练或评测。
